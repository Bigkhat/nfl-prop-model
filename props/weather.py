"""Weather: historical parsing, empirically-fitted effects, and game-day forecasts.

Effects are fitted from real games (2 seasons of play-by-play): how much team
pass yards-per-attempt, completion rate and pass rate move with wind, cold and
precipitation, relative to each team's own average.  Domes/closed roofs get no
effect.  Forecasts come from Open-Meteo (free, no key) at kickoff hour; a
manual override file data/weather_overrides.csv (game_id,temp_f,wind_mph,precip_in)
wins over everything, for late news like a snow forecast.
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from . import data

# lat, lon, has_roof (retractable/fixed roof => usually closed in Dec)
STADIUMS = {
    "ATL97": (33.755, -84.401, True), "BAL00": (39.278, -76.623, False),
    "BOS00": (42.091, -71.264, False), "BUF00": (42.774, -78.787, False),
    "CAR00": (35.226, -80.853, False), "CHI98": (41.862, -87.617, False),
    "CIN00": (39.095, -84.516, False), "CLE00": (41.506, -81.700, False),
    "DAL00": (32.748, -97.093, True), "DEN00": (39.744, -105.020, False),
    "DET00": (42.340, -83.046, True), "GNB00": (44.501, -88.062, False),
    "HOU00": (29.685, -95.411, True), "IND00": (39.760, -86.164, True),
    "JAX00": (30.324, -81.637, False), "KAN00": (39.049, -94.484, False),
    "LAX01": (33.953, -118.339, True), "MIA00": (25.958, -80.239, False),
    "MIN01": (44.974, -93.258, True), "NAS00": (36.166, -86.771, False),
    "NOR00": (29.951, -90.081, True), "NYC01": (40.814, -74.074, False),
    "PHI00": (39.901, -75.168, False), "PHO00": (33.528, -112.263, True),
    "PIT00": (40.447, -80.016, False), "SEA00": (47.595, -122.332, False),
    "SFO01": (37.403, -121.970, False), "TAM00": (27.976, -82.503, False),
    "VEG00": (36.091, -115.184, True), "WAS00": (38.908, -76.864, False),
}
INDOOR_ROOFS = {"dome", "closed"}


def _parse(w: str):
    if not isinstance(w, str):
        return np.nan, np.nan, 0
    t = re.search(r"Temp:\s*(-?\d+)", w)
    wd = re.search(r"Wind:\s*\w*\s*(\d+)", w)
    calm = re.search(r"Wind:\s*(calm|0)", w, re.I)
    precip = int(bool(re.search(r"rain|snow|shower|drizzle|sleet|flurr", w, re.I)))
    return (float(t.group(1)) if t else np.nan,
            0.0 if calm else (float(wd.group(1)) if wd else np.nan), precip)


@lru_cache(maxsize=None)
def historical(season: int) -> pd.DataFrame:
    """One row per game: temp, wind, precip, indoor flag."""
    p = data.pbp(season)
    g = p.groupby("game_id").agg(weather=("weather", "first"), roof=("roof", "first"),
                                 temp=("temp", "first"), wind=("wind", "first")).reset_index()
    parsed = g.weather.map(_parse)
    g["temp_f"] = g.temp.fillna(pd.Series([x[0] for x in parsed], index=g.index))
    g["wind_mph"] = g.wind.fillna(pd.Series([x[1] for x in parsed], index=g.index))
    g["precip"] = [x[2] for x in parsed]
    g["indoor"] = g.roof.isin(INDOOR_ROOFS)
    g.loc[g.indoor, ["wind_mph", "precip"]] = 0
    g.loc[g.indoor, "temp_f"] = 70
    return g[["game_id", "temp_f", "wind_mph", "precip", "indoor"]]


@dataclass
class WeatherEffects:
    ypa_per_wind: float     # log change in pass YPA per mph of wind above 10
    cmp_per_wind: float     # log change in completion rate per mph above 10
    passrate_per_wind: float  # change in pass rate per mph above 10
    ypa_cold: float         # log change when temp < 32F
    ypa_precip: float       # log change with rain/snow
    passrate_precip: float


@lru_cache(maxsize=None)
def fit_effects(season: int) -> WeatherEffects:
    p = data.pbp(season)
    pa = p[(p["pass"] == 1) & (p.sack != 1) & p.play_type.eq("pass")]
    tg = pa.groupby(["game_id", "posteam"]).agg(att=("pass", "size"), yds=("yards_gained", "sum"),
                                               cmp=("complete_pass", "sum")).reset_index()
    plays = p[p.play_type.isin(["pass", "run"])].groupby(["game_id", "posteam"]).agg(
        prate=("pass", "mean")).reset_index()
    tg = tg.merge(plays, on=["game_id", "posteam"]).merge(historical(season), on="game_id")
    tg = tg[tg.att >= 10].dropna(subset=["wind_mph", "temp_f"])
    tg["ypa"] = tg.yds / tg.att
    tg["cmpr"] = tg.cmp / tg.att
    for c in ("ypa", "cmpr", "prate"):  # relative to team's own average => removes team quality
        tg[c + "_rel"] = tg[c] / tg.groupby("posteam")[c].transform("mean")
    X = np.column_stack([np.ones(len(tg)), np.clip(tg.wind_mph - 10, 0, None),
                         (tg.temp_f < 32).astype(float), tg.precip.astype(float)])
    w = tg.att.values

    def wls(y):
        W = np.sqrt(w)
        return np.linalg.lstsq(X * W[:, None], y * W, rcond=None)[0]

    b_ypa = wls(np.log(tg.ypa_rel.clip(0.2)).values)
    b_cmp = wls(np.log(tg.cmpr_rel.clip(0.2)).values)
    b_pr = wls((tg.prate_rel - 1).values)
    # Clamp to physically sensible signs (weather never *helps* passing)
    return WeatherEffects(ypa_per_wind=min(b_ypa[1], 0), cmp_per_wind=min(b_cmp[1], 0),
                          passrate_per_wind=min(b_pr[1], 0), ypa_cold=min(b_ypa[2], 0),
                          ypa_precip=min(b_ypa[3], 0), passrate_precip=min(b_pr[3], 0))


def _open_meteo(lat, lon, date, hour):
    url = ("https://api.open-meteo.com/v1/forecast?latitude={:.3f}&longitude={:.3f}"
           "&hourly=temperature_2m,wind_speed_10m,precipitation&temperature_unit=fahrenheit"
           "&wind_speed_unit=mph&precipitation_unit=inch&timezone=America%2FNew_York"
           "&start_date={d}&end_date={d}").format(lat, lon, d=date)
    for attempt in range(3):  # Open-Meteo rate-limits busy shared IPs (HTTP 429)
        out = subprocess.run(["curl", "-sf", "--max-time", "15", url], capture_output=True, text=True)
        if out.returncode == 0:
            break
        time.sleep(5 * (attempt + 1))
    else:
        return None
    h = json.loads(out.stdout)["hourly"]
    i = min(range(len(h["time"])), key=lambda k: abs(int(h["time"][k][11:13]) - hour))
    # average kickoff hour through +3h
    sl = slice(i, i + 4)
    return (float(np.mean(h["temperature_2m"][sl])), float(np.mean(h["wind_speed_10m"][sl])),
            float(np.sum(h["precipitation"][sl])))


def game_conditions(game: pd.Series, use_forecast: bool = True) -> dict:
    """Conditions for one schedule row. Source precedence: override > forecast > schedule."""
    gid = game.game_id
    ov = data.DATA / "weather_overrides.csv"
    if ov.exists():
        o = pd.read_csv(ov)
        o = o[o.game_id == gid]
        if len(o):
            r = o.iloc[0]
            return dict(temp_f=r.temp_f, wind_mph=r.wind_mph, precip=int(r.precip_in > 0.02),
                        indoor=False, source="override")
    roof = str(game.get("roof", "")).lower()
    sid = game.get("stadium_id")
    lat, lon, has_roof = STADIUMS.get(sid, (None, None, False))
    if roof in INDOOR_ROOFS or (roof in ("", "nan") and has_roof):
        return dict(temp_f=70, wind_mph=0, precip=0, indoor=True, source="indoor")
    if pd.notna(game.get("wind")) and pd.notna(game.get("temp")):
        return dict(temp_f=game.temp, wind_mph=game.wind, precip=0, indoor=False, source="schedule")
    if use_forecast and lat is not None:
        try:
            hr = int(str(game.gametime)[:2]) if isinstance(game.gametime, str) else 13
            f = _open_meteo(lat, lon, game.gameday, hr)
        except Exception:
            f = None
        if f:
            return dict(temp_f=f[0], wind_mph=f[1], precip=int(f[2] > 0.02), indoor=False,
                        source="open-meteo")
    return dict(temp_f=np.nan, wind_mph=np.nan, precip=0, indoor=False, source="unknown")


def multipliers(cond: dict, eff: WeatherEffects) -> dict:
    """Multipliers on passing YPA, completion rate and pass rate."""
    if cond.get("indoor"):
        return dict(ypa=1.0, cmp=1.0, passrate=1.0)
    wind = 0 if pd.isna(cond.get("wind_mph")) else max(cond["wind_mph"] - 10, 0)
    cold = 0 if pd.isna(cond.get("temp_f")) else float(cond["temp_f"] < 32)
    pr = cond.get("precip", 0)
    return dict(
        ypa=float(np.exp(eff.ypa_per_wind * wind + eff.ypa_cold * cold + eff.ypa_precip * pr)),
        cmp=float(np.exp(eff.cmp_per_wind * wind)),
        passrate=float(1 + eff.passrate_per_wind * wind + eff.passrate_precip * pr),
    )
