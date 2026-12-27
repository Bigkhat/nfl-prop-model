"""Data loading: nflverse weekly stats, play-by-play, FTN charting, snaps,
injuries, rosters and schedule (with Vegas spread/total).  Files are cached in
./data and re-downloaded with `refresh=True`."""
from __future__ import annotations

import json
import os
import re
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REL = "https://github.com/nflverse/nflverse-data/releases/download"
SOURCES = {
    "stats": REL + "/stats_player/stats_player_week_{y}.csv",
    "pbp": REL + "/pbp/play_by_play_{y}.parquet",
    "ftn": REL + "/ftn_charting/ftn_charting_{y}.csv",
    "snaps": REL + "/snap_counts/snap_counts_{y}.csv",
    "injuries": REL + "/injuries/injuries_{y}.csv",
    "roster": REL + "/weekly_rosters/roster_weekly_{y}.csv",
}
LOCAL = {
    "stats": "stats_{y}.csv",
    "pbp": "play_by_play_{y}.parquet",
    "ftn": "ftn_charting_{y}.csv",
    "snaps": "snap_counts_{y}.csv",
    "injuries": "injuries_{y}.csv",
    "roster": "roster_weekly_{y}.csv",
}
GAME_TYPES = ["REG", "WC", "DIV", "CON", "SB"]
ROUND_NAME = {19: "Wild Card", 20: "Divisional", 21: "Conference Championships", 22: "Super Bowl"}
SCHED_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"


def _fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        subprocess.run(["curl", "-sfL", "--retry", "3", "-o", str(tmp), url], check=True)
    except subprocess.CalledProcessError:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(dest)


def ensure(kind: str, year: int, refresh: bool = False) -> Path:
    p = DATA / LOCAL[kind].format(y=year)
    if refresh or not p.exists():
        _fetch(SOURCES[kind].format(y=year), p)
    return p


def refresh_all(season: int) -> None:
    for kind in SOURCES:
        for y in (season - 1, season):
            try:
                ensure(kind, y, refresh=(y == season))
            except subprocess.CalledProcessError:
                print(f"  no {kind} file for {y} yet")
    _fetch(SCHED_URL, DATA / "sched.csv")


def _read(kind: str, year: int) -> pd.DataFrame:
    try:
        p = ensure(kind, year)
    except subprocess.CalledProcessError:
        raise FileNotFoundError(f"nflverse has no {kind} file for {year} yet")
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p, low_memory=False)


def _try(kind, year):
    try:
        return _read(kind, year)
    except FileNotFoundError:
        return None


def kickoffs(s: pd.DataFrame) -> pd.Series:
    """Kickoff as UTC timestamps (nflverse gametime is US/Eastern)."""
    t = pd.to_datetime(s.gameday + " " + s.gametime.fillna("13:00"), errors="coerce")
    return t.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")


@lru_cache(maxsize=None)
def schedule() -> pd.DataFrame:
    p = DATA / "sched.csv"
    if not p.exists():
        _fetch(SCHED_URL, p)
    s = pd.read_csv(p)
    # regular season + playoffs (WC=19, DIV=20, CON=21, SB=22)
    return s[s.game_type.isin(GAME_TYPES)].copy()


def game_order(season: int, week: int) -> int:
    """Monotone index across seasons so 'last N games' can span seasons."""
    return season * 100 + week


@lru_cache(maxsize=None)
def stats(season: int) -> pd.DataFrame:
    frames = [f for f in (_try("stats", y) for y in (season - 1, season)) if f is not None]
    d = pd.concat(frames, ignore_index=True)
    d = d[d.season_type.isin(["REG", "POST"])].copy()
    d["gidx"] = d.season * 100 + d.week
    num = d.select_dtypes("number").columns
    d[num] = d[num].fillna(0)
    return d


@lru_cache(maxsize=None)
def qb_career(season: int) -> pd.DataFrame:
    """QB rushing in starts over the three seasons before the two that stats() covers."""
    frames = []
    for y in range(season - 4, season - 1):
        s = _try("stats", y)
        if s is None:
            continue
        s = s[s.season_type.isin(["REG", "POST"])]
        t = s.groupby(["week", "team"])[["attempts", "carries"]].sum().add_prefix("team_").reset_index()
        s = s[s.position == "QB"].merge(t, on=["week", "team"])
        frames.append(s[s.attempts >= 0.5 * s.team_attempts])
    if not frames:
        return pd.DataFrame(columns=["carries", "team_carries", "rushing_yards", "starts"])
    d = pd.concat(frames)
    g = d.groupby("player_id")
    return g[["carries", "team_carries", "rushing_yards"]].sum().assign(starts=g.size())


@lru_cache(maxsize=None)
def pbp(season: int) -> pd.DataFrame:
    cols = ["game_id", "play_id", "season", "week", "posteam", "defteam", "home_team",
            "away_team", "play_type", "pass", "rush", "qb_dropback", "sack", "xpass", "pass_oe",
            "wp", "qtr", "down", "ydstogo", "yardline_100", "score_differential",
            "game_seconds_remaining", "no_huddle", "shotgun", "epa", "yards_gained",
            "complete_pass", "air_yards", "passer_player_id", "receiver_player_id",
            "rusher_player_id", "touchdown", "pass_touchdown", "rush_touchdown",
            "weather", "roof", "temp", "wind", "season_type"]
    frames = []
    for y in (season - 1, season):
        p = _try("pbp", y)
        if p is not None:
            frames.append(p[[c for c in cols if c in p.columns]])
    d = pd.concat(frames, ignore_index=True)
    d = d[d.season_type.isin(["REG", "POST"])].copy()
    d["gidx"] = d.season * 100 + d.week
    # FTN charting (box count, blitzers, motion, play action, screens)
    ftn = []
    for y in (season - 1, season):
        try:
            f = _read("ftn", y)
            ftn.append(f[["nflverse_game_id", "nflverse_play_id", "n_defense_box", "n_blitzers",
                          "n_pass_rushers", "is_motion", "is_play_action", "is_screen_pass",
                          "is_rpo", "is_no_huddle"]])
        except Exception:
            pass
    if ftn:
        f = pd.concat(ftn, ignore_index=True)
        f = f.rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
        d = d.merge(f, on=["game_id", "play_id"], how="left")
    return d


@lru_cache(maxsize=None)
def injuries(season: int) -> pd.DataFrame:
    frames = []
    for y in (season - 1, season):
        try:
            frames.append(_read("injuries", y))
        except Exception:
            pass
    d = pd.concat(frames, ignore_index=True)
    d = d[d.season_type.isin(["REG", "POST"])].copy()
    return merge_live(d, season)


ESPN_INJ = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries"
LIVE_INJ = DATA / "live_injuries.csv"
SEVERITY = {"Questionable": 1, "Doubtful": 2, "Out": 3}


def fetch_live_injuries(season: int, week: int, games: pd.DataFrame) -> int:
    """Save ESPN's live injury statuses for this week's teams.  nflverse posts the
    official report about once a day; this fills the gap between its updates."""
    LIVE_INJ.unlink(missing_ok=True)  # never fall back to an old copy
    tmp = DATA / "live_injuries.json.part"
    try:
        _fetch(ESPN_INJ, tmp)
        doc = json.loads(tmp.read_text())
        ros = roster(season).dropna(subset=["espn_id", "gsis_id"]).sort_values("week")
        ros = ros.groupby(ros.espn_id.astype(int)).tail(1).set_index(
            ros.groupby(ros.espn_id.astype(int)).tail(1).espn_id.astype(int))
        gameday = {t: g.gameday for g in games.itertuples() for t in (g.home_team, g.away_team)}
        rows = []
        for t in doc["injuries"]:
            for x in t["injuries"]:
                status = {"Injured Reserve": "Out"}.get(x["status"], x["status"])
                m = re.search(r"/id/(\d+)", " ".join(l.get("href", "") for l in x["athlete"].get("links", [])))
                if status not in SEVERITY or not m or int(m[1]) not in ros.index:
                    continue
                r = ros.loc[int(m[1])]
                if r.team not in gameday:
                    continue
                det = x.get("details") or {}
                ir = x["status"] == "Injured Reserve"
                # "Out" with a return date by this game was a ruling on an earlier game
                back = det.get("returnDate")
                if status == "Out" and not ir and back and back[:10] <= gameday[r.team]:
                    status = "Questionable"
                rows.append(dict(season=season, week=week, team=r.team, gsis_id=r.gsis_id,
                                 position=r.position, full_name=r.full_name, report_status=status,
                                 report_primary_injury=det.get("type"), ir=ir))
        pd.DataFrame(rows).drop_duplicates("gsis_id").to_csv(LIVE_INJ, index=False)
        return len(rows)
    except Exception as e:  # unofficial feed: carry on with the official report
        LIVE_INJ.unlink(missing_ok=True)
        print(f"live injury feed unavailable ({type(e).__name__}); using official report only")
        return 0
    finally:
        tmp.unlink(missing_ok=True)


def merge_live(d: pd.DataFrame, season: int) -> pd.DataFrame:
    """Official report + live feed for the same week: the more severe status wins."""
    if not LIVE_INJ.exists():
        return d
    live = pd.read_csv(LIVE_INJ)
    live = live[live.season == season]
    if live.empty:
        return d
    d = d.reset_index(drop=True)
    d["report_status"] = d.report_status.astype(object)
    d["report_primary_injury"] = d.report_primary_injury.astype(object)
    cur = d[(d.season == season) & (d.week == live.week.iloc[0])]
    at = {g: i for i, g in cur.gsis_id.items()}
    final_teams = set(cur[cur.report_status.notna()].team)  # game designations are out
    new = []
    for x in live.itertuples(index=False):
        i = at.get(x.gsis_id)
        off = d.at[i, "report_status"] if i is not None else None
        off = off if isinstance(off, str) else None
        if x.ir and off in ("Questionable", "Doubtful"):
            continue  # coming off IR
        if x.report_status == "Questionable" and off is None and x.team in final_teams:
            continue  # official report cleared the player
        if SEVERITY[x.report_status] <= SEVERITY.get(off, 0):
            continue
        if i is None:
            new.append(dict(season=season, season_type="REG" if x.week <= 18 else "POST", week=x.week,
                            team=x.team, gsis_id=x.gsis_id, position=x.position, full_name=x.full_name,
                            report_status=x.report_status, report_primary_injury=x.report_primary_injury))
        else:
            d.at[i, "report_status"] = x.report_status
            if isinstance(x.report_primary_injury, str):
                d.at[i, "report_primary_injury"] = x.report_primary_injury
    return pd.concat([d, pd.DataFrame(new)], ignore_index=True) if new else d


@lru_cache(maxsize=None)
def roster(season: int) -> pd.DataFrame:
    r = _try("roster", season)
    return r if r is not None else _read("roster", season - 1)


@lru_cache(maxsize=None)
def snaps(season: int) -> pd.DataFrame:
    frames = [f for f in (_try("snaps", y) for y in (season - 1, season)) if f is not None]
    d = pd.concat(frames, ignore_index=True)
    d = d[d.game_type.isin(GAME_TYPES)].copy()
    ids = roster(season)[["pfr_id", "gsis_id"]].dropna().drop_duplicates("pfr_id")
    try:
        prev = _read("roster", season - 1)[["pfr_id", "gsis_id"]].dropna()
        ids = pd.concat([ids, prev]).drop_duplicates("pfr_id")
    except Exception:
        pass
    d = d.merge(ids, left_on="pfr_player_id", right_on="pfr_id", how="left")
    d["gidx"] = d.season * 100 + d.week
    return d


_SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b\.?", re.I)


def norm_name(name: str) -> str:
    n = str(name).lower().replace(".", "").replace("'", "").replace("-", " ")
    n = _SUFFIX.sub("", n)
    return re.sub(r"\s+", " ", n).strip()
