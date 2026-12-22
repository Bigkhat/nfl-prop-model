"""Sportsbook odds: main + alternate player-prop lines.

Sources
  * The Odds API (https://the-odds-api.com) -- set ODDS_API_KEY.  Pulls every
    US book it covers, main and *_alternate markets, per event.
  * Any CSV with columns: book,player,stat,side,line,price[,home_team,away_team]
    (side = over/under, price = American odds, stat = one of projection.STATS)
  * --demo: SYNTHETIC lines for exercising the pipeline only.  Not real prices.
"""
from __future__ import annotations

import json
import os
import subprocess
import urllib.parse

import numpy as np
import pandas as pd

API = "https://api.the-odds-api.com/v4"
SPORT = "americanfootball_nfl"

MARKETS = {  # odds-api key -> our stat
    "player_pass_yds": "pass_yds", "player_pass_tds": "pass_tds",
    "player_pass_attempts": "pass_att", "player_pass_completions": "pass_cmp",
    "player_pass_interceptions": "pass_int", "player_rush_yds": "rush_yds",
    "player_rush_attempts": "rush_att", "player_receptions": "receptions",
    "player_reception_yds": "rec_yds", "player_rush_reception_yds": "rush_rec_yds",
    "player_pass_rush_yds": "pass_rush_yds", "player_anytime_td": "anytime_td",
    "player_pass_yds_alternate": "pass_yds", "player_pass_tds_alternate": "pass_tds",
    "player_rush_yds_alternate": "rush_yds", "player_receptions_alternate": "receptions",
    "player_reception_yds_alternate": "rec_yds", "player_rush_attempts_alternate": "rush_att",
    "player_rush_reception_yds_alternate": "rush_rec_yds",
    "player_pass_completions_alternate": "pass_cmp", "player_pass_attempts_alternate": "pass_att",
}

TEAM_ABBR = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL",
    "Buffalo Bills": "BUF", "Carolina Panthers": "CAR", "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE", "Dallas Cowboys": "DAL",
    "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX",
    "Kansas City Chiefs": "KC", "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC",
    "Los Angeles Rams": "LA", "Miami Dolphins": "MIA", "Minnesota Vikings": "MIN",
    "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT",
    "San Francisco 49ers": "SF", "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN", "Washington Commanders": "WAS",
}


def _get(path: str, **params):
    params["apiKey"] = os.environ["ODDS_API_KEY"]
    url = f"{API}{path}?{urllib.parse.urlencode(params)}"
    r = subprocess.run(["curl", "-s", "--max-time", "30", "-w", "\n%{http_code}", url],
                       capture_output=True, text=True)
    body, _, code = r.stdout.rpartition("\n")
    if code != "200":
        raise RuntimeError(f"odds api {code}: {body[:300]}")
    return json.loads(body)


# Left out of the normal pull to save credits: interceptions (the model has no skill there)
# and alternates for attempts / completions.  Name them in ODDS_MARKETS to get them back.
SKIP_MARKETS = {"player_pass_interceptions", "player_rush_attempts_alternate",
                "player_pass_completions_alternate", "player_pass_attempts_alternate"}

# Early look at the whole week: core props and their alternate lines (up to 11 credits a game)
PREVIEW_MARKETS = ["player_pass_yds", "player_pass_tds", "player_rush_yds",
                   "player_receptions", "player_reception_yds", "player_anytime_td"]
PREVIEW_ALTS = ["player_pass_yds_alternate", "player_pass_tds_alternate", "player_rush_yds_alternate",
                "player_receptions_alternate", "player_reception_yds_alternate"]


def fetch_api(regions="us", bookmakers=None, markets=None, event_filter=None) -> pd.DataFrame:
    """Each (event x market x region) costs API credits; narrow with bookmakers/markets.
    Env overrides: ODDS_BOOKS (comma list), ODDS_MARKETS (comma list of odds-api keys)."""
    def _env_list(name):  # tolerate spaces / line breaks pasted into GitHub variables
        return [x.strip().lower() for x in os.environ.get(name, "").replace("\n", ",").split(",") if x.strip()]
    bookmakers = bookmakers or ",".join(_env_list("ODDS_BOOKS")) or None
    if not markets and _env_list("ODDS_MARKETS"):
        markets = _env_list("ODDS_MARKETS")
    if "ODDS_API_KEY" not in os.environ:
        raise SystemExit("Set ODDS_API_KEY (free key at the-odds-api.com) or pass --odds FILE.csv")
    events = _get(f"/sports/{SPORT}/events")
    markets = markets or [m for m in MARKETS if m not in SKIP_MARKETS]
    rows = []
    for ev in events:
        home, away = TEAM_ABBR.get(ev["home_team"]), TEAM_ABBR.get(ev["away_team"])
        if event_filter and not event_filter(home, away, pd.Timestamp(ev["commence_time"])):
            continue
        params = dict(regions=regions, oddsFormat="american")
        if bookmakers:
            params = dict(bookmakers=bookmakers, oddsFormat="american")
        # request in chunks; drop markets the plan/book doesn't support
        for i in range(0, len(markets), 8):
            chunk = markets[i:i + 8]
            try:
                data = _get(f"/sports/{SPORT}/events/{ev['id']}/odds", markets=",".join(chunk), **params)
            except RuntimeError as e:
                print(f"  warn {away}@{home} {chunk}: {e}")
                continue
            for bk in data.get("bookmakers", []):
                for mk in bk["markets"]:
                    stat = MARKETS.get(mk["key"])
                    for o in mk["outcomes"]:
                        side = o["name"].lower()
                        if stat == "anytime_td":
                            side = {"yes": "over", "no": "under"}.get(side, side)
                        rows.append(dict(book=bk["key"], event_id=ev["id"], home_team=home,
                                         away_team=away, commence=ev["commence_time"],
                                         player=o.get("description"), stat=stat, side=side,
                                         line=o.get("point", 0.5), price=o["price"],
                                         alt=mk["key"].endswith("_alternate")))
    df = pd.DataFrame(rows)
    return df


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["side"] = df.side.str.lower()
    if "alt" not in df:
        df["alt"] = False
    return df


def demo_odds(meta: pd.DataFrame, sims: dict, hist_median: dict, seed=1) -> pd.DataFrame:
    """SYNTHETIC odds for testing.  A fake 'market' sets lines at the player's
    recent median and prices an alt ladder off a noisy copy of the model."""
    rng = np.random.default_rng(seed)
    rows = []
    for (pid, stat), arr in sims.items():
        m = meta[meta.player_id == pid]
        if m.empty:
            continue
        m = m.iloc[0]
        noise = rng.normal(1, 0.08)
        if stat == "anytime_td":
            p = np.clip(arr.mean() * noise, 0.02, 0.9)
            for book, vig in (("demo_book_a", 1.06), ("demo_book_b", 1.08)):
                rows.append(_row(book, m, stat, "over", 0.5, p * vig))
            continue
        base = hist_median.get((pid, stat))
        if base is None or base < 1:
            continue
        line = np.floor(base) + 0.5
        step = {"pass_yds": 25, "rush_yds": 10, "rec_yds": 10, "rush_rec_yds": 10,
                "receptions": 1, "pass_tds": 1, "rush_att": 3, "pass_att": 3, "pass_cmp": 2,
                "pass_int": 1, "pass_rush_yds": 25}.get(stat, 5)
        x = arr * noise
        for book, vig in (("demo_book_a", 1.045), ("demo_book_b", 1.05)):
            po = np.clip((x > line).mean(), 0.03, 0.97)
            shade = rng.normal(0, 0.02)
            rows.append(_row(book, m, stat, "over", line, (po + shade) * vig))
            rows.append(_row(book, m, stat, "under", line, (1 - po - shade) * vig))
        for k in (-3, -2, -1, 1, 2, 3):
            L = line + k * step
            if L <= 0:
                continue
            po = np.clip((x > L).mean() * vig, 0.02, 0.97)
            rows.append(_row("demo_book_a", m, stat, "over", L, po * 1.04, alt=True))
    return pd.DataFrame(rows)


def _row(book, m, stat, side, line, implied, alt=False):
    implied = float(np.clip(implied, 0.02, 0.98))
    price = -round(100 * implied / (1 - implied)) if implied >= 0.5 else round(100 * (1 - implied) / implied)
    return dict(book=book, event_id=m.game_id, home_team=None, away_team=None, player=m.player,
                stat=stat, side=side, line=line, price=int(price), alt=alt)


def american_to_decimal(a):
    a = np.asarray(a, float)
    return np.where(a > 0, 1 + a / 100, 1 + 100 / np.abs(a))


def implied_prob(a):
    return 1 / american_to_decimal(a)
