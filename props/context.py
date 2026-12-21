"""Team context: pace, scheme tendencies, defensive profiles and game environment.

Everything is computed *as of* a game index G (season*100+week) using only games
strictly before G, with recency weighting (half-life 8 games, spanning seasons)
and shrinkage toward league average.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import data, weather

HALF_LIFE = 8
WINDOW = 17


@lru_cache(maxsize=None)
def _positions(season: int) -> pd.Series:
    s = data.stats(season).sort_values("gidx")
    return s.groupby("player_id").position.last()


@lru_cache(maxsize=None)
def team_games(season: int):
    """Per team-game offense and defense aggregates."""
    p = data.pbp(season)
    sc = p[p.play_type.isin(["pass", "run"])].copy()
    # play_type 'pass' excludes scrambles (which nflverse tags pass=1 but play_type='run')
    sc["is_pass_att"] = ((sc.play_type == "pass") & (sc.sack != 1)).astype(int)
    sc["is_rush"] = (sc.play_type == "run").astype(int)
    sc["neutral"] = sc.wp.between(0.2, 0.8) & (sc.qtr <= 3)
    sc["blitz"] = (sc.n_blitzers.fillna(0) > 0).astype(float).where(sc.n_blitzers.notna())
    sc["stacked"] = (sc.n_defense_box >= 8).astype(float).where(sc.n_defense_box.notna())
    sc["light"] = (sc.n_defense_box <= 6).astype(float).where(sc.n_defense_box.notna())
    sc["pos"] = sc.receiver_player_id.map(_positions(season))
    sc["ryds"] = sc.yards_gained.where(sc.is_rush == 1, 0)
    sc["pyds"] = sc.yards_gained.where(sc.is_pass_att == 1, 0)
    sc["cmp"] = sc.complete_pass.fillna(0)
    for pos in ("WR", "TE", "RB"):
        m = (sc.pos == pos) & (sc.is_pass_att == 1)
        sc[f"tgt_{pos}"] = m.astype(int)
        sc[f"yds_{pos}"] = sc.yards_gained.where(m, 0)
        sc[f"rec_{pos}"] = sc.cmp.where(m, 0)
    db = sc.qb_dropback == 1
    sc["db_epa"] = sc.epa.where(db, 0)
    sc["ru_epa"] = sc.epa.where(sc.is_rush == 1, 0)
    sc["blitz_db"] = sc.blitz.where(db)
    sc["box_run"] = sc.stacked.where(sc.is_rush == 1)
    sc["light_run"] = sc.light.where(sc.is_rush == 1)
    sc["n_pass_oe"] = sc.pass_oe.where(sc.neutral)
    sc["n_play"] = sc.neutral.astype(int)
    agg = dict(plays=("play_type", "size"), pass_att=("is_pass_att", "sum"),
               dropbacks=("qb_dropback", "sum"), sacks=("sack", "sum"), carries=("is_rush", "sum"),
               pyds=("pyds", "sum"), ryds=("ryds", "sum"), cmp=("cmp", "sum"),
               db_epa=("db_epa", "sum"), ru_epa=("ru_epa", "sum"),
               proe=("n_pass_oe", "mean"), n_plays=("n_play", "sum"),
               no_huddle=("no_huddle", "mean"), motion=("is_motion", "mean"),
               play_action=("is_play_action", "mean"), screen=("is_screen_pass", "mean"),
               blitz=("blitz_db", "mean"), stacked=("box_run", "mean"), light=("light_run", "mean"),
               tds=("touchdown", "sum"))
    for pos in ("WR", "TE", "RB"):
        agg[f"tgt_{pos}"] = (f"tgt_{pos}", "sum")
        agg[f"yds_{pos}"] = (f"yds_{pos}", "sum")
        agg[f"rec_{pos}"] = (f"rec_{pos}", "sum")
    off = sc.groupby(["game_id", "gidx", "posteam"]).agg(**agg).reset_index().rename(
        columns={"posteam": "team"})
    de = sc.groupby(["game_id", "gidx", "defteam"]).agg(**agg).reset_index().rename(
        columns={"defteam": "team"})
    # Offensive touchdowns only (exclude defensive/return TDs scored against the offense)
    otd = p[(p.pass_touchdown == 1) | (p.rush_touchdown == 1)].groupby(["game_id", "posteam"]).size()
    off["tds"] = off.set_index(["game_id", "team"]).index.map(otd).fillna(0).values
    de["tds"] = de.set_index(["game_id", "team"]).index.map(
        p[(p.pass_touchdown == 1) | (p.rush_touchdown == 1)].groupby(["game_id", "defteam"]).size()
    ).fillna(0).values
    return off, de


def _weighted(df: pd.DataFrame, G: int) -> pd.DataFrame:
    d = df[df.gidx < G].sort_values("gidx")
    d = d.groupby("team").tail(WINDOW).copy()
    d["rank"] = d.groupby("team").gidx.rank(ascending=False) - 1
    d["w"] = 0.5 ** (d["rank"] / HALF_LIFE)
    return d


def _wsum(d: pd.DataFrame, cols) -> pd.DataFrame:
    g = d.groupby("team")
    out = pd.DataFrame({c: g.apply(lambda x, c=c: np.nansum(x[c] * x.w)) for c in cols})
    out["games_w"] = g.w.sum()
    out["games"] = g.size()
    return out


def _wmean(d, cols):
    g = d.groupby("team")
    return pd.DataFrame({c: g.apply(lambda x, c=c: np.average(x[c].fillna(x[c].mean() if x[c].notna().any() else 0),
                                                                weights=x.w)) for c in cols})


@lru_cache(maxsize=None)
def profile(season: int, G: int) -> pd.DataFrame:
    """Team profile (offense o_*, defense d_*) as of game index G."""
    off, de = team_games(season)
    sums = ["plays", "pass_att", "dropbacks", "sacks", "carries", "pyds", "ryds", "cmp",
            "db_epa", "ru_epa", "tds"] + [f"{k}_{p}" for k in ("tgt", "yds", "rec") for p in ("WR", "TE", "RB")]
    rates = ["proe", "no_huddle", "motion", "play_action", "screen", "blitz", "stacked", "light"]
    res = {}
    for side, df in (("o", off), ("d", de)):
        d = _weighted(df, G)
        s = _wsum(d, sums)
        r = _wmean(d, rates)
        gw = s.games_w
        t = pd.DataFrame(index=s.index)
        t["games"] = s.games
        t["pass_att_pg"] = s.pass_att / gw
        t["carries_pg"] = s.carries / gw
        t["plays_pg"] = s.plays / gw
        t["tds_pg"] = s.tds / gw
        t["ypa"] = s.pyds / s.pass_att
        t["cmp_rate"] = s.cmp / s.pass_att
        t["ypc"] = s.ryds / s.carries
        t["sack_rate"] = s.sacks / s.dropbacks
        t["epa_db"] = s.db_epa / s.dropbacks
        t["epa_rush"] = s.ru_epa / s.carries
        for p in ("WR", "TE", "RB"):
            t[f"ypt_{p}"] = s[f"yds_{p}"] / s[f"tgt_{p}"].clip(1)
            t[f"cr_{p}"] = s[f"rec_{p}"] / s[f"tgt_{p}"].clip(1)
            t[f"tgt_{p}_n"] = s[f"tgt_{p}"]
        for c in rates:
            t[c] = r[c]
        t["carries_n"] = s.carries
        t["pass_att_n"] = s.pass_att
        res[side] = t.add_prefix(side + "_")
    prof = res["o"].join(res["d"], how="outer")
    return prof


def league(prof: pd.DataFrame) -> pd.Series:
    return prof.mean(numeric_only=True)


def shrink_ratio(value, lg, n, k):
    """Ratio to league average, shrunk toward 1 with k pseudo-observations."""
    if pd.isna(value) or pd.isna(lg) or lg == 0:
        return 1.0
    r = value / lg
    return float((r * n + k) / (n + k))


def implied_totals(game: pd.Series):
    """nflverse spread_line > 0 => home favoured by that many points."""
    total = game.total_line if pd.notna(game.total_line) else 44.0
    spread = game.spread_line if pd.notna(game.spread_line) else 0.0
    home = (total + spread) / 2
    return {game.home_team: (home, spread, total), game.away_team: (total - home, -spread, total)}


@lru_cache(maxsize=None)
def env_model(season: int):
    """Fit team pass attempts, carries and offensive TDs from prior-week profiles
    and the Vegas line (spread + implied team total), with weather on pass rate."""
    off, _ = team_games(season)
    sch = data.schedule()
    sch = sch[sch.season.isin([season - 1, season])]
    eff = weather.fit_effects(season)
    hist = weather.historical(season).set_index("game_id")
    rows = []
    for G in sorted(off.gidx.unique()):
        if G % 100 < 4:      # need some history
            continue
        prof = profile(season, int(G))
        for _, g in sch[(sch.season * 100 + sch.week) == G].iterrows():
            it = implied_totals(g)
            cond = hist.loc[g.game_id].to_dict() if g.game_id in hist.index else {"indoor": True}
            wm = weather.multipliers(cond, eff)
            for team, opp in ((g.home_team, g.away_team), (g.away_team, g.home_team)):
                if team not in prof.index or opp not in prof.index:
                    continue
                o = off[(off.game_id == g.game_id) & (off.team == team)]
                if o.empty:
                    continue
                imp, spr, tot = it[team]
                rows.append(dict(
                    pass_att=o.pass_att.iloc[0], carries=o.carries.iloc[0], tds=o.tds.iloc[0],
                    o_pa=prof.at[team, "o_pass_att_pg"], d_pa=prof.at[opp, "d_pass_att_pg"],
                    o_ca=prof.at[team, "o_carries_pg"], d_ca=prof.at[opp, "d_carries_pg"],
                    o_td=prof.at[team, "o_tds_pg"], d_td=prof.at[opp, "d_tds_pg"],
                    proe=np.nan_to_num(prof.at[team, "o_proe"]), spread=spr, implied=imp,
                    wx=wm["passrate"] - 1))
    df = pd.DataFrame(rows).dropna()
    models = {}
    specs = {
        "pass_att": ["o_pa", "d_pa", "proe", "spread", "implied", "wx"],
        "carries": ["o_ca", "d_ca", "proe", "spread", "implied", "wx"],
        "tds": ["o_td", "d_td", "implied"],
    }
    for y, xs in specs.items():
        X = np.column_stack([np.ones(len(df))] + [df[x].values for x in xs])
        b, *_ = np.linalg.lstsq(X, df[y].values, rcond=None)
        resid = df[y].values - X @ b
        models[y] = dict(coef=dict(zip(["const"] + xs, b)), sd=float(resid.std()),
                         mean=float(df[y].mean()), n=len(df))
    return models


def game_env(season: int, game: pd.Series, G: int, use_forecast=True) -> dict:
    """Expected team volumes for both teams in a game."""
    prof = profile(season, G)
    models = env_model(season)
    eff = weather.fit_effects(season)
    if G < season * 100 + 99 and pd.notna(game.get("home_score")):
        hist = weather.historical(season).set_index("game_id")
        cond = hist.loc[game.game_id].to_dict() if game.game_id in hist.index else \
            weather.game_conditions(game, use_forecast)
        cond["source"] = cond.get("source", "observed")
    else:
        cond = weather.game_conditions(game, use_forecast)
    wm = weather.multipliers(cond, eff)
    it = implied_totals(game)
    out = {"weather": cond, "wx_mult": wm}
    for team, opp in ((game.home_team, game.away_team), (game.away_team, game.home_team)):
        imp, spr, tot = it[team]
        feats = dict(o_pa=prof.at[team, "o_pass_att_pg"], d_pa=prof.at[opp, "d_pass_att_pg"],
                     o_ca=prof.at[team, "o_carries_pg"], d_ca=prof.at[opp, "d_carries_pg"],
                     o_td=prof.at[team, "o_tds_pg"], d_td=prof.at[opp, "d_tds_pg"],
                     proe=np.nan_to_num(prof.at[team, "o_proe"]), spread=spr, implied=imp,
                     wx=wm["passrate"] - 1, const=1.0)
        e = {}
        for y, m in models.items():
            e[y] = sum(c * feats[k] for k, c in m["coef"].items())
            e[y + "_sd"] = m["sd"]
        out[team] = dict(opp=opp, implied=imp, spread=spr, total=tot,
                         home=(team == game.home_team), **e)
    return out
