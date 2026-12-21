"""Monte Carlo projection of every player stat for a game.

volume  = team plays from Vegas line/pace/PROE/weather  x  player share (trend, injuries)
outcome = volume x efficiency (player, shrunk) x defense-vs-position x scheme matchup x weather

Distributions (dispersion parameters measured from 2025-26 play-by-play):
  targets/carries/attempts ~ Poisson with gamma-mixed share (role uncertainty)
  receptions/completions   ~ Binomial
  yards per catch          ~ Gamma (CV 0.84 WR, 0.79 TE, 1.11 RB, 0.9 QB per completion)
  yards per carry          ~ shifted Gamma (mean ypc, sd 6.1, losses allowed)
  TDs                      ~ Poisson, rate scaled with the simulated workload
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import context, players

N_SIMS = 20000
CV_SHARE = {"WR": 0.36, "TE": 0.42, "RB": 0.40, "FB": 0.5, "QB": 0.05}
CV_CARRY = {"RB": 0.33, "QB": 0.50, "WR": 0.6, "TE": 0.6, "FB": 0.5}
CATCH_CV = {"WR": 0.84, "TE": 0.79, "RB": 1.11, "FB": 1.1}
PASS_CMP_CV = 0.90
RUSH_SD, RUSH_SHIFT = 6.1, 3.0

STATS = ["pass_yds", "pass_att", "pass_cmp", "pass_tds", "pass_int", "rush_yds", "rush_att",
         "receptions", "rec_yds", "rush_rec_yds", "pass_rush_yds", "anytime_td"]


def _gamma_share(rng, mean, cv, n):
    if mean <= 0:
        return np.zeros(n)
    k = 1 / cv ** 2
    return rng.gamma(k, mean / k, n)


def _gamma_sum(rng, count, mean_each, cv):
    """Sum of `count` iid gamma(mean_each, cv) draws (vectorised; 0 when count=0)."""
    k = 1 / cv ** 2
    out = np.zeros(len(count))
    m = count > 0
    out[m] = rng.gamma(k * count[m], mean_each / k)
    return out


def matchup(P: pd.Series, prof: pd.DataFrame, opp: str) -> dict:
    lg = context.league(prof)
    d = prof.loc[opp]
    pos = P.position if P.position in ("WR", "TE", "RB") else "RB"
    sr = context.shrink_ratio
    ypt = sr(d[f"d_ypt_{pos}"], lg[f"d_ypt_{pos}"], d[f"d_tgt_{pos}_n"], 150)
    cr = sr(d[f"d_cr_{pos}"], lg[f"d_cr_{pos}"], d[f"d_tgt_{pos}_n"], 150)
    ypc = sr(d.d_ypc, lg.d_ypc, d.d_carries_n, 250)
    cmp_ = sr(d.d_cmp_rate, lg.d_cmp_rate, d.d_pass_att_n, 300)
    ypa = sr(d.d_ypa, lg.d_ypa, d.d_pass_att_n, 300)
    # scheme interactions
    b_d = d.d_blitz if pd.notna(d.d_blitz) else lg.d_blitz
    b_p = P.blitz_faced if P.blitz_faced > 0 else lg.d_blitz
    blitz = ((b_d * P.ypa_blitz_ratio + (1 - b_d) * P.ypa_noblitz_ratio) /
             (b_p * P.ypa_blitz_ratio + (1 - b_p) * P.ypa_noblitz_ratio))
    s_d = d.d_stacked if pd.notna(d.d_stacked) else lg.d_stacked
    s_p = P.stack_faced if P.stack_faced > 0 else lg.d_stacked
    box = ((s_d * P.ypc_stack_ratio + (1 - s_d) * P.ypc_open_ratio) /
           (s_p * P.ypc_stack_ratio + (1 - s_p) * P.ypc_open_ratio))
    return dict(rec_cr=cr, rec_ypr=ypt / cr, rush_ypc=ypc * box, box=box,
                qb_cmp=cmp_, qb_ypcmp=(ypa / cmp_) * blitz, blitz=blitz,
                grade=_grade(P.position, ypt, ypc, ypa))


def _grade(pos, ypt, ypc, ypa):
    v = {"QB": ypa, "RB": 0.5 * ypc + 0.5 * ypt}.get(pos, ypt)
    return "A" if v > 1.08 else "B" if v > 1.03 else "C" if v > 0.97 else "D" if v > 0.92 else "F"


def simulate_player(P: pd.Series, env: dict, team_env: dict, prof: pd.DataFrame,
                    rng: np.random.Generator, n: int = N_SIMS) -> tuple[dict, dict]:
    mu = matchup(P, prof, team_env["opp"])
    wx = env["wx_mult"]
    pos = P.position
    mm = P.manual_mult
    # Team volume uncertainty (shared by pass + rush within this player's sims)
    z = rng.standard_normal(n)
    pa = np.clip(team_env["pass_att"] * (1 + z * team_env["pass_att_sd"] / team_env["pass_att"]), 8, None)
    ca = np.clip(team_env["carries"] + rng.standard_normal(n) * team_env["carries_sd"], 5, None)
    out = {}
    exp_touch = 0.0
    touches = np.zeros(n)
    # --- receiving ---
    if pos in ("WR", "TE", "RB", "FB") and P.tgt_share > 0.005:
        sh = _gamma_share(rng, P.tgt_share * mm, CV_SHARE.get(pos, 0.3), n)
        tg = rng.poisson(pa * sh)
        cr = np.clip(P.cr * mu["rec_cr"] * wx["cmp"] * (1 + (P.qb_factor - 1) * 0.4), 0.2, 0.95)
        rec = rng.binomial(tg, cr)
        ypr = P.ypr * mu["rec_ypr"] * (wx["ypa"] / wx["cmp"]) * (1 + (P.qb_factor - 1) * 0.6)
        ry = _gamma_sum(rng, rec, ypr, CATCH_CV.get(pos, 0.9))
        out["receptions"], out["rec_yds"] = rec, ry
        touches = touches + tg
        exp_touch += team_env["pass_att"] * P.tgt_share * mm
    # --- rushing ---
    if P.car_share > 0.01:
        sh = _gamma_share(rng, P.car_share * mm, CV_CARRY.get(pos, 0.4), n)
        car = rng.poisson(ca * sh)
        ypc = max(P.ypc * mu["rush_ypc"], 1.0)
        k = (ypc + RUSH_SHIFT) ** 2 / RUSH_SD ** 2
        yds = np.zeros(n)
        m = car > 0
        yds[m] = rng.gamma(k * car[m], (ypc + RUSH_SHIFT) / k) - RUSH_SHIFT * car[m]
        out["rush_att"], out["rush_yds"] = car, yds
        touches = touches + car
        exp_touch += team_env["carries"] * P.car_share * mm
    # --- passing ---
    if pos == "QB" and P.is_starter:
        att = np.round(pa * np.clip(P.att_share, 0.85, 1.0) * mm).astype(int)
        cmp_r = np.clip(P.cmp * mu["qb_cmp"] * wx["cmp"], 0.4, 0.8)
        cmp = rng.binomial(att, cmp_r)
        ypcmp = P.ypcmp * mu["qb_ypcmp"] * (wx["ypa"] / wx["cmp"])
        py = _gamma_sum(rng, cmp, ypcmp, PASS_CMP_CV)
        # passing TDs: share of team TDs that come through the air for this team
        lam_ptd = team_env["tds"] * _pass_td_frac(P, team_env) * (pa / team_env["pass_att"])
        out.update(pass_att=att, pass_cmp=cmp, pass_yds=py, pass_tds=rng.poisson(np.clip(lam_ptd, 0, None)),
                   pass_int=rng.poisson(att * P.int_rate * 1.0))
    # --- touchdowns (rush + rec), rate scaled by simulated workload ---
    if P.td_share > 0 and (P.tgt_share > 0.005 or P.car_share > 0.01):
        lam = max(team_env["tds"], 0.3) * P.td_share * mm
        scale = (touches / exp_touch) ** 0.7 if exp_touch > 0 else 1.0
        out["anytime_td"] = (rng.poisson(lam * scale) > 0).astype(int)
    if "rush_yds" in out and "rec_yds" in out:
        out["rush_rec_yds"] = out["rush_yds"] + out["rec_yds"]
    if "rush_yds" in out and "pass_yds" in out:
        out["pass_rush_yds"] = out["rush_yds"] + out["pass_yds"]
    return out, mu


def _pass_td_frac(P, team_env):
    # League ~ 62% of offensive TDs are passing; tilt by team pass rate expectation
    pr = team_env["pass_att"] / (team_env["pass_att"] + team_env["carries"])
    return float(np.clip(0.62 + (pr - 0.57) * 1.2, 0.4, 0.8))


def project_slate(season: int, week: int, games: pd.DataFrame, manual=None,
                  use_forecast=True, seed=7, n=N_SIMS, envs: dict | None = None):
    """Return (sims dict keyed (player_id, stat) -> samples, meta DataFrame per player)."""
    rng = np.random.default_rng(seed)
    G = season * 100 + week
    prof = context.profile(season, G)
    teams = list(pd.unique(games[["home_team", "away_team"]].values.ravel()))
    U = players.team_usage(season, week, teams, manual)
    sims, meta = {}, []
    for _, g in games.iterrows():
        env = context.game_env(season, g, G, use_forecast)
        if envs is not None:
            envs[g.game_id] = env
        for team in (g.home_team, g.away_team):
            te = env[team]
            roster = U[(U.team == team) & (U.p_out < 0.5)]
            for pid, P in roster.iterrows():
                if P.position == "QB" and not P.is_starter:
                    continue
                if P.tgt_share < 0.04 and P.car_share < 0.08 and P.position != "QB":
                    continue
                out, mu = simulate_player(P, env, te, prof, rng, n)
                for stat, arr in out.items():
                    sims[(pid, stat)] = arr
                meta.append(dict(
                    player_id=pid, player=P["name"], team=team, opp=te["opp"], position=P.position,
                    game_id=g.game_id, implied=round(te["implied"], 1), spread=te["spread"],
                    exp_pass_att=round(te["pass_att"], 1), exp_carries=round(te["carries"], 1),
                    tgt_share=round(P.tgt_share, 3), car_share=round(P.car_share, 3),
                    snap=round(P.snap, 2), trend=P.trend, inj_status=P.inj_status,
                    inj_detail=P.inj_detail, notes=P.notes.strip(), matchup=mu["grade"],
                    blitz_adj=round(mu["blitz"], 3), box_adj=round(mu["box"], 3),
                    wind=env["weather"].get("wind_mph"), temp=env["weather"].get("temp_f"),
                    precip=env["weather"].get("precip"), indoor=env["weather"].get("indoor"),
                    wx_source=env["weather"].get("source"),
                    **{f"med_{s}": float(np.median(a)) for s, a in out.items() if s != "anytime_td"},
                    **({"p_td": float(out["anytime_td"].mean())} if "anytime_td" in out else {}),
                ))
    return sims, pd.DataFrame(meta)
