"""Walk-forward backtest on completed games.

Historical sportsbook prop lines aren't in the free data, so each player-stat is
tested against a proxy line = the player's median over his previous 6 games,
rounded to x.5 (roughly where books open).  What we test is *calibration*: when
the model says 70%, does it hit ~70%?  That is the property the ranking needs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data, projection

ACTUAL = {"pass_yds": "passing_yards", "pass_att": "attempts", "pass_cmp": "completions",
          "pass_tds": "passing_tds", "pass_int": "passing_interceptions", "rush_yds": "rushing_yards",
          "rush_att": "carries", "receptions": "receptions", "rec_yds": "receiving_yards"}


def run(season: int, weeks, n=4000) -> pd.DataFrame:
    st = data.stats(season)
    sch = data.schedule()
    rows = []
    for wk in weeks:
        games = sch[(sch.season == season) & (sch.week == wk) & sch.home_score.notna()]
        sims, meta = projection.project_slate(season, wk, games, use_forecast=False, n=n, seed=wk)
        act = st[(st.season == season) & (st.week == wk)].set_index("player_id")
        prior = st[(st.gidx < season * 100 + wk)].sort_values("gidx").groupby("player_id").tail(6)
        for (pid, stat), arr in sims.items():
            if pid not in act.index:
                continue  # did not play => prop void
            a = act.loc[pid]
            if stat == "anytime_td":
                y = int(a.rushing_tds + a.receiving_tds > 0)
                rows.append(dict(week=wk, pid=pid, stat=stat, line=0.5, p_over=arr.mean(), hit=y,
                                 actual=y, median=np.nan))
                continue
            if stat not in ACTUAL:
                continue
            h = prior[prior.player_id == pid][ACTUAL[stat]]
            if len(h) < 3:
                continue
            line = np.floor(h.median()) + 0.5
            if line < 1:
                continue
            y = a[ACTUAL[stat]]
            rows.append(dict(week=wk, pid=pid, stat=stat, line=line, p_over=(arr > line).mean(),
                             hit=int(y > line), actual=y, median=float(np.median(arr))))
        print(f"week {wk}: {len(rows)} rows", flush=True)
    return pd.DataFrame(rows)


def report(df: pd.DataFrame) -> str:
    out = []
    df = df.copy()
    df["p_side"] = np.maximum(df.p_over, 1 - df.p_over)
    df["hit_side"] = np.where(df.p_over >= 0.5, df.hit, 1 - df.hit)
    brier = ((df.p_over - df.hit) ** 2).mean()
    base = ((df.hit.mean() - df.hit) ** 2).mean()
    out.append(f"rows={len(df)}  Brier={brier:.4f}  (base-rate Brier={base:.4f}, "
               f"skill={1 - brier / base:+.1%})")
    out.append("\nCalibration (model's favoured side):")
    b = pd.cut(df.p_side, [0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1.0])
    t = df.groupby(b, observed=True).agg(n=("hit_side", "size"), predicted=("p_side", "mean"),
                                         actual=("hit_side", "mean"))
    out.append(t.round(3).to_string())
    out.append("\nBy stat:")
    df["err"] = df.p_over - df.hit
    t = df.groupby("stat").agg(n=("hit", "size"), mean_p_over=("p_over", "mean"),
                               actual_over=("hit", "mean"),
                               brier=("err", lambda e: (e ** 2).mean()))
    t["base_brier"] = df.groupby("stat").hit.apply(lambda h: ((h.mean() - h) ** 2).mean())
    t["skill"] = 1 - t.brier / t.base_brier
    out.append(t.round(3).to_string())
    return "\n".join(out)


# ---------------------------------------------------------------- calibration
def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _fit_platt(p, y, l2=1.0):
    """Logistic regression y ~ a*logit(p) + b, lightly regularised toward (1, 0)."""
    x = _logit(np.asarray(p))
    y = np.asarray(y, float)
    a, b = 1.0, 0.0
    for _ in range(50):  # Newton steps
        z = a * x + b
        q = 1 / (1 + np.exp(-z))
        w = q * (1 - q)
        g = np.array([np.sum((q - y) * x) + l2 * (a - 1), np.sum(q - y) + l2 * b])
        H = np.array([[np.sum(w * x * x) + l2, np.sum(w * x)], [np.sum(w * x), np.sum(w) + l2]])
        step = np.linalg.solve(H, g)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-7:
            break
    return float(a), float(b)


def apply_cal(p, ab):
    a, b = ab
    return 1 / (1 + np.exp(-(a * _logit(p) + b)))


def fit_calibration(df: pd.DataFrame) -> dict:
    return {s: _fit_platt(g.p_over, g.hit) for s, g in df.groupby("stat") if len(g) >= 80}


def cv_report(df: pd.DataFrame) -> str:
    """Leave-one-week-out: calibrate on other weeks, score the held-out week."""
    parts = []
    for wk in sorted(df.week.unique()):
        tr, te = df[df.week != wk], df[df.week == wk].copy()
        cal = fit_calibration(tr)
        te["p_over"] = [apply_cal(p, cal[s]) if s in cal else p for p, s in zip(te.p_over, te.stat)]
        parts.append(te)
    return "LEAVE-ONE-WEEK-OUT CALIBRATED\n" + report(pd.concat(parts))
