"""Price every offered line (main + alt) and rank them.

For each offer:
  p_model   calibrated model probability (Monte Carlo -> Platt calibration
            fitted walk-forward on completed games)
  p_market  no-vig market probability.  Two-way lines are de-vigged per book and
            averaged.  One-way alt lines get a market probability from the
            *market-implied distribution*: the model's simulated shape, rescaled
            so it reproduces the de-vigged main lines, then read off at the alt.
  p         blend in log-odds: w*logit(p_model) + (1-w)*logit(p_market).  Books
            are sharp; w (default 0.4) is how much you trust the model over them.
  EV        p * decimal_odds - 1      Kelly  (p*d - 1)/(d - 1), shown at 1/4.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import backtest, data, learn
from .odds import american_to_decimal, implied_prob

CAL_PATH = data.DATA / "calibration.json"
CAL_ALIAS = {"rush_rec_yds": "rec_yds", "pass_rush_yds": "pass_yds"}
LOW_SKILL = {"pass_int"}  # no out-of-sample skill in backtest
ONE_WAY_OVERROUND = {"anytime_td": 1.07}
DEFAULT_ONE_WAY = 1.05


def load_cal():
    if CAL_PATH.exists():
        return {k: tuple(v) for k, v in json.loads(CAL_PATH.read_text()).items()}
    return {}


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _sig(z):
    return 1 / (1 + np.exp(-z))


def _p_over(arr, line):
    """P(X > line), conditioning out pushes on whole-number lines."""
    gt = (arr > line).mean()
    if float(line).is_integer():
        eq = (arr == line).mean()
        return gt / max(1 - eq, 1e-9)
    return gt


def match_players(offers: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    meta = meta.copy()
    meta["key"] = meta.player.map(data.norm_name)
    meta["last"] = meta.key.str.split().str[-1]
    meta["fi"] = meta.key.str[0]
    o = offers.copy()
    o["key"] = o.player.map(data.norm_name)
    m1 = o.merge(meta[["key", "player_id"]].drop_duplicates("key"), on="key", how="left")
    miss = m1.player_id.isna()
    if miss.any():  # fallback: first initial + last name (e.g. "D.J. Moore" vs "DJ Moore")
        alt = meta.drop_duplicates(["fi", "last"])
        k = m1.loc[miss, "key"]
        fb = pd.DataFrame({"fi": k.str[0], "last": k.str.split().str[-1]}, index=k.index)
        fb = fb.merge(alt[["fi", "last", "player_id"]], on=["fi", "last"], how="left")
        m1.loc[miss, "player_id"] = fb.player_id.values
    unmatched = m1[m1.player_id.isna()].player.unique()
    if len(unmatched):
        print(f"  {len(unmatched)} odds names not matched to a projected player "
              f"(inactive, low usage or not in slate): {', '.join(map(str, unmatched[:12]))}"
              + (" ..." if len(unmatched) > 12 else ""))
    return m1.dropna(subset=["player_id"])


def market_fair(o: pd.DataFrame) -> pd.DataFrame:
    """No-vig P(over) per (player, stat, line) from two-way pricing, averaged over books."""
    o = o.copy()
    o["imp"] = implied_prob(o.price)
    piv = o.pivot_table(index=["player_id", "stat", "line", "book"], columns="side", values="imp",
                        aggfunc="max")
    if "over" not in piv or "under" not in piv:
        return pd.DataFrame(columns=["player_id", "stat", "line", "fair_over", "n_books"])
    piv = piv.dropna(subset=["over", "under"])
    piv["fair_over"] = piv.over / (piv.over + piv.under)  # multiplicative de-vig
    f = piv.groupby(["player_id", "stat", "line"]).fair_over.agg(["mean", "size"]).reset_index()
    return f.rename(columns={"mean": "fair_over", "size": "n_books"})


def market_scale(arr: np.ndarray, pts: pd.DataFrame) -> float | None:
    """Scale s so that P(s*X > line) matches the de-vigged market at two-way lines."""
    if pts.empty:
        return None
    grid = np.linspace(0.5, 1.8, 131)
    tgt = _logit(pts.fair_over.values)
    w = pts.n_books.values
    best, err = None, np.inf
    for s in grid:
        pm = np.array([_p_over(arr * s, L) for L in pts.line])
        e = np.sum(w * (_logit(pm) - tgt) ** 2)
        if e < err:
            best, err = s, e
    return float(best)


def price(offers: pd.DataFrame, sims: dict, meta: pd.DataFrame, model_weight=None,
          history: pd.DataFrame | None = None) -> pd.DataFrame:
    cal = load_cal()
    L = learn.load()  # weekly learning loop: real-line calibration + model/market weight
    if model_weight is None:
        model_weight = L["model_weight"]
    o = match_players(offers, meta)
    o = o[[(pid, st) in sims for pid, st in zip(o.player_id, o.stat)]]
    fair = market_fair(o)
    fair_idx = fair.set_index(["player_id", "stat", "line"])
    scales = {}
    for (pid, st), pts in fair.groupby(["player_id", "stat"]):
        if st != "anytime_td":
            scales[(pid, st)] = market_scale(sims[(pid, st)], pts)
    rows = []
    for r in o.itertuples(index=False):
        arr = sims[(r.player_id, r.stat)]
        p_raw = float(arr.mean()) if r.stat == "anytime_td" else _p_over(arr, r.line)
        ab = cal.get(CAL_ALIAS.get(r.stat, r.stat))
        p_base = float(backtest.apply_cal(p_raw, ab)) if ab else p_raw
        p_cal = float(learn.apply_cal(p_base, L))
        # market probability of OVER
        key = (r.player_id, r.stat, r.line)
        if key in fair_idx.index:
            pm, src = float(fair_idx.loc[key, "fair_over"]), "two-way"
        elif scales.get((r.player_id, r.stat)):
            pm, src = _p_over(arr * scales[(r.player_id, r.stat)], r.line), "market-dist"
        else:  # one-way only: strip a typical overround
            ov = ONE_WAY_OVERROUND.get(r.stat, DEFAULT_ONE_WAY)
            imp = float(implied_prob(r.price))
            pm = imp / ov if r.side == "over" else 1 - imp / ov
            src = "one-way"
        if r.side == "under":
            p_m, p_k, p_r, p_b = 1 - pm, 1 - p_cal, 1 - p_raw, 1 - p_base
        else:
            p_m, p_k, p_r, p_b = pm, p_cal, p_raw, p_base
        p = float(_sig(model_weight * _logit(p_k) + (1 - model_weight) * _logit(p_m)))
        d = float(american_to_decimal(r.price))
        ev = p * d - 1
        kelly = max((p * d - 1) / (d - 1), 0)
        rows.append(dict(book=r.book, player_id=r.player_id, player=r.player, stat=r.stat,
                         side=r.side, line=r.line, price=int(r.price), alt=bool(r.alt),
                         p_model_raw=p_r, p_model_base=p_b, p_model=p_k, p_market=p_m, market_src=src, p=p,
                         edge=p_k - p_m, ev=ev, kelly_q=kelly / 4,
                         low_skill=r.stat in LOW_SKILL))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.merge(meta, on="player_id", how="left", suffixes=("", "_m"))
    if history is not None:
        df = add_history(df, history)
    return df


HIST_COL = {"pass_yds": "passing_yards", "pass_att": "attempts", "pass_cmp": "completions",
            "pass_tds": "passing_tds", "pass_int": "passing_interceptions",
            "rush_yds": "rushing_yards", "rush_att": "carries", "receptions": "receptions",
            "rec_yds": "receiving_yards"}


def with_combos(st: pd.DataFrame) -> pd.DataFrame:
    return st.assign(rush_rec_yds=st.rushing_yards + st.receiving_yards,
                     pass_rush_yds=st.passing_yards + st.rushing_yards,
                     anytime_td=(st.rushing_tds + st.receiving_tds).astype(float))


def add_history(df, st):
    """Hit rates at each offered line: last 5 / last 10 games, and this season
    (hits / games played, e.g. 4/12).  `st` must hold only games before this week."""
    st = with_combos(st.sort_values("gidx"))
    logs = {pid: g for pid, g in st.groupby("player_id")}
    hr5, hr10, avg, sk, sn = [], [], [], [], []
    for r in df.itertuples(index=False):
        h = logs.get(r.player_id)
        col = HIST_COL.get(r.stat, r.stat)
        if h is None or col not in h:
            hr5.append(np.nan); hr10.append(np.nan); avg.append(np.nan); sk.append(np.nan); sn.append(np.nan)
            continue
        season = int(str(r.game_id)[:4])
        hs = h[h.season == season][col].values
        v = h[col].values[-10:]
        line = 0.5 if r.stat == "anytime_td" else r.line
        hit = (v > line) if r.side == "over" else (v < line)
        hit_s = (hs > line) if r.side == "over" else (hs < line)
        hr5.append(hit[-5:].mean()); hr10.append(hit.mean()); avg.append(v.mean())
        sk.append(int(hit_s.sum())); sn.append(len(hs))
    df["hit_l5"], df["hit_l10"], df["avg_l10"] = hr5, hr10, avg
    df["szn_hits"], df["szn_games"] = sk, sn
    return df


def rank(df: pd.DataFrame, min_ev=0.0, min_p_value=0.40, top=25, include_low_skill=False,
         max_favorite=-400):
    d = df[df.price >= max_favorite].copy()  # drop -1000 style alts: tiny payout, all juice
    if not include_low_skill:
        d = d[~d.low_skill]
    # best price per exact bet across books
    d = d.sort_values("ev", ascending=False).drop_duplicates(["player_id", "stat", "side", "line"])
    one = ["player_id", "stat", "side"]  # one line per player/stat/side in each list
    likeliest = (d[d.ev >= min_ev].sort_values("p", ascending=False)
                 .drop_duplicates(one).head(top))
    value = (d[(d.p >= min_p_value) & (d.edge > 0)].sort_values("ev", ascending=False)
             .drop_duplicates(one).head(top))
    # "best bets": likely AND +EV AND model agrees with direction
    core = d[(d.p >= 0.58) & (d.ev >= 0.03) & (d.edge > 0)].copy()
    core["score"] = core.ev * core.p
    core = core.sort_values("score", ascending=False).drop_duplicates(one).head(top)
    return dict(best_bets=core, likeliest=likeliest, best_value=value, all=d)
