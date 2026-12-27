"""Weekly learning loop: tune the model against real sportsbook lines it has graded.

Data: every main (non-alt), two-way line the site priced in games that are now
final, one line per player/stat/game (alt ladders of the same prop move
together, so they'd overstate the sample).

What it learns (data/learning.json, read by pricing.py):
  1. real-line calibration  p_model = sigmoid(a * logit(p_base) + b)
     p_base is the model after its proxy-line calibration; this second stage
     corrects it against what real lines actually did.
  2. weights  how much to trust the model vs the no-vig market, learned separately for
     receiving props and rushing / passing props, chosen by
     log loss on graded lines.  If the model isn't beating the books, its weight
     falls and it stops recommending phantom edges.
  3. closing-line value (CLV) of the picks, when odds were pulled more than once.

Guardrails against chasing noise:
  * nothing moves until MIN_CAL / MIN_WEIGHT graded lines exist
  * fitted values are shrunk toward the defaults in proportion to sample size
  * each weekly update moves at most halfway (calibration) / MAX_W_STEP (weight)
  * hard bounds on every parameter
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import data

PATH = data.DATA / "learning.json"
DEFAULT_W = 0.40
W_BOUNDS = (0.10, 0.70)
MAX_W_STEP = 0.10
MIN_CAL = 150
MIN_WEIGHT = 100   # graded lines per group
# Starting trust in the model.  Receiving starts lower: it is the model's weakest area in
# the backtest, and in the first 7 games graded against real lines (185 receiving lines)
# the books alone beat any blend, while rushing / passing lines favoured the model.
GROUP_W = {"receiving": 0.20, "rush_pass": 0.40}
RECEIVING = {"receptions", "rec_yds"}
A_BOUNDS, B_BOUNDS = (0.70, 1.30), (-0.30, 0.30)
SHRINK_N = 500  # pseudo-sample pulling fits toward the defaults


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _sig(z):
    return 1 / (1 + np.exp(-z))


def load() -> dict:
    if PATH.exists():
        return json.loads(PATH.read_text())
    return dict(model_weight=DEFAULT_W, cal=dict(a=1.0, b=0.0), n=0, history=[])


def group(stat: str) -> str:
    return "receiving" if stat in RECEIVING else "rush_pass"


def weight(stat: str | None, L: dict | None = None, g: str | None = None) -> float:
    """Model weight for a stat (or a group)."""
    g = g or group(stat)
    return float((L or load()).get("weights", {}).get(g, GROUP_W[g]))


def apply_cal(p_base, L: dict | None = None):
    L = L or load()
    a, b = L["cal"]["a"], L["cal"]["b"]
    return _sig(a * _logit(p_base) + b)


def dataset(weeks_dir) -> pd.DataFrame:
    rows = []
    for f in sorted(weeks_dir.glob("*_*.json")):
        doc = json.loads(f.read_text())
        for o in doc.get("offers", []):
            if (o.get("result") in ("win", "loss") and not o.get("alt") and o.get("side") == "over"
                    and o.get("market_src") == "two-way" and o.get("p_model_base") is not None
                    and not o.get("low_skill")):
                rows.append(dict(week=f.stem, game_id=o["game_id"], player_id=o["player_id"],
                                 stat=o["stat"], line=o["line"], p_base=o["p_model_base"],
                                 p_market=o["p_market"], y=int(o["result"] == "win")))
    df = pd.DataFrame(rows)
    if len(df):
        df = df.drop_duplicates(["game_id", "player_id", "stat"])
    return df


def _logloss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _platt(x_p, y, l2):
    x, y = _logit(x_p), np.asarray(y, float)
    a, b = 1.0, 0.0
    for _ in range(50):
        q = _sig(a * x + b)
        w = q * (1 - q)
        g = np.array([np.sum((q - y) * x) + l2 * (a - 1), np.sum(q - y) + l2 * b])
        H = np.array([[np.sum(w * x * x) + l2, np.sum(w * x)], [np.sum(w * x), np.sum(w) + l2]])
        step = np.linalg.solve(H, g)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-7:
            break
    return float(a), float(b)


def clv_summary(weeks_dir) -> dict:
    vals = []
    for f in sorted(weeks_dir.glob("*_*.json")):
        for e in json.loads(f.read_text()).get("pick_log", []):
            if e.get("clv") is not None:
                vals.append(e["clv"])
    if not vals:
        return dict(n=0, avg=None, beat_close=None)
    v = np.array(vals)
    return dict(n=len(v), avg=float(v.mean()), beat_close=float((v > 0).mean()))


def update(weeks_dir) -> dict:
    prev = load()
    df = dataset(weeks_dir)
    n = len(df)
    out = dict(prev)
    out["n"] = n
    out["updated"] = datetime.now(timezone.utc).isoformat()
    notes = []
    # 1. real-line calibration
    if n >= MIN_CAL:
        a_fit, b_fit = _platt(df.p_base, df.y, l2=50.0)
        k = n / (n + SHRINK_N)
        a_t = 1 + (a_fit - 1) * k
        b_t = b_fit * k
        a = prev["cal"]["a"] + 0.5 * (a_t - prev["cal"]["a"])
        b = prev["cal"]["b"] + 0.5 * (b_t - prev["cal"]["b"])
        out["cal"] = dict(a=float(np.clip(a, *A_BOUNDS)), b=float(np.clip(b, *B_BOUNDS)),
                          a_fit=a_fit, b_fit=b_fit)
        notes.append(f"calibration a={out['cal']['a']:.3f} b={out['cal']['b']:+.3f}")
    else:
        notes.append(f"calibration waiting for data ({n}/{MIN_CAL})")
    # 2. model vs market weight, separately for receiving and for rushing / passing
    p_mod = apply_cal(df.p_base, out) if n else np.array([])
    grp = df.stat.map(group).values if n else np.array([])
    out["weights"] = {g: weight(None, prev, g) for g in GROUP_W}
    out["groups"] = {}
    grid = np.round(np.arange(0.0, 0.81, 0.05), 2)
    for g, w_prev in list(out["weights"].items()):
        m = grp == g
        k = int(m.sum())
        out["groups"][g] = dict(n=k)
        if k < MIN_WEIGHT:
            notes.append(f"{g}: model weight held at {w_prev:.2f} until {MIN_WEIGHT} graded lines ({k} so far)")
            continue
        lm, lk, y = _logit(p_mod[m]), _logit(df.p_market.values[m]), df.y.values[m]
        losses = {float(w): _logloss(_sig(w * lm + (1 - w) * lk), y) for w in grid}
        w_fit = min(losses, key=losses.get)
        w_t = GROUP_W[g] + (w_fit - GROUP_W[g]) * k / (k + SHRINK_N)
        w = w_prev + float(np.clip(w_t - w_prev, -MAX_W_STEP, MAX_W_STEP))
        out["weights"][g] = float(np.clip(w, *W_BOUNDS))
        out["groups"][g]["fit"] = w_fit
        notes.append(f"{g}: model weight {w_prev:.2f} -> {out['weights'][g]:.2f} (best fit {w_fit:.2f}, n={k})")
    out["model_weight"] = out["weights"]["rush_pass"]
    w_line = np.array([out["weights"][g] for g in grp])
    # diagnostics
    if n:
        y = df.y.values
        out["metrics"] = dict(
            logloss_model=_logloss(p_mod, y), logloss_market=_logloss(df.p_market.values, y),
            logloss_blend=_logloss(_sig(w_line * _logit(p_mod) + (1 - w_line) * _logit(df.p_market.values)), y),
            over_rate=float(y.mean()), model_mean=float(np.mean(p_mod)),
            market_mean=float(df.p_market.mean()),
            by_stat={s: int(c) for s, c in df.stat.value_counts().items()})
    out["clv"] = clv_summary(weeks_dir)
    out["notes"] = notes
    hist = prev.get("history", [])
    hist.append(dict(date=out["updated"][:10], n=n, model_weight=out["model_weight"], weights=out["weights"],
                     a=out["cal"]["a"], b=out["cal"]["b"],
                     clv_avg=out["clv"]["avg"]))
    out["history"] = hist[-60:]
    PATH.write_text(json.dumps(out, indent=1))
    return out
