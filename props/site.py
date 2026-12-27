"""Build the per-week JSON that the web interface (site/index.html) reads.

site/weeks/index.json          list of weeks + season record of graded picks
site/weeks/<season>_<wk>.json  games, projections, fair-odds ladders, priced odds, picks

Each run re-projects only games that haven't kicked off.  Games already started
keep their last pre-kickoff snapshot (that is what you could have bet), and
are graded against the box score once nflverse posts it.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest, data, learn, pricing

SITE = data.ROOT / "site"
WEEKS = SITE / "weeks"

LADDER_Q = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
STAT_COL = dict(pricing.HIST_COL)


def week_label(season, week):
    return data.ROUND_NAME.get(week, f"Week {week}")


def _num(x, nd=3):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    if isinstance(x, (np.floating, float)):
        return round(float(x), nd)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, str) or o is None:
        return o
    try:
        if pd.isna(o):
            return None
    except (TypeError, ValueError):
        pass
    return _num(o)


def ladders(sims: dict) -> dict:
    """Calibrated model P(over) at lines spanning the player's 10th-90th percentile."""
    cal = pricing.load_cal()
    center = pricing.load_center()
    L = learn.load()
    out: dict = {}
    for (pid, stat), arr in sims.items():
        ab = cal.get(pricing.CAL_ALIAS.get(stat, stat))
        if stat == "anytime_td":
            p = float(arr.mean())
            pb = float(backtest.apply_cal(p, ab)) if ab else p
            out.setdefault(pid, {})[stat] = [[0.5, float(learn.apply_cal(pb, L))]]
            continue
        lines = sorted({math.floor(q) + 0.5 for q in np.quantile(arr, LADDER_Q)})
        lines = [l for l in lines if l > 0]
        rows = []
        for line_ in lines:
            p = float((arr > line_).mean())
            pb = float(backtest.apply_cal(p, ab)) if ab else p
            pb = float(pricing.recenter(pb, center.get(stat, 0.0)))
            rows.append([line_, float(learn.apply_cal(pb, L))])
        if rows:
            out.setdefault(pid, {})[stat] = rows
    return out


def _offer_key(r):
    return f"{r['player_id']}|{r['stat']}|{r['side']}|{r['line']}"


def _offers_payload(ranked: dict) -> list[dict]:
    d = ranked["all"]
    keep = ["game_id", "player_id", "player", "team", "opp", "position", "stat", "side", "line",
            "price", "book", "alt", "p", "p_model", "p_model_base", "p_market", "market_src", "edge", "ev",
            "kelly_q", "hit_l5", "hit_l10", "avg_l10", "szn_hits", "szn_games", "low_skill"]
    rows = d[[c for c in keep if c in d]].to_dict("records")
    for r in rows:
        r["key"] = _offer_key(r)
    return rows


def _picks(ranked: dict, scope: str) -> list[dict]:
    out = []
    for name in ("best_bets", "best_alts", "likeliest", "best_value"):
        for r in ranked[name].to_dict("records"):
            out.append(dict(scope=scope, list=name, key=_offer_key(r), game_id=r["game_id"]))
    return out


def game_rows(games: pd.DataFrame, env_by_game: dict, injuries: pd.DataFrame, now,
              odds_times: dict | None = None) -> list[dict]:
    odds_times = odds_times or {}
    rows = []
    for g in games.itertuples(index=False):
        ko = g.kickoff
        if pd.notna(g.home_score):
            status = "final"
        elif pd.notna(ko) and ko <= now:
            status = "live"
        else:
            status = "upcoming"
        env = env_by_game.get(g.game_id, {})
        inj = injuries[injuries.team.isin([g.home_team, g.away_team])
                       & injuries.report_status.isin(["Out", "Doubtful", "Questionable"])
                       & injuries.position.isin(["QB", "RB", "WR", "TE"])]
        rows.append(dict(
            id=g.game_id, away=g.away_team, home=g.home_team, game_type=g.game_type,
            kickoff=ko.isoformat() if pd.notna(ko) else None, status=status,
            score=dict(away=g.away_score, home=g.home_score) if status == "final" else None,
            spread=g.spread_line, total=g.total_line, stadium=g.stadium, roof=g.roof,
            implied={t: env[t]["implied"] for t in (g.home_team, g.away_team) if t in env},
            exp_volume={t: dict(pass_att=env[t]["pass_att"], carries=env[t]["carries"],
                                tds=env[t]["tds"]) for t in (g.home_team, g.away_team) if t in env},
            weather=env.get("weather"), odds_time=odds_times.get(g.game_id),
            injuries=[dict(name=x.full_name, team=x.team, pos=x.position, status=x.report_status,
                           detail=x.report_primary_injury, practice=x.practice_status)
                      for x in inj.itertuples(index=False)],
        ))
    return rows


LOG_STATS = list(pricing.HIST_COL) + ["rush_rec_yds", "pass_rush_yds", "anytime_td"]


def season_logs(season: int, week: int, pids) -> dict:
    """This season's per-game values for each player, games before this week."""
    st = data.stats(season)
    st = pricing.with_combos(st[(st.season == season) & (st.week < week) & st.player_id.isin(set(pids))]
                             .sort_values("gidx"))
    out = {}
    for pid, g in st.groupby("player_id"):
        out[pid] = {s: [round(float(x), 1) for x in g[pricing.HIST_COL.get(s, s)]] for s in LOG_STATS}
    return out


def player_rows(meta: pd.DataFrame, logs: dict | None = None) -> list[dict]:
    logs = logs or {}
    rows = []
    for m in meta.to_dict("records"):
        rows.append(dict(
            id=m["player_id"], name=m["player"], team=m["team"], opp=m["opp"], pos=m["position"],
            game_id=m["game_id"], snap=m.get("snap"), tgt_share=m.get("tgt_share"),
            car_share=m.get("car_share"), trend=m.get("trend") or None, matchup=m.get("matchup"),
            blitz_adj=m.get("blitz_adj"), box_adj=m.get("box_adj"),
            inj=m.get("inj_status") if isinstance(m.get("inj_status"), str) else None,
            inj_detail=m.get("inj_detail") if isinstance(m.get("inj_detail"), str) else None,
            notes=m.get("notes") or None,
            med={k[4:]: m[k] for k in m if k.startswith("med_") and m[k] is not None and not pd.isna(m[k])},
            p_td=m.get("p_td"), log=logs.get(m["player_id"]),
        ))
    return rows


def grade(week_doc: dict, season: int, week: int) -> None:
    """Attach actual results to offers in final games (from nflverse box scores)."""
    _clv(week_doc)
    st = data.stats(season)
    st = st[(st.season == season) & (st.week == week)].set_index("player_id")
    if st.empty:
        return
    # the final score posts hours before the box score: wait for the player stats
    posted = set(st.game_id)
    final = {g["id"] for g in week_doc["games"] if g["status"] == "final" and g["id"] in posted}
    for o in week_doc.get("offers", []):
        if o["game_id"] not in final or o.get("result") in ("win", "loss", "push"):
            continue
        pid = o["player_id"]
        if pid not in st.index:
            o["result"] = "void"  # did not play
            continue
        a = st.loc[pid]
        if isinstance(a, pd.DataFrame):
            a = a.iloc[0]
        val = _actual(a, o["stat"])
        o["actual"] = val
        if val == o["line"]:
            o["result"] = "push"
        else:
            over = val > o["line"]
            o["result"] = "win" if over == (o["side"] == "over") else "loss"


def _clv(doc: dict) -> None:
    """Closing-line value: EV of the price taken, measured at the closing no-vig
    probability (the game's last odds pull before kickoff).  Only when the close
    came from a later pull than the one the pick was made on."""
    final = {g["id"]: g for g in doc["games"] if g["status"] in ("final", "live")}
    by_key = {o["key"]: o for o in doc.get("offers", [])}
    for e in doc.get("pick_log", []):
        if e.get("clv_checked") or e["game_id"] not in final:
            continue
        e["clv_checked"] = True
        close_time = final[e["game_id"]].get("odds_time")
        c = by_key.get(e["key"])
        if not c or not close_time or close_time == e.get("odds_time"):
            e["clv"] = None
            continue
        dec = 1 + e["price"] / 100 if e["price"] > 0 else 1 + 100 / abs(e["price"])
        e["p_close"] = c["p_market"]
        e["clv"] = c["p_market"] * dec - 1


def _profit(price, result):
    if result == "win":
        return price / 100 if price > 0 else 100 / abs(price)
    if result == "loss":
        return -1.0
    return 0.0


def _actual(a, stat):
    if stat == "anytime_td":
        return float(a.rushing_tds + a.receiving_tds)
    if stat == "rush_rec_yds":
        return float(a.rushing_yards + a.receiving_yards)
    if stat == "pass_rush_yds":
        return float(a.passing_yards + a.rushing_yards)
    return float(a[STAT_COL[stat]])


def season_record(season: int) -> dict:
    """Record per list, from results.json (every pick posted, nothing dropped)."""
    path, rec = WEEKS / "results.json", {}
    for w in json.loads(path.read_text())["weeks"] if path.exists() else []:
        for p in w["picks"] if w["season"] == season else []:
            if p["result"] not in ("win", "loss", "push"):
                continue
            for name in p["lists"]:
                r = rec.setdefault(name, dict(win=0, loss=0, push=0, units=0.0))
                r[p["result"]] += 1
                r["units"] += p["units"]
    for r in rec.values():
        n = r["win"] + r["loss"]
        r["hit_rate"] = r["win"] / n if n else None
        r["roi"] = r["units"] / (n + r["push"]) if n else None
    return rec


def write_results(season: int) -> None:
    """site/weeks/results.json: every week-level pick ever posted for finished games.

    Taken from the pick log, so a pick stays on the record at the price it was first
    posted even if later news or a line move took it off the page.  If the line moved
    and the same bet was posted again, only the first one counts."""
    path = WEEKS / "results.json"
    old = json.loads(path.read_text())["weeks"] if path.exists() else []
    weeks = [w for w in old if w["season"] != season]
    st = data.stats(season)
    st = st[st.season == season]
    names = st.sort_values("week").groupby("player_id").tail(1).set_index("player_id")
    for f in WEEKS.glob(f"{season}_*.json"):
        doc = json.loads(f.read_text())
        if doc.get("synthetic"):
            continue
        games = {g["id"]: g for g in doc["games"] if g["status"] == "final"}
        offers = {o["key"]: o for o in doc.get("offers", [])}
        box = st[st.week == doc["week"]].drop_duplicates("player_id").set_index("player_id")
        posted = set(box.game_id)
        log = doc.get("pick_log") or [dict(offers[p["key"]], list=p["list"]) for p in doc.get("picks", [])
                                      if p["scope"] == "week" and p["key"] in offers]
        rows, counted = {}, set()
        for e in sorted(log, key=lambda e: e.get("first_seen") or ""):
            g = games.get(e["game_id"])
            pid, stat, side, line = e["key"].split("|")
            line = float(line)
            if not g or (pid, stat, side, e["list"]) in counted:
                continue
            counted.add((pid, stat, side, e["list"]))
            if e["key"] in rows:
                rows[e["key"]]["lists"].append(e["list"])
                continue
            o, who = offers.get(e["key"], {}), names.loc[pid] if pid in names.index else None
            get = lambda k, c: e.get(k) or o.get(k) or (who[c] if who is not None else None)
            val = _actual(box.loc[pid], stat) if pid in box.index else None
            if g["id"] not in posted:
                res = "pending"
            elif val is None:
                res = "void"
            else:
                res = "push" if val == line else "win" if (val > line) == (side == "over") else "loss"
            rows[e["key"]] = dict(
                player=get("player", "player_display_name"), team=get("team", "team"),
                position=get("position", "position"), stat=stat, side=side, line=line, price=e["price"],
                book=e["book"], alt=bool(e.get("alt") or o.get("alt")), p=e["p"], actual=val, result=res,
                units=_profit(e["price"], res), game=f"{g['away']} @ {g['home']}", kickoff=g["kickoff"],
                score=g["score"], posted=e.get("first_seen"), lists=[e["list"]])
        if rows:
            weeks.append(dict(season=season, week=doc["week"], label=doc["label"],
                              picks=sorted(rows.values(), key=lambda r: (r["kickoff"] or "", -r["p"]))))
    weeks.sort(key=lambda w: (w["season"], w["week"]), reverse=True)
    path.write_text(json.dumps(_clean(dict(weeks=weeks)), separators=(",", ":")))


def write_week(season, week, games, env_by_game, injuries, meta, sims, ranked_week,
               ranked_by_game, odds_source, model_weight, synthetic=False, odds_times=None, news=None):
    WEEKS.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now(tz="UTC")
    path = WEEKS / f"{season}_{week:02d}.json"
    prev = json.loads(path.read_text()) if path.exists() else None
    projected = set(meta.game_id.unique()) if len(meta) else set()

    g_rows = game_rows(games, env_by_game, injuries, now, odds_times)
    doc = dict(season=season, week=week, label=week_label(season, week),
               updated=now.isoformat(), odds_source=odds_source, model_weight=model_weight,
               synthetic=synthetic, games=[], players=[], ladders={}, offers=[], picks=[])
    for g in g_rows:
        g["news_after_odds"] = (news or {}).get(g["id"])
    prev_games = {g["id"]: g for g in prev["games"]} if prev else {}
    for g in g_rows:
        if g["id"] in projected or g["id"] not in prev_games:
            doc["games"].append(g)
        else:  # keep pre-kickoff snapshot, update status/score only
            old = prev_games[g["id"]]
            old.update(status=g["status"], score=g["score"])
            doc["games"].append(old)
    # carry over players / offers / picks of games not re-projected this run
    if prev:
        keep = {g["id"] for g in doc["games"]} - projected
        doc["players"] = [p for p in prev["players"] if p["game_id"] in keep]
        doc["offers"] = [o for o in prev["offers"] if o["game_id"] in keep]
        doc["picks"] = [p for p in prev.get("picks", []) if p["game_id"] in keep and p["scope"] != "week"]
        ids = {p["id"] for p in doc["players"]}
        doc["ladders"] = {k: v for k, v in prev.get("ladders", {}).items() if k in ids}
        week_picks_prev = [p for p in prev.get("picks", []) if p["scope"] == "week" and p["game_id"] in keep]
    else:
        week_picks_prev = []
    if len(meta):
        doc["players"] += player_rows(meta, season_logs(season, week, meta.player_id.unique()))
        doc["ladders"].update(ladders(sims))
    # week-level picks: earlier locked picks for started games + fresh picks for upcoming
    doc["picks"] += week_picks_prev
    if ranked_week is not None:
        doc["offers"] += _offers_payload(ranked_week)
        doc["picks"] += [p for p in _picks(ranked_week, "week") if p["game_id"] in projected]
        for gid, rk in ranked_by_game.items():
            doc["picks"] += _picks(rk, gid)
    # pick log: price/probability when each week-level pick was FIRST recommended
    log = list(prev.get("pick_log", [])) if prev else []
    seen = {(e["key"], e["list"]) for e in log}
    odds_time = {g["id"]: g.get("odds_time") for g in doc["games"]}
    by_key = {o["key"]: o for o in doc["offers"]}
    for p in doc["picks"]:
        if p["scope"] != "week" or (p["key"], p["list"]) in seen or p["game_id"] not in projected:
            continue
        o = by_key.get(p["key"])
        if o:
            seen.add((p["key"], p["list"]))
            log.append(dict(key=p["key"], game_id=p["game_id"], list=p["list"], first_seen=now.isoformat(),
                            odds_time=odds_time.get(p["game_id"]), price=o["price"], book=o["book"],
                            p=o["p"], p_market=o["p_market"], ev=o["ev"],
                            **{k: o.get(k) for k in ("player", "team", "position", "alt")}))
    doc["pick_log"] = log
    grade(doc, season, week)
    doc["has_odds"] = bool(doc["offers"])
    path.write_text(json.dumps(_clean(doc), separators=(",", ":")))
    # index
    idx_path = WEEKS / "index.json"
    idx = json.loads(idx_path.read_text()) if idx_path.exists() else {"weeks": []}
    idx["weeks"] = [w for w in idx["weeks"] if not (w["season"] == season and w["week"] == week)]
    idx["weeks"].append(dict(season=season, week=week, label=doc["label"], file=path.name,
                             n_games=len(doc["games"]), updated=doc["updated"]))
    idx["weeks"].sort(key=lambda w: (w["season"], w["week"]), reverse=True)
    idx["current"] = dict(season=season, week=week)
    idx["updated"] = doc["updated"]
    idx.setdefault("record", {})[str(season)] = season_record(season)
    idx["learning"] = learning_summary()
    idx_path.write_text(json.dumps(_clean(idx), indent=1))
    return path


def learning_summary() -> dict:
    L = learn.load()
    return dict(n=L.get("n", 0), model_weight=L["model_weight"], cal=L["cal"],
                weights={g: learn.weight(None, L, g) for g in learn.GROUP_W}, groups=L.get("groups", {}),
                metrics=L.get("metrics"), clv=L.get("clv"), notes=L.get("notes", []),
                updated=L.get("updated"), min_cal=learn.MIN_CAL, min_weight=learn.MIN_WEIGHT,
                history=L.get("history", [])[-12:])


def regrade(season: int) -> None:
    """Re-grade every stored week of a season (box scores arrive after the run)."""
    sch = data.schedule()
    for f in sorted(WEEKS.glob(f"{season}_*.json")):
        doc = json.loads(f.read_text())
        wk = doc["week"]
        scores = sch[(sch.season == season) & (sch.week == wk)].set_index("game_id")
        for g in doc["games"]:
            if g["id"] in scores.index and pd.notna(scores.at[g["id"], "home_score"]):
                g["status"] = "final"
                g["score"] = dict(away=scores.at[g["id"], "away_score"], home=scores.at[g["id"], "home_score"])
        grade(doc, season, wk)
        f.write_text(json.dumps(_clean(doc), separators=(",", ":")))
    write_results(season)
    idx_path = WEEKS / "index.json"
    if idx_path.exists():
        idx = json.loads(idx_path.read_text())
        idx.setdefault("record", {})[str(season)] = season_record(season)
        idx["learning"] = learning_summary()
        idx_path.write_text(json.dumps(_clean(idx), indent=1))
