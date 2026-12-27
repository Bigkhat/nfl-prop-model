#!/usr/bin/env python3
"""NFL player prop model.

  python run.py refresh                      # pull latest nflverse data
  python run.py backtest --weeks 5-15        # walk-forward test + fit calibration
  python run.py slate [--week N] [--odds api|FILE.csv|demo] [--model-weight 0.4]

Outputs go to ./output: props_wkN.html (ranked report) and props_wkN.csv (every line priced).
Manual news adjustments: data/adjustments.csv  (player,p_out,mult,note)
Weather overrides:       data/weather_overrides.csv (game_id,temp_f,wind_mph,precip_in)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from props import backtest, data, learn, odds, players, pricing, projection, report

OUT = Path(__file__).resolve().parent / "output"


def current_season_week():
    sl = current_slate()
    if sl:
        return sl[0], sl[1]
    s = data.schedule()
    s = s[s.season == s.season.max()]
    pending = s[s.home_score.isna()]
    wk = int(pending.week.min()) if len(pending) else int(s.week.max())
    return int(s.season.max()), wk


def cmd_backtest(a):
    season = a.season or current_season_week()[0]
    if a.weeks == "recent":  # last 10 completed weeks of the season (playoffs included)
        s = data.schedule()
        done = s[(s.season == season) & s.home_score.notna()].week
        if done.empty or done.max() < 6:
            print("too early in the season to recalibrate; keeping existing calibration")
            return
        hi = int(done.max())
        lo = max(5, hi - 9)
    else:
        lo, hi = map(int, a.weeks.split("-"))
    df = backtest.run(season, range(lo, hi + 1), n=a.sims)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "backtest.csv", index=False)
    text = backtest.report(df) + "\n\n" + backtest.cv_report(df)
    print(text)
    cal = backtest.fit_calibration(df)
    pricing.CAL_PATH.write_text(json.dumps(cal, indent=1))
    (OUT / "backtest.txt").write_text(text)
    print(f"\ncalibration saved -> {pricing.CAL_PATH}")


def cmd_slate(a):
    fixed = a.model_weight is not None
    if not fixed:
        a.model_weight = learn.load()["model_weight"]
    season, wk = current_season_week()
    season = a.season or season
    wk = a.week or wk
    sch = data.schedule()
    games = sch[(sch.season == season) & (sch.week == wk)]
    if not a.include_started:
        games = games[games.home_score.isna()]
    if a.teams:
        t = set(a.teams.split(","))
        games = games[games.home_team.isin(t) | games.away_team.isin(t)]
    if games.empty:
        sys.exit("no unplayed games for that week")
    print(f"{season} week {wk}: {len(games)} games")
    manual = pd.read_csv(data.DATA / "adjustments.csv") if (data.DATA / "adjustments.csv").exists() else None
    sims, meta = projection.project_slate(season, wk, games, manual=manual,
                                          use_forecast=not a.no_forecast, n=a.sims)
    print(f"projected {meta.player_id.nunique()} players")
    synthetic = False
    if a.odds == "api":
        teams = set(games.home_team) | set(games.away_team)
        offers = odds.fetch_api(bookmakers=a.books, event_filter=lambda h, aw, ko: h in teams)
        src = "The Odds API"
    elif a.odds == "demo":
        st = data.stats(season)
        prior = st[st.gidx < season * 100 + wk].sort_values("gidx").groupby("player_id").tail(6)
        med = {}
        for stat, col in pricing.HIST_COL.items():
            for pid, v in prior.groupby("player_id")[col].median().items():
                med[(pid, stat)] = v
        offers = odds.demo_odds(meta, sims, med)
        src, synthetic = "SYNTHETIC demo", True
    else:
        offers = odds.load_csv(a.odds)
        src = a.odds
    print(f"{len(offers)} odds rows")
    priced = pricing.price(offers, sims, meta, model_weight=a.model_weight if fixed else None,
                           history=data.stats(season)[lambda d: d.gidx < season * 100 + wk])
    ranked = pricing.rank(priced, min_ev=a.min_ev, top=a.top, include_low_skill=a.include_low_skill,
                          max_favorite=a.max_favorite)
    OUT.mkdir(exist_ok=True)
    tag = f"{season}_wk{wk}" + ("_DEMO" if synthetic else "")
    ranked["all"].sort_values("ev", ascending=False).to_csv(OUT / f"props_{tag}.csv", index=False)
    meta.to_csv(OUT / f"projections_{tag}.csv", index=False)
    cal_txt = (OUT / "backtest.txt").read_text() if (OUT / "backtest.txt").exists() else "run `python run.py backtest`"
    inj = data.injuries(season)
    inj = inj[(inj.season == season) & (inj.week == wk)]
    page = report.build(ranked, meta, inj, wk, season, src, a.model_weight, synthetic, cal_txt)
    (OUT / f"props_{tag}.html").write_text(page)
    cols = ["player", "team", "stat", "side", "line", "price", "book", "p", "p_model", "p_market", "ev"]
    for name in ("best_bets", "best_alts", "likeliest", "best_value"):
        print(f"\n=== {name} ===")
        print(ranked[name][cols].head(12).round(3).to_string(index=False))
    print(f"\nreport -> {OUT / f'props_{tag}.html'}")


def current_slate(now=None):
    """(season, week, all games that week) for the week of the next unfinished game.
    Works through the playoffs (weeks 19-22).  None in the off-season."""
    now = now or pd.Timestamp.now(tz="UTC")
    s = data.schedule().copy()
    s["kickoff"] = data.kickoffs(s)
    open_ = s[s.home_score.isna() & (s.kickoff >= now - pd.Timedelta(hours=6))].sort_values("kickoff")
    if open_.empty or open_.kickoff.iloc[0] > now + pd.Timedelta(days=10):
        return None
    season, week = int(open_.season.iloc[0]), int(open_.week.iloc[0])
    return season, week, s[(s.season == season) & (s.week == week)]


def cmd_update(a):
    """Scheduled job: refresh data, project upcoming games, price odds, rebuild the site."""
    from props import site
    now = pd.Timestamp(a.as_of, tz="UTC") if a.as_of else pd.Timestamp.now(tz="UTC")
    if not a.no_refresh:
        sl = current_slate(now)
        data.refresh_all(sl[0] if sl else int(data.schedule().season.max()))
        data.schedule.cache_clear()
    sl = current_slate(now)
    if sl is None:
        print("off-season: no games in the next 10 days; regrading only")
        for f in site.WEEKS.glob("index.json"):
            import json as _j
            cur = _j.loads(f.read_text()).get("current")
            if cur:
                site.regrade(cur["season"])
        return
    season, week, games = sl
    print(f"{season} {data.ROUND_NAME.get(week, f'week {week}')}: {len(games)} games")
    if not a.no_refresh and not a.as_of:
        print(f"live injury feed: {data.fetch_live_injuries(season, week, games)} players listed")
    inj = data.injuries(season)
    inj = inj[(inj.season == season) & (inj.week == week)]
    out_now = inj[inj.report_status.isin(["Out", "Doubtful"]) & inj.position.isin(["QB", "RB", "WR", "TE"])]
    out_now = {t: set(g.full_name) for t, g in out_now.groupby("team")}
    # only players with a real role move the numbers (not the third tight end)
    prof = players.profiles(season, season * 100 + week)
    key = prof[(prof.tgt_share >= 0.08) | (prof.car_share >= 0.10) | (prof.att_share >= 0.5)]
    key = {data.norm_name(n) for n in key.name}
    news = {}  # game_id -> {team: [players whose Out/Doubtful status changed since the odds pull]}
    pending = games[games.kickoff > now]
    manual = pd.read_csv(data.DATA / "adjustments.csv") if (data.DATA / "adjustments.csv").exists() else None
    envs = {}
    if len(pending):
        sims, meta = projection.project_slate(season, week, pending, manual=manual, n=a.sims, envs=envs)
    else:
        sims, meta = {}, pd.DataFrame(columns=["player_id", "game_id"])
    print(f"projected {meta.player_id.nunique()} players in {len(pending)} upcoming games")
    mw = a.model_weight if a.model_weight is not None else learn.load()["model_weight"]
    ranked_week, ranked_games, src, synthetic = None, {}, "none (model fair lines only)", False
    offers, odds_times = None, {}
    if a.odds == "demo":
        st = data.stats(season)
        prior = st[st.gidx < season * 100 + week].sort_values("gidx").groupby("player_id").tail(6)
        med = {(pid, stat): v for stat, col in pricing.HIST_COL.items()
               for pid, v in prior.groupby("player_id")[col].median().items()}
        offers, src, synthetic = odds.demo_odds(meta, sims, med), "SYNTHETIC demo", True
    elif a.odds not in ("api", "none"):
        offers, src = odds.load_csv(a.odds), a.odds
    elif a.odds == "api" and len(pending):
        # Odds are cached per game in data/odds_cache.  Only games kicking off within
        # --odds-days are pulled fresh (API credits); the rest reuse their last pull.
        cache = data.DATA / "odds_cache"
        cache.mkdir(exist_ok=True)
        gid = {(r.home_team, r.away_team): r.game_id for r in pending.itertuples()}
        if os.environ.get("ODDS_API_KEY"):
            # Credits: pull each game ONCE (first run within ODDS_DAYS of kickoff).  With
            # ODDS_PULLS=2, pull again within ODDS_CLOSE_HOURS of kickoff to measure CLV.
            horizon = now + pd.Timedelta(days=a.odds_days)
            pulls = int((os.environ.get("ODDS_PULLS") or "1").strip() or 1)
            close_h = float((os.environ.get("ODDS_CLOSE_HOURS") or "6").strip() or 6)
            want, early, early_alts = set(), set(), set()
            preview = (os.environ.get("ODDS_PREVIEW") or "").strip().lower() == "true"
            for r in pending.itertuples():
                f = cache / f"{r.game_id}.csv"
                if not (now < r.kickoff <= horizon):
                    if preview and not f.exists():
                        early.add((r.home_team, r.away_team))
                    elif preview and not pd.read_csv(f, usecols=["alt"]).alt.any():
                        early_alts.add((r.home_team, r.away_team))
                    continue
                # an early (preview) pull never replaces the full pull near kickoff
                if not f.exists() or "preview" in pd.read_csv(f, nrows=0).columns:
                    want.add((r.home_team, r.away_team))
                elif pulls >= 2 and r.kickoff - now <= pd.Timedelta(hours=close_h):
                    last = pd.Timestamp(pd.read_csv(f, usecols=["fetched_at"]).fetched_at.iloc[0])
                    if last < r.kickoff - pd.Timedelta(hours=close_h):
                        want.add((r.home_team, r.away_team))
            fresh = odds.fetch_api(bookmakers=a.books, event_filter=lambda h, aw, ko: (h, aw) in want) if want else pd.DataFrame()
            looks = odds.fetch_api(bookmakers=a.books, markets=odds.PREVIEW_MARKETS + odds.PREVIEW_ALTS,
                                   event_filter=lambda h, aw, ko: (h, aw) in early) if early else pd.DataFrame()
            if len(looks):
                looks["preview"] = True
            if early_alts:  # early main lines are already here: add only the alternates
                more = odds.fetch_api(bookmakers=a.books, markets=odds.PREVIEW_ALTS,
                                      event_filter=lambda h, aw, ko: (h, aw) in early_alts)
                for (h, aw), grp in (more.groupby(["home_team", "away_team"]) if len(more) else ()):
                    f = cache / f"{gid[(h, aw)]}.csv"
                    old = pd.read_csv(f)
                    keep = {k: old[k].iloc[0] for k in ("fetched_at", "outs", "preview") if k in old}
                    pd.concat([old, grp.assign(**keep)], ignore_index=True).to_csv(f, index=False)
                print(f"added early alternate lines: {len(more)} prices for {len(early_alts)} games")
            for pull in (fresh, looks):
                if pull.empty:
                    continue
                for (h, aw), grp in pull.groupby(["home_team", "away_team"]):
                    if (h, aw) in gid:
                        outs = "|".join(f"{t}:{n}" for t in (h, aw) for n in sorted(out_now.get(t, ())))
                        grp.assign(fetched_at=now.isoformat(), outs=outs or "none").to_csv(cache / f"{gid[(h, aw)]}.csv", index=False)
            print(f"pulled odds for {len(want)} games (pulls per game: {pulls}); "
                  f"early lines: {looks.groupby(['home_team', 'away_team']).ngroups if len(looks) else 0} of {len(early)} games")
        else:
            print("ODDS_API_KEY not set: using cached odds only (if any)")
        parts = []
        for g in pending.game_id:
            f = cache / f"{g}.csv"
            if f.exists():
                c = pd.read_csv(f)
                odds_times[g] = c.fetched_at.iloc[0]
                if "outs" in c:
                    then = {tuple(x.split(":", 1)) for x in str(c.outs.iloc[0]).split("|") if ":" in x}
                    gm = pending[pending.game_id == g].iloc[0]
                    cur = {(t, n) for t in (gm.home_team, gm.away_team) for n in out_now.get(t, ())}
                    for t, n in sorted(x for x in then ^ cur if data.norm_name(x[1]) in key):
                        news.setdefault(g, {}).setdefault(t, []).append(n)
                parts.append(c)
        if parts:
            offers, src = pd.concat(parts, ignore_index=True), "The Odds API"
    if offers is not None and len(offers) and len(meta):
        hist = data.stats(season)[lambda d: d.gidx < season * 100 + week]
        priced = pricing.price(offers, sims, meta, model_weight=a.model_weight, history=hist)
        if len(priced):
            kw = dict(min_ev=a.min_ev, include_low_skill=False, max_favorite=a.max_favorite)
            # A player ruled out (or back in) after the odds pull makes that team's cached
            # prices stale: the "edge" is just old odds, so keep them out of the picks.
            stale = {(g, t) for g, ts in news.items() for t in ts}
            ok = pd.Series([k not in stale for k in zip(priced.game_id, priced.team)], index=priced.index)
            ranked_week = pricing.rank(priced[ok], top=25, **kw)
            ranked_week["all"] = pricing.rank(priced, top=25, **kw)["all"]
            for gid, sub in priced[ok].groupby("game_id"):
                ranked_games[gid] = pricing.rank(sub, top=8, **kw)
    path = site.write_week(season, week, games, envs, inj, meta, sims, ranked_week, ranked_games,
                           src, mw, synthetic, odds_times, news)
    site.regrade(season)
    print(f"site updated -> {path}")


def cmd_learn(a):
    """Re-grade stored weeks, then tune calibration + model weight on graded real lines."""
    from props import site
    s = data.schedule()
    for season in sorted({int(f.stem.split("_")[0]) for f in site.WEEKS.glob("*_*.json")}):
        site.regrade(season)
    out = learn.update(site.WEEKS)
    for n in out["notes"]:
        print(" ", n)
    m = out.get("metrics")
    if m:
        print(f"  log loss  model {m['logloss_model']:.4f}  market {m['logloss_market']:.4f}  blend {m['logloss_blend']:.4f}  (n={out['n']})")
    c = out["clv"]
    print(f"  CLV: {c['n']} picks" + (f", avg {c['avg']:+.2%}, beat close {c['beat_close']:.0%}" if c["n"] else " (needs ODDS_PULLS=2)"))
    for season in sorted({int(f.stem.split("_")[0]) for f in site.WEEKS.glob("*_*.json")}):
        site.regrade(season)  # refresh index learning summary


def cmd_serve(a):
    import functools, http.server
    from props import site
    h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site.SITE))
    print(f"open http://localhost:{a.port}")
    http.server.ThreadingHTTPServer(("", a.port), h).serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refresh"); r.add_argument("--season", type=int)
    b = sub.add_parser("backtest"); b.add_argument("--season", type=int); b.add_argument("--weeks", default="5-15")
    b.add_argument("--sims", type=int, default=3000)
    s = sub.add_parser("slate")
    s.add_argument("--season", type=int); s.add_argument("--week", type=int)
    s.add_argument("--odds", default="api", help="api | demo | path/to/odds.csv")
    s.add_argument("--books", help="comma list of odds-api bookmaker keys (default: all US)")
    s.add_argument("--teams", help="comma list of team abbrs to restrict games")
    s.add_argument("--model-weight", type=float, default=None)
    s.add_argument("--min-ev", type=float, default=0.0)
    s.add_argument("--top", type=int, default=25)
    s.add_argument("--max-favorite", type=int, default=-400, help="ignore prices shorter than this (e.g. -400)")
    s.add_argument("--sims", type=int, default=projection.N_SIMS)
    s.add_argument("--no-forecast", action="store_true")
    s.add_argument("--include-started", action="store_true")
    s.add_argument("--include-low-skill", action="store_true")
    u = sub.add_parser("update", help="scheduled job: refresh + project + odds + rebuild site")
    u.add_argument("--odds", default="api", help="api | none | demo | path/to/odds.csv")
    u.add_argument("--books"); u.add_argument("--odds-days", type=float, default=float((os.environ.get("ODDS_DAYS") or "").strip() or 1),
                                                help="only pull fresh odds for games kicking off within N days")
    u.add_argument("--model-weight", type=float, default=None, help="default: learned (data/learning.json)")
    u.add_argument("--min-ev", type=float, default=0.0)
    u.add_argument("--max-favorite", type=int, default=-400)
    u.add_argument("--sims", type=int, default=projection.N_SIMS)
    u.add_argument("--no-refresh", action="store_true")
    u.add_argument("--as-of", help="pretend it is this UTC time (testing)")
    sub.add_parser("learn", help="weekly learning loop on graded real lines")
    v = sub.add_parser("serve", help="view the site locally"); v.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    if a.cmd == "refresh":
        data.refresh_all(a.season or current_season_week()[0])
        print("refreshed")
    elif a.cmd == "backtest":
        cmd_backtest(a)
    elif a.cmd == "update":
        cmd_update(a)
    elif a.cmd == "serve":
        cmd_serve(a)
    elif a.cmd == "learn":
        cmd_learn(a)
    else:
        cmd_slate(a)


if __name__ == "__main__":
    main()
