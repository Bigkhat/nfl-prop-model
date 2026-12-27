"""Player usage, efficiency, trends, scheme splits and injury adjustments.

All profiles are built as of game index G from games strictly before G.
  * Usage shares (target / carry / attempt share) use a fast half-life (4 games)
    so role changes show up quickly -- this is the "trend" component.
  * Efficiency (catch rate, yards/rec, YPC, completion %) uses a slow half-life
    and is shrunk to the position average, because efficiency is noisy.
  * Red-zone share drives touchdown expectation.
  * Scheme splits: QB yards/attempt vs blitz, RB yards/carry vs stacked boxes;
    combined with the opponent's blitz / stacked-box rates.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import data, context

SHARE_HL = 4
EFF_HL = 10
WINDOW = 17

# Probability a listed player actually plays.  Props on a player who doesn't
# play are void, so this matters mainly for teammates' redistribution.
STATUS_OUT_PROB = {"Out": 1.0, "Doubtful": 0.8, "Questionable": 0.2}


@lru_cache(maxsize=None)
def player_games(season: int) -> pd.DataFrame:
    s = data.stats(season)
    cols = ["player_id", "player_display_name", "position", "team", "opponent_team", "season",
            "week", "gidx", "game_id", "completions", "attempts", "passing_yards", "passing_tds",
            "passing_interceptions", "sacks_suffered", "carries", "rushing_yards", "rushing_tds",
            "receptions", "targets", "receiving_yards", "receiving_tds", "receiving_air_yards"]
    d = s[cols].copy()
    tm = d.groupby(["game_id", "team"]).agg(team_att=("attempts", "sum"), team_car=("carries", "sum"),
                                           team_tgt=("targets", "sum")).reset_index()
    d = d.merge(tm, on=["game_id", "team"])
    # offensive TDs by team-game from pbp
    off, _ = context.team_games(season)
    d = d.merge(off[["game_id", "team", "tds"]].rename(columns={"tds": "team_tds"}),
                on=["game_id", "team"], how="left")
    # expected TDs (xTD): empirical TD rate by play kind x yard-line bucket
    p = data.pbp(season)
    sc = p[p.play_type.isin(["pass", "run"]) & (p.sack != 1)].copy()
    sc["kind"] = np.where(sc.play_type == "run", "run", "tgt")
    sc["bucket"] = pd.cut(sc.yardline_100, [0, 2, 5, 10, 20, 40, 100], labels=False)
    sc["td"] = ((sc.rush_touchdown == 1) | (sc.pass_touchdown == 1)).astype(int)
    sc = sc[(sc.kind == "run") | sc.receiver_player_id.notna()]
    rate = sc.groupby(["kind", "bucket"]).td.mean()
    sc["xtd"] = rate.reindex(pd.MultiIndex.from_arrays([sc.kind, sc.bucket])).values
    sc["pid"] = np.where(sc.kind == "run", sc.rusher_player_id, sc.receiver_player_id)
    px = sc.groupby(["game_id", "pid"]).xtd.sum().rename("xtd")
    tx = sc.groupby(["game_id", "posteam"]).xtd.sum().rename("team_xtd")
    rz = sc[sc.yardline_100 <= 20]
    rzp = rz.groupby(["game_id", "pid"]).size().rename("rz_opp")
    team_rz = rz.groupby(["game_id", "posteam"]).size().rename("team_rz")
    d = d.join(px, on=["game_id", "player_id"]).join(tx, on=["game_id", "team"])
    d = d.join(rzp, on=["game_id", "player_id"]).join(team_rz, on=["game_id", "team"])
    # scheme splits: QB vs blitz, rusher vs stacked box
    pa = p[(p["pass"] == 1) & p.n_blitzers.notna()]
    pa = pa.assign(bl=(pa.n_blitzers > 0).astype(int))
    q = pa.groupby(["game_id", "passer_player_id", "bl"]).agg(
        n=("yards_gained", "size"), y=("yards_gained", "sum")).unstack("bl", fill_value=0)
    q.columns = [f"{a}_bl{b}" for a, b in q.columns]
    d = d.join(q, on=["game_id", "player_id"])
    ru = p[(p.play_type == "run") & p.n_defense_box.notna()]
    ru = ru.assign(st=(ru.n_defense_box >= 8).astype(int))
    r = ru.groupby(["game_id", "rusher_player_id", "st"]).agg(
        n=("yards_gained", "size"), y=("yards_gained", "sum")).unstack("st", fill_value=0)
    r.columns = [f"{a}_st{b}" for a, b in r.columns]
    d = d.join(r, on=["game_id", "player_id"])
    # snaps
    sn = data.snaps(season)[["gsis_id", "season", "week", "offense_pct"]].dropna(subset=["gsis_id"])
    sn = sn.drop_duplicates(["gsis_id", "season", "week"])
    d = d.merge(sn, left_on=["player_id", "season", "week"], right_on=["gsis_id", "season", "week"],
                how="left").drop(columns="gsis_id")
    return d.fillna({c: 0 for c in d.columns if c.startswith(("rz_", "n_", "y_", "team_", "xtd"))})


def _decay(d, hl):
    rank = d.groupby("player_id").gidx.rank(ascending=False) - 1
    return 0.5 ** (rank / hl)


@lru_cache(maxsize=None)
def position_means(season: int, G: int) -> pd.DataFrame:
    d = player_games(season)
    d = d[d.gidx < G]
    g = d.groupby("position")
    out = pd.DataFrame({
        "cr": g.receptions.sum() / g.targets.sum().clip(1),
        "ypr": g.receiving_yards.sum() / g.receptions.sum().clip(1),
        "ypc": g.rushing_yards.sum() / g.carries.sum().clip(1),
        "cmp": g.completions.sum() / g.attempts.sum().clip(1),
        "ypc_pass": g.passing_yards.sum() / g.completions.sum().clip(1),
        "int": g.passing_interceptions.sum() / g.attempts.sum().clip(1),
        "ptd": g.passing_tds.sum() / g.attempts.sum().clip(1),
    })
    return out


@lru_cache(maxsize=None)
def profiles(season: int, G: int) -> pd.DataFrame:
    d = player_games(season)
    d = d[d.gidx < G].sort_values("gidx")
    d = d.groupby("player_id").tail(WINDOW).copy()
    d["ws"] = _decay(d, SHARE_HL)
    d["we"] = _decay(d, EFF_HL)
    pm = position_means(season, G)
    g = d.groupby("player_id")

    def wsum(col, w):
        return g.apply(lambda x: float(np.sum(x[col] * x[w])))

    P = pd.DataFrame(index=g.size().index)
    last = g.tail(1).set_index("player_id")
    P["name"] = last.player_display_name
    P["position"] = last.position
    P["last_team"] = last.team
    P["last_gidx"] = last.gidx
    P["games"] = g.size()
    # usage (fast)
    # targets per team pass attempt (targets ~95% of attempts: throwaways/spikes)
    P["tgt_share"] = wsum("targets", "ws") / wsum("team_att", "ws").clip(1e-9)
    P["car_share"] = wsum("carries", "ws") / wsum("team_car", "ws").clip(1e-9)
    P["att_share"] = wsum("attempts", "ws") / wsum("team_att", "ws").clip(1e-9)
    P["rz_share"] = wsum("rz_opp", "ws") / wsum("team_rz", "ws").clip(1e-9)
    P["xtd_share"] = wsum("xtd", "ws") / wsum("team_xtd", "ws").clip(1e-9)
    _role_shares(P, d, season, G)
    tds = wsum("rushing_tds", "we") + wsum("receiving_tds", "we")
    P["td_share_raw"] = tds / wsum("team_tds", "we").clip(1e-9)
    team_tds_w = wsum("team_tds", "we")
    P["team_tds_w"] = team_tds_w
    P["snap"] = g.apply(lambda x: np.average(x.offense_pct.fillna(x.offense_pct.mean() if x.offense_pct.notna().any() else 0.5), weights=x.ws))
    # trend: last 3 games vs weighted share
    l3 = g.tail(3).groupby("player_id")
    P["tgt_share_l3"] = l3.targets.sum() / l3.team_att.sum().clip(1)
    P["car_share_l3"] = l3.carries.sum() / l3.team_car.sum().clip(1)
    P["snap_l3"] = l3.offense_pct.mean()
    # efficiency (slow, shrunk)
    pos = P.position

    def shrink(num, den, prior, k):
        return (num + prior * k) / (den + k)

    tg, rec = wsum("targets", "we"), wsum("receptions", "we")
    P["cr"] = shrink(rec, tg, pos.map(pm.cr).fillna(0.65), 25)
    P["ypr"] = shrink(wsum("receiving_yards", "we"), rec, pos.map(pm.ypr).fillna(10), 20)
    car = wsum("carries", "we")
    ypc0 = pos.map(pm.ypc).fillna(4.3)
    c = data.qb_career(season).reindex(P.index)
    ypc0 = ((c.rushing_yards + ypc0 * 50) / (c.carries + 50)).fillna(ypc0)  # QBs: career rate
    P["ypc"] = shrink(wsum("rushing_yards", "we"), car, ypc0, 50)
    att, cmp = wsum("attempts", "we"), wsum("completions", "we")
    qb = pm.loc["QB"] if "QB" in pm.index else pm.mean()
    P["cmp"] = shrink(cmp, att, qb.cmp, 80)
    P["ypcmp"] = shrink(wsum("passing_yards", "we"), cmp, qb.ypc_pass, 60)
    P["int_rate"] = shrink(wsum("passing_interceptions", "we"), att, qb["int"], 200)
    P["ptd_rate"] = shrink(wsum("passing_tds", "we"), att, qb.ptd, 150)
    P["qb_att_raw"] = att
    # scheme splits (ratios shrunk to 1)
    n0, y0 = wsum("n_bl0", "we"), wsum("y_bl0", "we")
    n1, y1 = wsum("n_bl1", "we"), wsum("y_bl1", "we")
    base = (y0 + y1) / (n0 + n1).clip(1)
    P["ypa_blitz_ratio"] = ((y1 / n1.clip(1)) / base.clip(0.1) * n1 + 60) / (n1 + 60)
    P["ypa_noblitz_ratio"] = ((y0 / n0.clip(1)) / base.clip(0.1) * n0 + 60) / (n0 + 60)
    P["blitz_faced"] = n1 / (n0 + n1).clip(1)
    s0, ys0 = wsum("n_st0", "we"), wsum("y_st0", "we")
    s1, ys1 = wsum("n_st1", "we"), wsum("y_st1", "we")
    rbase = (ys0 + ys1) / (s0 + s1).clip(1)
    P["ypc_stack_ratio"] = ((ys1 / s1.clip(1)) / rbase.clip(0.5) * s1 + 25) / (s1 + 25)
    P["ypc_open_ratio"] = ((ys0 / s0.clip(1)) / rbase.clip(0.5) * s0 + 25) / (s0 + 25)
    P["stack_faced"] = s1 / (s0 + s1).clip(1)
    # season-to-date per game for display / L5 hit rates computed elsewhere
    return P


QB_START_K = 2      # starts' worth of the league-average starter's rushing share
ROLE_SNAP = 0.20    # how fast a game stops counting as its snap share differs from now


def _role_shares(P: pd.DataFrame, d: pd.DataFrame, season: int, G: int) -> None:
    """Usage from games where the player had the role he has now.

    QB: only starts count, shrunk to his rate in earlier seasons (average starter if none).  Relief appearances of two
    snaps say nothing about how much he runs when he plays the whole game.
    RB carries: games are weighted by how close the snap share was to the last two.
    Both cut the error on this season's games; the same idea did not help targets."""
    start = (d.position == "QB") & (d.attempts >= 0.5 * d.team_att)
    pool = player_games(season)
    pool = pool[(pool.gidx < G) & (pool.position == "QB") & (pool.attempts >= 0.5 * pool.team_att)]
    s = d[start].copy()
    if len(s) and len(pool):
        s["w"] = _decay(s, SHARE_HL)
        for col, num, den in (("car_share", "carries", "team_car"), ("rz_share", "rz_opp", "team_rz"),
                              ("xtd_share", "xtd", "team_xtd")):
            lg = pool[num].sum() / max(pool[den].sum(), 1e-9)
            g = s.assign(n=s[num] * s.w, t=s[den] * s.w).groupby("player_id")[["n", "t", "w"]].sum()
            prior = pd.Series(lg, index=g.index)
            if col == "car_share":  # his own earlier seasons, not the average QB
                c = data.qb_career(season).reindex(g.index)
                own = (c.carries + lg * c.team_carries / c.starts * 4) / (c.team_carries * (1 + 4 / c.starts))
                prior = own.fillna(lg)
            v = (g.n / g.t.clip(1e-9) * g.w + prior * QB_START_K) / (g.w + QB_START_K)
            P.loc[v.index, col] = v
    r = d[d.position == "RB"].sort_values("gidx").copy()
    if len(r):
        sn = r.offense_pct.fillna(0.0)
        now = sn.groupby(r.player_id).transform(lambda x: x.iloc[-2:].mean())
        w = r.ws * np.exp(-(sn - now).abs() / ROLE_SNAP)
        g = pd.DataFrame(dict(pid=r.player_id, n=r.carries * w, t=r.team_car * w)).groupby("pid").sum()
        v = g.n / g.t.clip(1e-9)
        P.loc[v.index, "car_share"] = v


def current_team(season: int, week: int) -> pd.Series:
    r = data.roster(season)
    r = r[r.week <= week].sort_values("week")
    last = r.groupby("gsis_id").tail(1).set_index("gsis_id")
    return last


def injury_report(season: int, week: int) -> pd.DataFrame:
    inj = data.injuries(season)
    inj = inj[(inj.season == season) & (inj.week == week)].copy()
    inj["p_out"] = inj.report_status.map(STATUS_OUT_PROB).fillna(0.0)
    # Did-not-practice all week on a Questionable tag => bump risk
    dnp = inj.practice_status.fillna("").str.contains("Did Not Participate")
    inj.loc[dnp & inj.report_status.eq("Questionable"), "p_out"] = 0.45
    return inj.set_index("gsis_id")


def team_usage(season: int, week: int, teams, manual: pd.DataFrame | None = None) -> pd.DataFrame:
    """Active players for `teams` with injury-adjusted shares and notes."""
    G = season * 100 + week
    P = profiles(season, G).copy()
    ros = current_team(season, week)
    P["team"] = ros.team.reindex(P.index).fillna(P.last_team)
    P["roster_status"] = ros.status.reindex(P.index)
    P = P[P.team.isin(teams)]
    # recent enough to matter: played in one of team's last ~5 weeks (or 2025 starter)
    inj_now = injury_report(season, week)
    returning = P.index.isin(inj_now.index[inj_now.report_status.isin(["Questionable", "Doubtful"])])
    P = P[(P.last_gidx >= G - 6) | ((P.last_gidx // 100) == season - 1) & (P.games >= 8) | returning]
    P = P[P.position.isin(["QB", "RB", "WR", "TE", "FB"])]
    inj = injury_report(season, week)
    P["inj_status"] = inj.report_status.reindex(P.index)
    P["inj_detail"] = inj.report_primary_injury.reindex(P.index)
    P["p_out"] = inj.p_out.reindex(P.index).fillna(0.0)
    # Roster feed lags activations off IR: a Questionable/Doubtful tag on this week's
    # injury report is newer information, so it overrides a stale reserve status.
    listed_active = P.inj_status.isin(["Questionable", "Doubtful"])
    P.loc[P.roster_status.isin(["RES", "INA", "CUT", "RET", "EXE"]) & ~listed_active, "p_out"] = 1.0
    # long absence with no report = not with team (e.g., released / IR not yet in feed)
    on_report = P.inj_status.notna()
    P.loc[(P.last_gidx < G - 6) & (P.last_gidx // 100 == season) & ~on_report, "p_out"] = 1.0
    # returning from a multi-week absence on a Questionable tag: extra risk + rust
    ret = (P.last_gidx < G - 2) & P.inj_status.eq("Questionable")
    P.loc[ret, "p_out"] = P.loc[ret, "p_out"].clip(lower=0.35)
    if manual is not None and len(manual):
        for _, m in manual.iterrows():
            key = data.norm_name(m.player)
            hit = P.name.map(data.norm_name) == key
            if "p_out" in m and pd.notna(m.p_out):
                P.loc[hit, "p_out"] = m.p_out
    P["notes"] = ""
    # --- redistribution of vacated volume ---
    for team in teams:
        t = P.team == team
        out_w = P.loc[t, "p_out"]
        act_w = 1 - out_w
        # targets -> all pass catchers proportionally
        vac = (P.loc[t, "tgt_share"] * out_w).sum()
        pool = (P.loc[t, "tgt_share"] * act_w).sum()
        if vac > 0.01 and pool > 0:
            P.loc[t, "tgt_share"] *= 1 + 0.85 * vac / pool
            if vac >= 0.05:
                P.loc[t & (P.p_out < 0.5) & (P.tgt_share > 0.08), "notes"] += \
                    f"+targets: {vac:.0%} of team targets vacated by injuries; "
        # carries -> RBs first
        for pos_pool in (["RB", "FB"],):
            vac = (P.loc[t, "car_share"] * out_w * P.loc[t, "position"].isin(pos_pool)).sum()
            m = t & P.position.isin(pos_pool)
            pool = (P.loc[m, "car_share"] * (1 - P.loc[m, "p_out"])).sum()
            if vac > 0.02 and pool > 0:
                P.loc[m, "car_share"] *= 1 + 0.9 * vac / pool
                if vac >= 0.08:
                    P.loc[m & (P.p_out < 0.5) & (P.car_share > 0.1), "notes"] += \
                        f"+carries: {vac:.0%} of team carries vacated by RB injury; "
        # rz share similarly
        for col in ("rz_share", "xtd_share"):
            vac = (P.loc[t, col] * out_w).sum()
            pool = (P.loc[t, col] * act_w).sum()
            if vac > 0.01 and pool > 0:
                P.loc[t, col] *= 1 + 0.85 * vac / pool
        # QB: starter is active QB with highest attempt share
        qbs = P[t & (P.position == "QB")].sort_values("att_share", ascending=False)
        if len(qbs):
            starter_hist = qbs.index[0]
            active = qbs[qbs.p_out < 0.5]
            if len(active):
                st = active.index[0]
                P.loc[qbs.index, "is_starter"] = False
                P.loc[st, "is_starter"] = True
                P.loc[st, "att_share"] = max(P.loc[st, "att_share"], 0.95)
                if st != starter_hist:
                    # backup: shrink efficiency hard toward replacement level, pass factor to WRs
                    P.loc[st, "notes"] += "starting in place of injured QB; "
                    old_ypa = P.loc[starter_hist, "cmp"] * P.loc[starter_hist, "ypcmp"]
                    new_ypa = P.loc[st, "cmp"] * P.loc[st, "ypcmp"] * 0.95
                    P.loc[t & P.position.isin(["WR", "TE", "RB"]), "qb_factor"] = new_ypa / old_ypa
                    P.loc[t & P.position.isin(["WR", "TE", "RB"]), "notes"] += "backup QB starting; "
    P["qb_factor"] = P.get("qb_factor", pd.Series(1.0, index=P.index)).fillna(1.0)
    P["is_starter"] = P.get("is_starter", pd.Series(False, index=P.index)).fillna(False)
    # TD share: blend red-zone opportunity share with realised TD share (shrunk)
    # TD share: expected-TD share (opportunity quality) blended with realised TD
    # share, the latter shrunk heavily toward xTD because TDs are noisy
    td_real = (P.td_share_raw * P.team_tds_w + P.xtd_share * 10) / (P.team_tds_w + 10)
    P["td_share"] = 0.75 * P.xtd_share + 0.25 * td_real
    # manual multipliers (news: role change, etc.)
    P["manual_mult"] = 1.0
    if manual is not None and len(manual) and "mult" in manual:
        for _, m in manual.iterrows():
            if pd.notna(m.get("mult")):
                hit = P.name.map(data.norm_name) == data.norm_name(m.player)
                P.loc[hit, "manual_mult"] = m.mult
                P.loc[hit, "notes"] += f"manual adj x{m.mult}: {m.get('note', '')}; "
    # trend flags
    P["trend"] = np.select(
        [(P.tgt_share_l3 - P.tgt_share > 0.05) | (P.car_share_l3 - P.car_share > 0.10),
         (P.tgt_share - P.tgt_share_l3 > 0.05) | (P.car_share - P.car_share_l3 > 0.10)],
        ["rising", "falling"], "")
    return P
