"""HTML + CSV output."""
from __future__ import annotations

import html
from datetime import datetime

import numpy as np
import pandas as pd

STAT_LABEL = {"pass_yds": "Pass Yds", "pass_att": "Pass Att", "pass_cmp": "Completions",
              "pass_tds": "Pass TDs", "pass_int": "INTs", "rush_yds": "Rush Yds",
              "rush_att": "Rush Att", "receptions": "Receptions", "rec_yds": "Rec Yds",
              "rush_rec_yds": "Rush+Rec Yds", "pass_rush_yds": "Pass+Rush Yds",
              "anytime_td": "Anytime TD"}


def _bet(r):
    if r.stat == "anytime_td":
        return f"{'Yes' if r.side == 'over' else 'No'} Anytime TD"
    return f"{r.side.title()} {r.line:g} {STAT_LABEL.get(r.stat, r.stat)}"


def _price(p):
    return f"+{p}" if p > 0 else str(p)


def _context(r):
    bits = []
    if isinstance(r.trend, str) and r.trend:
        bits.append(f"usage {r.trend}")
    if isinstance(r.matchup, str):
        bits.append(f"matchup {r.matchup}")
    if r.position == "QB" and abs(r.blitz_adj - 1) > 0.02:
        bits.append(f"blitz adj {r.blitz_adj:.2f}")
    if r.position == "RB" and abs(r.box_adj - 1) > 0.02:
        bits.append(f"box adj {r.box_adj:.2f}")
    if isinstance(r.inj_status, str):
        bits.append(f"<b>{r.inj_status}</b> ({r.inj_detail})")
    if not r.indoor and pd.notna(r.wind) and (r.wind >= 12 or r.temp < 32 or r.precip):
        bits.append(f"wx {r.temp:.0f}F/{r.wind:.0f}mph" + (" precip" if r.precip else ""))
    if isinstance(r.notes, str) and r.notes:
        bits.append(html.escape(r.notes.rstrip("; ")))
    return " · ".join(bits)


def table(df: pd.DataFrame, title: str, blurb: str) -> str:
    if df.empty:
        return f"<h2>{title}</h2><p class=muted>No qualifying lines.</p>"
    rows = []
    for r in df.itertuples(index=False):
        hist = "" if pd.isna(r.hit_l10) else f"{r.hit_l5:.0%} / {r.hit_l10:.0%}"
        rows.append(
            f"<tr><td><b>{html.escape(r.player)}</b><br><span class=muted>{r.team} vs {r.opp} · {r.position}</span></td>"
            f"<td>{_bet(r)}{' <span class=tag>ALT</span>' if r.alt else ''}</td>"
            f"<td class=num>{_price(r.price)}<br><span class=muted>{r.book}</span></td>"
            f"<td class=num><b>{r.p:.1%}</b></td><td class=num>{r.p_model:.1%}</td>"
            f"<td class=num>{r.p_market:.1%}<br><span class=muted>{r.market_src}</span></td>"
            f"<td class=num {'pos' if r.ev > 0 else 'neg'}>{r.ev:+.1%}</td>"
            f"<td class=num>{r.kelly_q:.1%}</td><td class=num>{hist}</td>"
            f"<td class=ctx>{_context(r)}</td></tr>")
    return (f"<h2>{title}</h2><p class=muted>{blurb}</p><div class=wrap><table><thead><tr>"
            "<th>Player</th><th>Bet</th><th>Best price</th><th>Hit prob</th><th>Model</th>"
            "<th>Market (no-vig)</th><th>EV</th><th>¼ Kelly</th><th>L5 / L10 hit</th><th>Why</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")


def games_panel(meta: pd.DataFrame, injuries: pd.DataFrame) -> str:
    g = meta.drop_duplicates("game_id")
    items = []
    for r in g.itertuples(index=False):
        wx = "Indoor" if r.indoor else (
            f"{r.temp:.0f}°F, wind {r.wind:.0f} mph{', precip' if r.precip else ''} ({r.wx_source})"
            if pd.notna(r.wind) else "Weather unknown")
        teams = r.game_id.split("_")[2:]
        inj = injuries[injuries.team.isin(teams) & injuries.report_status.isin(["Out", "Doubtful"])
                       & injuries.position.isin(["QB", "RB", "WR", "TE"])]
        inj_s = ", ".join(f"{x.full_name} ({x.team} {x.position}, {x.report_status})" for x in inj.itertuples())
        items.append(f"<li><b>{' @ '.join(teams)}</b> — {wx}<br><span class=muted>Key skill-position "
                     f"absences: {html.escape(inj_s) or 'none listed'}</span></li>")
    return "<h2>Games, weather & injuries</h2><ul class=games>" + "".join(items) + "</ul>"


CSS = """
body{font:14px/1.45 -apple-system,Segoe UI,Roboto,sans-serif;margin:24px auto;max-width:1400px;padding:0 16px;color:#1d1d1f;background:#fafafa}
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:28px 0 4px}
.muted{color:#6e6e73;font-size:12px}.wrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;background:#fff;border:1px solid #e5e5ea}
th,td{padding:7px 9px;border-bottom:1px solid #eee;vertical-align:top;text-align:left}
th{background:#f2f2f7;font-weight:600;font-size:12px;position:sticky;top:0}
td.num{text-align:right;white-space:nowrap}.pos{color:#1a7f37;font-weight:600}.neg{color:#b42318}
td.ctx{font-size:12px;color:#3a3a3c;max-width:380px}
.tag{font-size:10px;background:#eef;border-radius:3px;padding:1px 4px;color:#335}
.warn{background:#fff4e5;border:1px solid #f5c27a;padding:10px 14px;border-radius:6px;margin:12px 0}
ul.games li{margin-bottom:6px}
@media (prefers-color-scheme:dark){body{background:#1c1c1e;color:#f2f2f7}table{background:#2c2c2e;border-color:#3a3a3c}
th{background:#3a3a3c}td{border-color:#3a3a3c}td.ctx{color:#d1d1d6}.muted{color:#a1a1a6}.warn{background:#3b2f1a;border-color:#7a5a20}}
"""


def build(ranked: dict, meta, injuries, week, season, odds_source, model_weight, synthetic, cal_text) -> str:
    warn = ("<div class=warn><b>SYNTHETIC ODDS.</b> These prices were generated for a pipeline "
            "test and are not real sportsbook lines. Do not bet from this report. Run with real "
            "odds (ODDS_API_KEY or --odds file.csv).</div>") if synthetic else ""
    n_all = len(ranked["all"])
    head = (f"<h1>NFL player props — {season} Week {week}</h1><p class=muted>Generated "
            f"{datetime.now():%Y-%m-%d %H:%M} · odds: {html.escape(odds_source)} · {n_all} unique "
            f"lines priced · model weight {model_weight:.0%} vs market {1 - model_weight:.0%}</p>{warn}")
    body = [
        table(ranked["best_bets"], "Best bets",
              "Likely to hit (≥58%) <i>and</i> +EV (≥3%) with the model on the same side as the "
              "market's lean. Sorted by EV × hit probability."),
        table(ranked["likeliest"], "Likeliest to hit (still +EV)",
              "Highest blended hit probability among lines with non-negative EV, usually alt lines. "
              "One line per player/stat/side."),
        table(ranked["best_value"], "Best value",
              "Highest EV where the hit probability is ≥40% and the model beats the market."),
        games_panel(meta, injuries),
        "<h2>How it works</h2><p class=muted>Team volume comes from the Vegas spread and total, "
        "pace, neutral-situation pass rate over expected (PROE), and fitted wind, cold and "
        "precipitation effects. Player share is trend-weighted (4-game half-life) and "
        "injury-adjusted, with vacated targets and carries redistributed to teammates and "
        "backup-QB effects applied. Efficiency is shrunk to position means and adjusted for the "
        "opposing defense by position, plus scheme matchups (QB vs blitz rate, RB vs stacked "
        "boxes). Touchdowns use expected-TD share by yard line. Each player gets 20,000 simulated "
        "games, calibrated walk-forward on completed games, then blended with the no-vig market "
        "probability.</p>",
        f"<h2>Backtest calibration</h2><pre class=muted>{html.escape(cal_text)}</pre>",
    ]
    return f"<!DOCTYPE html><html><head><meta charset=utf-8><title>NFL props W{week}</title><style>{CSS}</style></head><body>{head}{''.join(body)}</body></html>"
