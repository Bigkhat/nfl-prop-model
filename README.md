# NFL player prop model

Prices every main and alternate player-prop line across sportsbooks, then ranks them by
**hit probability** and by **value (EV)**.

## Run it
```bash
pip install pandas numpy scipy pyarrow
python run.py refresh                     # latest nflverse stats, pbp, injuries, snaps, schedule
python run.py backtest --weeks 5-15       # walk-forward test; writes data/calibration.json
export ODDS_API_KEY=...                   # the-odds-api.com (free tier works; alt markets cost credits)
python run.py slate                       # next unplayed week, all US books
python run.py slate --odds my_lines.csv   # or any CSV: book,player,stat,side,line,price
python run.py slate --odds demo           # SYNTHETIC prices, pipeline test only
python run.py update                      # what the scheduler runs: builds site/weeks/*.json
python run.py serve                       # view the interface at http://localhost:8000
```
Outputs: `output/props_<season>_wk<N>.html` (ranked report) and `.csv` (every line priced).

Options: `--model-weight 0.4` (model vs market trust), `--books draftkings,fanduel`,
`--teams KC,BUF`, `--max-favorite -400`, `--min-ev 0.02`, `--top 40`.

## Web interface
`site/index.html` reads `site/weeks/*.json`. Pick a week (regular season, Wild Card,
Divisional, Conference Championships, Super Bowl) and a game. Each game has:
- **Header:** spread, total, implied team totals, expected pass attempts, carries and TDs, kickoff weather, injury report, and when the odds were pulled.
- **Picks:** best bets, likeliest to hit, and best value for that game.
- **All lines:** every main and alt line at its best price across books, filterable by team, position, stat, side, alt/main, minimum hit % and +EV, and sortable.
- **Projections:** each player's medians. Click a stat for the model's fair odds at every line next to the best book price.

Played games keep their pre-kickoff picks and are graded (WIN/LOSS/PUSH with the actual stat).
The header shows the season record and units for each pick list.

View locally: `python run.py update` then `python run.py serve` and open http://localhost:8000.

## Automatic updates (GitHub Actions + Pages)
`.github/workflows/update.yml` runs `python run.py update` on a schedule and publishes `site/` to GitHub Pages:
- daily, five runs from late morning to evening ET: practice reports, game statuses, weather, and odds
  for games kicking off within `ODDS_DAYS`
- Sunday, hourly from morning through the night game: inactives (posted 90 minutes before kickoff)
- Tuesday: grade the finished week, recalibrate on the last 10 weeks, open the next week

GitHub usually starts scheduled runs 45-55 minutes late; the cron times allow for that.
Injury statuses come from the official report (nflverse, about once a day) plus ESPN's live feed, which
is unofficial: if it is unavailable the run carries on without it. If a player is ruled out (or back in)
after a game's odds were pulled, that team is left out of the picks because the prices are stale.

The week (including playoff rounds) is detected from the schedule. Off-season runs only re-grade.

Setup: add repository secret `ODDS_API_KEY`, then set Settings → Pages → Source to **GitHub Actions**.
Optional repository variables: `ODDS_DAYS` (default 1), `ODDS_BOOKS` (e.g. `draftkings,fanduel`),
`ODDS_MARKETS` (comma list of Odds API market keys), `ODDS_PULLS` (1 or 2), `ODDS_CLOSE_HOURS` (default 6).
Each game is pulled **once** by default: about 20 credits with all markets, about 10 with the reduced
market list. The cached lines are re-priced against fresh projections and injury news on every later run.

**Early lines:** to see the whole week before the normal pull, use Actions -> Update NFL props -> Run workflow
and tick the preview box (or push a change to `.github/refresh-now` with `[early lines]` in the commit message). It pulls six core markets plus their alternate
lines, up to 11 credits a game, once per game. The full pull, with alt lines, still happens within `ODDS_DAYS` of kickoff.

**Market centering:** the model's average lean against the books is removed per stat (`data/market_center.json`),
so picks come from differences between players, not from being under (or over) on every line at once.

**Pick record:** Past results lists every pick ever posted, at its first posted price, even if later news or a line
move took it off the page. Best bets and Best alternate lines hold one pick per player; the other lists hold two.

**Current role:** QB rushing share uses starts only, shrunk to the QB's own earlier seasons. RB carry share weights
games by how close the snap share was to the last two.

## Weekly learning loop
Every Tuesday (`python run.py learn`) the model re-grades finished games against the **real
sportsbook lines it priced**, one main line per player/stat/game, and updates `data/learning.json`:
1. **Real-line calibration:** a second-stage correction of the model's probabilities.
2. **Model vs market weight:** learned separately for receiving props and rushing/passing props, chosen by log loss on graded lines. If the model isn't beating
   the books its weight falls, so it stops recommending edges that aren't real.
3. **Closing line value (CLV):** whether picks beat the final pre-kickoff price. Needs
   `ODDS_PULLS=2` (a second odds pull within `ODDS_CLOSE_HOURS` of kickoff, about double the credits).

Guardrails: nothing changes until 150 graded lines (calibration) and 100 per group (weight); fits are shrunk
toward the defaults by sample size; the weight moves at most 0.10 a week, within 0.10–0.70;
the calibration slope stays within 0.7–1.3 and the shift within ±0.3. Progress is shown in the
site's **Model learning** panel.

## What goes into each projection
| Layer | Inputs |
|---|---|
| Game environment | Vegas spread and total → implied team total; team pace; neutral-situation pass rate over expected (PROE); opponent volume allowed. Regression fitted on 2 seasons. |
| Weather | Open-Meteo forecast at kickoff (domes and closed roofs excluded). Wind, cold and precipitation effects on YPA, completion % and pass rate, **fitted from actual games**. Override in `data/weather_overrides.csv`. |
| Injuries / news | Official injury report (Out/Doubtful/Questionable, DNP practice), IR/inactive roster status. Vacated targets, carries and red-zone work are redistributed to active teammates; backup-QB efficiency is passed through to receivers. Late news goes in `data/adjustments.csv` (`p_out`, usage `mult`). |
| Trends | Usage shares on a 4-game half-life (role changes register fast); efficiency on a 10-game half-life, shrunk to position means. Rising/falling usage is flagged. |
| Scheme / matchup | Defense vs position (yards per target, catch rate), run defense YPC, QB YPA split vs blitz × opponent blitz rate, RB YPC vs stacked boxes × opponent stacked-box rate (FTN charting). |
| Touchdowns | Expected-TD share (scoring rate by play type × yard line), team TDs from implied total. |
| Distribution | 20,000 simulated games per player: gamma-mixed Poisson volume, binomial catches, gamma yardage with dispersion measured from play-by-play. |
| Calibration | Platt scaling per stat, fitted walk-forward on completed weeks. |
| Market | De-vigged consensus across books. One-sided alt lines are priced off a market-implied distribution (the model's shape rescaled to match the main lines). Final probability = log-odds blend of model and market. |

## Backtest (2026 weeks 5–15, out-of-sample, leave-one-week-out calibration)
Predicted vs actual hit rate by bucket: 52.5→51.8, 57.5→54.7, 62.5→63.5, 67.3→67.8, 74.6→74.6, 87.3→87.4.
Brier skill vs base rate is +11.8% overall. Interceptions show no skill and are excluded from picks.
Caveat: free data has no historical prop lines, so the backtest uses a proxy line
(the player's recent median). It measures calibration, **not** profit against real closing lines.
