# Undervisited Radar — Rank the Next Breakout

[![challenge](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/stevencau55552-svg/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-anspeldam-rebuild4/rank.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/stevencau55552-svg/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-anspeldam-rebuild4/reward.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

## Model

A logistic-regression ranker over 15 engineered features of each game's
14-day daily-visits series: recent level (`log1p(last3)`), log-trend
slopes over 14 and 7 days, the log of the daily visits still required to
reach 100k, favorites ratio, average session length, age, momentum
(last-3-days vs previous-3-days mean), zero-visit days, last-day spike,
and a 30-day damped-trend projection of total visits. Features are
standardized with the fitted means/standard deviations and scored with
the fitted weights and bias in `main.py`.

Week context gates the output: if both the estimated drift and the
median week-over-week growth of the established (≥25k visits) games are
below 0.90 the model abstains (empty ranking). Otherwise the
probability threshold is 0.05 in fast-growth weeks (median growth
> 1.2) and 0.15 otherwise, with a cap of 10 / 6 / 4 ranked games
respectively. Only games below 25k visits are eligible.

## Validation

- Leave-one-week-out (LOSO) mean score: **0.317**
- Empty weeks (no qualifying game) predicted correctly: **3/3**

## Running

`main.py` (Python 3.13 standard library only) reads every `*.in` file
(`{"games": [...]}`) from `MAKEFUN_INPUT_DIR` (default `/input`) and
writes `{"ranked": [...]}` as `<id>.out` to `MAKEFUN_OUTPUT_DIR`
(default `/output`).
