# 04 — Labels and strategies

## Labels: what question are you asking?

The label choice matters more than the model choice. It is the difference
between a hard question and an impossible one.

### `next_bar_sign` — the baseline's label

"Will the next bar close higher?" Available for comparison; not recommended.

A 1h BTC bar's *measured* mean absolute move is 0.40%, against a round trip of
0.24%. So you are asking a model to call a coin flip well enough to clear
**60% of the typical move**, on the noisiest timescale available. Even at a
genuine 54% accuracy the economics do not work — see
[03 — Costs](03-costs.md).

This paragraph used to quote 45%, which is the same arithmetic against the
*Gaussian* `E|move|` of 0.54% rather than the measured 0.40%. Fat tails make a
typical short move smaller than sigma implies, so the modelled figure understates
the bar by a third — at exactly the one-bar horizon this label lives on. The
standard deviation of log returns is 0.6715%, `E|move|` derived from it is 0.54%,
and the honest number is the measured one.

### `fwd_return` — vol-scaled return over a horizon, with a dead band

Sign of the `horizon`-bar return, scaled by volatility, with small moves left
**unlabelled**:

```python
scaled = fwd_return / (sigma * sqrt(horizon))
y = 1 if scaled > deadband, 0 if scaled < -deadband, else NaN
```

The dead band matters. Without it, roughly half your training set is noise the
model dutifully tries to fit, and what it finds is spurious. Unlabelled rows
are still *predicted* — they just don't train.

### `triple_barrier` — the default

From the close of bar `t`, place three barriers: a profit target at
`+upper * sigma`, a stop at `-lower * sigma`, and a vertical barrier `horizon`
bars out. Label by whichever is touched first.

Two properties make it better than a fixed-percent target:

1. **Volatility scaling.** A 1% target is a routine move in March 2020 and a
   big one in July 2023. Mixing those trains a model that only works in whichever
   regime dominated your sample. Scaling by sigma makes the label mean the same
   thing throughout.
2. **Path dependence.** It asks whether price *travels* 1.5σ up before 1.5σ
   down — a question with real autocorrelation structure, and one that maps
   directly onto how a stop-loss actually behaves.

It also yields an honest `t_end` per row, which is what makes correct purging
possible. See [02 — Leakage](02-leakage.md#4-overlapping-labels-crossing-the-traintest-boundary).

**One deliberate pessimism:** when both barriers fall inside the same bar, OHLC
cannot tell which came first. The implementation assumes the **stop** hit first.
The alternative silently inflates every result the repo will ever produce.

### Overlapping labels need sample weights

With a 504-bar horizon, 504 consecutive rows describe almost the same stretch of
price. Treating them as 504 independent observations tells the model it has far
more evidence than it does. `validation/weights.py` computes each row's average
uniqueness — a row overlapped by 23 others carries ~1/24 the weight — and
`fit_predict_walk_forward` passes it as `sample_weight` by default.

---

## Strategies

### The rule baselines exist to be beaten

`sma_cross`, `donchian`, `mean_reversion`. Deliberately simple and deliberately
**not tuned** — a tuned rule isn't a benchmark, it's just another overfit
strategy with fewer parameters.

If a gradient-boosted model on 32 features cannot beat a 50/200 moving-average
cross after costs, the model has not learned anything worth the complexity. Say
so and move on. On this data, it cannot.

All strategies — rules included — are masked to the same out-of-sample window as
the ML strategies. A rule evaluated over six years against a model evaluated
over five is not a comparison.

### `ml_direction` — predict the direction

The obvious formulation, and the weaker one. The model must answer "which way",
which on liquid intraday crypto is close to unanswerable. Measured AUC here:
0.50–0.53.

### `ml_meta` — meta-labelling

The structural idea worth taking from this repo.

A simple rule decides **which way** to trade. The model only decides **whether
to take** the trade:

```
primary rule  ->  side ∈ {-1, 0, +1}
meta-label    ->  "was the rule right?"     (binary, balanced)
model         ->  P(rule is right)
position      ->  side  if  P > threshold  else  flat
```

Why it's easier:

- **The model may decline.** Declining is free; being wrong is not. A direction
  model must commit on every bar.
- **Clean binary target.** "Was the rule right" is naturally balanced, rather
  than an unbalanced 3-class up/down/flat problem.
- **Output maps to size.** `P(correct)` is exactly the quantity you want to
  scale a bet by.
- **Costs stay bounded.** The model can only reduce trading relative to the
  primary rule, never increase it.

It did not rescue the strategy here — the primary rule is right 49.9% of the
time and the model cannot reliably tell the good calls from the bad. But it is
the right shape for the problem, and it is where to attach a better primary
signal.

### Cross-sectional rules

No model. Each rule scores every coin in the panel, buys the ten highest scores
and shorts the ten lowest, equal weight, and resets the book once a week.

| rule | score at the close of `t` | the bet |
|---|---|---|
| `momentum` | log return over 30 days, ending one day ago | recent winners keep outperforming |
| `carry` | minus the funding settled per day over the last 7 days | whoever pays to stay in is on the crowded side |
| `carry_staggered` | as `carry`, held as seven capped tranches (below) | as `carry`, without leaning on one weekday or a few coins |
| `relative_strength` | what BTC does not explain of the 30-day return ending one day ago, over that residual's own noise | a coin's own trend persists better than one borrowed from BTC |
| `reversal` | minus the 3-day log return, over the coin's usual 3-day noise | short-term losers bounce relative to winners |

For `relative_strength`, beta is the OLS slope of the coin's bar returns on
BTCUSDT's over the 60 days ending at `t`; the residual is the coin's return
minus beta times BTC's, intercept left in, and the score is the sum of the
residuals over their standard deviation times the square root of their number.
BTCUSDT itself is not scored. `reversal` divides by the standard deviation of
the bar returns over 30 days times the square root of the bars in the lookback.

`strategies/cross.py` holds the definitions and why each might fail. Many perps
sit at exactly the default funding rate for weeks, so equal scores are common:
the coin with the higher trailing dollar volume gets the place, on both sides,
because it is cheaper to trade. The report says how often that decided.

`carry_staggered` has carry's score, primary setting and grid, and another book:

1. Seven weekly books of the usual kind, their schedules a day (6 bars) apart,
   averaged, each counting one seventh.
2. Every weight clipped to 5% of equity, whatever the number of coins per side.
   The excess is not redistributed; it stays in cash.
3. On every bar the larger side is scaled down to the gross of the smaller, so
   the book stays dollar neutral and gross can be below 2. An empty side means a
   flat book.
4. One account: the whole net book is reset to target once a day. That trades
   the drift back and is charged for it.

Its schedule repeats after a day, so its phases are shifts of 0 to 5 bars (the
hour of the day), and at least five of the six must be positive. It was designed
on 2026-12-27 **after** seeing `carry`'s results on the same coins and years,
namely their spread over rebalance days and their dependence on three coins. Its
result up to 2025 is therefore not independent evidence; only later data can
test it.

```bash
python -m nullres xrule -c configs/xrule_4h.toml --rule momentum
```

`xrule` runs one rule through a battery that was fixed on 2026-12-27, before any
rule had been run. The rules were not all chosen equally blind: `momentum` and
`carry` were fixed with nothing known, `relative_strength` and `reversal` after
those two had been run on the same coins and years, though before any result of
their own. Every book pays fees, slippage, impact and funding,
can be liquidated, and is measured on the window `xsec` measures its model on.

| test | what it asks |
|---|---|
| neighbourhood | three settings of the rule x 5, 10 and 15 coins per side |
| rebalance phase | the same book on a schedule shifted by 0, 6, ... 36 bars (0 to 5 for `carry_staggered`): is it the rule or the weekday? |
| costs | flat slippage and impact both doubled |
| concentration | the three coins that earned the most removed |
| bootstrap | 42-bar blocks of the net returns, 2,000 resamples |
| calendar years | one good year or several? |

The verdict is mechanical:

- **KILLED** if the primary book is liquidated, or its net Sharpe or the median
  Sharpe of the nine neighbourhood cells is not above zero.
- **SURVIVED** only if all of these hold as well: deflated Sharpe above zero at
  the ledger's trial count; 5th bootstrap percentile above zero; median Sharpe
  over the phases above zero, with all but at most one of them positive (six of
  seven, or five of six for `carry_staggered`); Sharpe above zero with doubled
  slippage and without the top three coins; at least two years with a gain and at
  most one with a loss.
- **INCONCLUSIVE** otherwise, with the conditions that failed.

Surviving means one thing: the rule is worth the 2026 holdout, and after that
paper trading. `xrule` refuses to read past 2025-12 without `--holdout`, because
data can only be unseen once. The ledger counts nine trials per rule. The other
runs are stress tests of the same hypothesis, not further chances to find one.

With `--holdout`, `data.end` must be 2026-12, since a freely chosen end date is a
way of tuning, and calendar 2026 alone is judged. For the same reason the start,
the bar interval, the universe month and `--top-n` must be the ones used up to
2025. Earlier bars serve only as
history for the ranking. Only the primary setting is measured: no neighbourhood
and no phases, which would each be another look. The ledger counts one trial.

- **KILLED** if the book is liquidated or its net Sharpe is not above zero.
- **SURVIVED** if its Sharpe is also above zero with slippage and impact doubled.
- **INCONCLUSIVE** otherwise.

Everything else is reported and decides nothing. One year cannot prove an edge:
the standard error of an annual Sharpe is about 1, so a rule with no edge passes
roughly half the time. SURVIVED there means paper trading only.

**One exception, decided on 2026-12-28 before any 2026 data was loaded.**
`carry_staggered` may be run on the holdout although it did not survive: it was
INCONCLUSIVE, meeting ten of eleven conditions and failing the deflated Sharpe.
More trials on the same three years could only make that correction harsher, so
later data is the only test left for it. This weakens the protocol, and the
result has to be read that way. It uses up 2026 for every other rule. The terms:

- one run, once the December 2026 archive is published, with the rule, the
  costs and `configs/xrule_4h.toml` as committed, apart from `data.end`;
- **KILLED** ends the rule: no variant of it is tried on 2026;
- **SURVIVED** leads to paper trading, not to money;
- **INCONCLUSIVE** (a profit that doubled slippage removes) leads to neither;
- whatever comes out is published.

Amended the same day, still before any 2026 data was loaded: three tickers of the
December 2021 universe now belong to another asset. LITUSDT is a different coin
from 2025-12-23, and NUUSDT and ANTUSDT are stock perpetuals from 2026-11-12 and
2026-11-17. Their bars are dropped from those days on (`REUSED_TICKERS` in
`nullres/data/universe.py`) in every panel, and paper trading leaves them out. The
only thing used to decide this was the exchange's listing dates.

```bash
python -m nullres xrule -c configs/xrule_4h.toml --rule carry_staggered --holdout --set data.end=2026-12
```

---

## Where to look next

The ranked list, given what this repo has already ruled out:

1. **A better primary rule for `ml_meta`.** The model is a filter. Filtering a
   coin flip yields a filtered coin flip, which is what the current results are.
   This is the highest-leverage change available.
2. **Data the price series doesn't contain.** Funding rates, open interest,
   order-book imbalance, on-chain flows. Thirty-two technical indicators derived
   from OHLCV are thirty-two views of the same four numbers, and `nullres features`
   will show you most of them carry nothing out of sample — on the 4h config
   only `vol_72` clears 0.01 AUC (0.0244, against 0.0084 for the next feature),
   and 13 of the 32 score *negative*.
3. **Cross-sectional instead of time-series.** "Which of these 50 assets will
   outperform the others" is a genuinely easier question than "will this one go
   up", and it hedges out the market move. It also introduces survivorship bias
   as a live concern — see [02 — Leakage](02-leakage.md#5-survivorship-and-delisting).

Model architecture is not on this list. It is nearly always the least valuable
lever, and it is the one people reach for first.
