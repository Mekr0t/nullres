# Research report

> **Correction, 2026-12-27: the previous headline results were wrong.** The
> simulator had defects, all now fixed, and the published experiments have been
> re-run. No model-based long/short book beats buying and holding BTC, no
> deflated Sharpe is positive, and the best-known result ends in liquidation. What was wrong and
> what moved is [below](#what-the-correction-changed). One rule without a model
> has since reached a higher Sharpe than BTC; it is
> [not established either](#staggered-capped-carry).

The numbers. [docs/05-graveyard.md](docs/05-graveyard.md) explains what each
one means and why the hypothesis died; this file is the measurements.

Every result below is **out-of-sample** in the walk-forward sense: purged and
embargoed splits, positions decided at a bar's close and filled at the next
bar's open, fees and slippage charged on every change. Every result is also
**in-sample with respect to the research process** — the symbols, date ranges
and directions were chosen by someone who knew how the period ended. That
caveat is not boilerplate; see [02 — Leakage](docs/02-leakage.md#7-hindsight-in-the-research-process-itself).

---

## What the correction changed

Five defects in the simulator, and two in the bookkeeping around it:

1. The panel dropped candidates using future data: a coin with no forward label
   was not a candidate at all.
2. P&L was weight x **log** return, which over-credits shorts and high-volatility
   legs, and weights were held constant between trades, which is a free
   rebalance on every bar.
3. There was no margin and no liquidation.
4. Funding was smeared over bars instead of charged at each settlement.
5. Coins that had stopped trading were still held.
6. Drawdown ignored the starting equity.
7. The trial ledger undercounted (220, now 232).

Before and after, from the captured outputs of the two sets of runs. The new
out-of-sample window of the panel also ends a week later (6,950 bars against
6,909).

| result (Sharpe unless stated) | before | after |
|---|---|---|
| wide panel, 37 features, k=2 | 1.80 | **liquidated 2024-11-12** |
| wide, k=5 | 1.72 | -0.11 |
| wide, k=10 | 1.50 | -0.30 |
| wide, k=15 | 1.20 | 0.02 |
| wide, static_vs_alts | 1.60 | 0.44 |
| wide, mean AUC | 0.5575 | 0.5627 |
| narrow panel, 46 features, k=2 / k=3 / k=4 | 0.17 / 0.81 / 0.51 | -0.43 / -0.18 / -0.29 |
| narrow, static_vs_alts | 0.89 | **liquidated 2024-12-01** |
| narrow, mean AUC | 0.5450 | 0.5442 |
| 1h ml_direction / ml_meta / mean_reversion | -0.07 / -0.20 / -1.16 | -0.49 / -0.34 / -1.31 |
| 4h ml_direction / ml_meta / mean_reversion | -0.17 / -0.75 / -0.66 | -0.33 / -1.00 / -0.89 |
| 1d ml_direction / ml_meta / mean_reversion | 0.05 / 0.15 / -0.59 | -0.20 / -0.05 / -0.61 |
| best deflated Sharpe, any book | 0.45 (withdrawn) | negative (best -0.54) |

**The accounting is the main cause, not the liquidation rule.** The same new
positions on the wide 37-feature panel, scored four ways. These are one-off
diagnostics, not recorded in the run ledger:

| book (total / Sharpe) | old formula | simple returns, free rebalance | contracts, no margin | contracts + margin (final) |
|---|---|---|---|---|
| k=2 | 11363.6% / 1.36 | 13.6% / 0.04 | -38.1% / -0.10 | -100.0% / -0.63 |
| k=5 | 1239.9% / 1.29 | -11.3% / -0.06 | -22.4% / -0.11 | -22.4% / -0.11 |
| k=10 | 367.0% / 1.08 | -32.7% / -0.28 | -38.1% / -0.30 | -38.1% / -0.30 |
| k=15 | 308.8% / 1.26 | -3.7% / -0.03 | 2.1% / 0.02 | 2.1% / 0.02 |
| static_vs_alts | 1052.9% / 1.56 | 90.3% / 0.42 | 95.4% / 0.44 | 95.4% / 0.44 |

Even with free rebalancing and no margin at all, correct simple returns take k=2
from +11,364% to +13.6%. The old formula on the new positions gives 1.36 where
1.80 was published; that part of the gap comes from upstream of the accounting,
and this diagnostic does not separate it.

**What did not vanish is the ranking signal.** Mean AUC on the wide 37-feature
panel went from 0.5575 to 0.5627, 5 of 5 folds are above 0.5 and the shuffled
control is clean (§3.2). Predicting which coins will beat the median is not the
same as making money from it, and this project has now measured the difference.

**One result is withdrawn and not replaced.** The wide panel with 46 features
(the old headline: k=2 Sharpe 2.02, 378x, 0.45 deflated) could not be
regenerated: open-interest metrics are not cached for 94 of its 124 symbols,
roughly 138,000 requests and 6 hours. Its figures came from the defective
simulator. Treat them as void, not as pending confirmation.

---

## Read this before any table below: the multiple-testing correction

**232 distinct parameter combinations** produced sections 1 to 3, and the run
ledger holds every one of them:

```
  robust  130      sweep  50      run  24      xsec  26      ablate  2
```

The count was 220 until runs were fingerprinted by their command-line arguments
as well as their config file: `--universe` and `--top-n` are not config keys, so
experiments on two different universes had collapsed into one entry. 232 is still
a floor: two records predate variant counting and count as one trial each.
`prior_trials`, once an estimate of 214 for work that predated the ledger, is
**0**, because `scripts/reproduce_all.py` re-ran that work.

`deflated_sharpe` subtracts the Sharpe you would expect to reach by luck given
the number of trials:

| result | sharpe | deflated @ 6 | deflated @ 232 |
|---|---|---|---|
| sma_cross, 4h derivatives window | 1.07 | 0.32 | -0.54 |
| donchian, 4h derivatives window | 1.06 | 0.31 | -0.56 |
| BTC only, on the panel window | 0.76 | 0.03 | -0.82 |
| donchian 4h | 0.59 | -0.02 | -0.72 |
| BTC buy & hold, 1h | 0.50 | -0.08 | -0.75 |
| xsec wide static_vs_alts | 0.44 | -0.29 | -1.14 |
| xsec wide k=15, the best model book | 0.02 | -0.71 | -1.56 |

The deflation term is `e_max * sqrt(bars_per_year / n_obs)`, so it depends on how
many bars a result was measured over and cannot be carried from one row to
another.

Sensitivity, so no single number is taken as precise (sma_cross, the best row):

```
  trials      1      6     25    100    232    500   1000
  deflated  1.07   0.32  -0.08  -0.38  -0.54  -0.68  -0.80
```

An earlier version of this file argued at length about whether the best deflated
figure was 0.05, 0.22 or 0.45. All three were computed on a simulator that did
not account for money correctly, and are historical. Deflation corrects for how
many times you looked. It cannot tell you the thing being corrected was noise,
and it certainly cannot tell you the simulator that produced it was wrong.

## 1. Single-asset direction — BTCUSDT

Purged walk-forward, 12bps/side, out-of-sample 2020-12 to 2025-12.

### 1h (44,190 OOS bars)

| strategy | total | sharpe | max dd | trades | cost drag |
|---|---|---|---|---|---|
| buy & hold | 355.3% | 0.50 | -77.2% | 2 | 0.2% |
| sma_cross | 173.3% | 0.49 | -57.6% | 308 | 30.9% |
| donchian | 107.7% | 0.41 | -54.7% | 304 | 30.6% |
| ml_meta | -52.3% | -0.34 | -78.9% | 127 | 15.0% |
| ml_direction | -72.3% | -0.49 | -78.0% | 132 | 18.1% |
| mean_reversion | -95.5% | -1.31 | -96.2% | 1,330 | 79.8% |

### 4h (9,980 OOS bars)

| strategy | total | sharpe | max dd | trades | cost drag |
|---|---|---|---|---|---|
| donchian | 144.4% | **0.59** | -40.7% | 66 | 7.6% |
| buy & hold | 148.6% | 0.38 | -77.0% | 2 | 0.2% |
| sma_cross | 74.8% | 0.35 | -56.2% | 62 | 7.2% |
| vol_target | 74.2% | 0.27 | -72.3% | 274 | 5.1% |
| ml_direction | -49.5% | -0.33 | -62.2% | 112 | 16.7% |
| mean_reversion | -83.2% | -0.89 | -92.4% | 290 | 29.7% |
| ml_meta | -85.6% | -1.00 | -88.0% | 113 | 14.3% |

### 1d (1,424 OOS bars)

| strategy | total | sharpe | max dd | trades | cost drag |
|---|---|---|---|---|---|
| buy & hold | 101.6% | 0.35 | -66.7% | 1 | 0.1% |
| sma_cross | 85.8% | **0.43** | -37.3% | 8 | 1.0% |
| donchian | 48.9% | 0.36 | -25.7% | 12 | 1.4% |
| ml_meta | -5.9% | -0.05 | -48.2% | 67 | 7.9% |
| ml_direction | -30.4% | -0.20 | -69.9% | 65 | 10.4% |
| mean_reversion | -75.7% | -0.61 | -84.0% | 37 | 4.7% |

The long-or-flat rules (buy & hold, sma_cross, donchian) are unchanged or nearly
so by the accounting fix. `vol_target`, long at fractional size, moved a little
because it is no longer rebalanced for free. Everything that shorts got worse,
which is what crediting shorts with log returns would predict. In these three
price-only tables no ML or mean-reversion row is positive; the derivatives config
in §2 is the exception for ML.

On daily bars per-fold AUC of `ml_direction` decays and ends *below* coin-flip
(0.548 → 0.541 → 0.422 → 0.422).

### The cost budget, measured

Break-even holding **duration** is invariant to bar size, because volatility
scales as `sqrt(bar length)`:

| timeframe | sigma/bar | modelled bars @51% | measured bars | measured duration |
|---|---|---|---|---|
| 1h | 0.6715% | 502 | **557** | 23.2 days |
| 4h | 1.3054% | 133 | **140** | 23.3 days |
| 1d | 3.2912% | 21 | **24** | 24.0 days |

Each sigma is the realised standard deviation of that timeframe's log returns.
The 4h row previously read 1.3430%, which is `0.6715% x 2` — the sqrt-scaling
rule, not a measurement, quoted in a table whose entire purpose is to check that
rule against reality.

The **modelled** column assumes Gaussian returns; the **measured** one sums the
actual overlapping windows. The gap is not a constant that could be divided
out — it changes sign with the horizon. On 1h bars the Gaussian overstates the
typical move by about 35% at one bar and understates it by nothing at 720, because
aggregation pulls the distribution toward normal while drift pushes long moves
past it. So the modelled figures are **too forgiving at short holds**, which is
the wrong direction for a tool built to kill ideas early.

The conclusion is unchanged and slightly stronger: break-even is **~23 days**
regardless of timeframe, not ~21. Pinned by
`tests/test_costs.py::test_breakeven_duration_is_invariant_to_timeframe`.

The same correction moves the headline single-bar number. At one-bar holds the
Gaussian says 72.4% accuracy is needed; measured, it is **79.8%**. The baseline
was even further from viable than this document used to claim.

---

## 2. Derivatives data — funding rates and open interest

BTCUSDT 4h, 2020-09 to 2025-12, matched-sample ablation (identical rows, folds
and benchmark; only the feature set differs).

```
  with derivatives      0.5455  0.5303  0.5368  0.5115  0.5343
                        mean 0.5317   std 0.0126   folds above 0.5: 5/5
  without derivatives   0.5014  0.4973  0.5224  0.5164  0.5619
                        mean 0.5199   std 0.0257   folds above 0.5: 4/5

  per-fold difference   +0.0441  +0.0330  +0.0144  -0.0049  -0.0276
  paired t-test over 5 folds: t = 0.92, p = 0.412
```

Reproduce: `python -m nullres ablate --config configs/btc_4h_deriv.toml`

**Feature importance.** `ls_accounts` — the long/short account ratio — is the
most important single feature in the model at **0.0312**, ahead of every
price-derived one (`z_168` is next at 0.0283). Four of the top ten are
derivatives. Funding *rate* itself carries nothing: `funding` scores 0.0002,
`funding_ma_3` -0.0004 and `funding_ma_21` -0.0010, against 0.0312 at the top.

Reproduce: `python -m nullres features --config configs/btc_4h_deriv.toml`

**The strategies on this window** (6,660 OOS bars from 2021-12):

| strategy | total | sharpe | max dd | trades | cost drag |
|---|---|---|---|---|---|
| sma_cross | 193.1% | 1.07 | -30.3% | 38 | 4.5% |
| donchian | 164.3% | 1.06 | -30.1% | 44 | 5.1% |
| ml_meta | 44.2% | 0.36 | -33.2% | 71 | 8.7% |
| ml_direction | 70.9% | 0.35 | -74.0% | 78 | 12.1% |
| buy & hold | 52.1% | 0.24 | -71.4% | 2 | 0.2% |

Both ML rows beat holding over this window (before the accounting fix they read
0.51 and 0.46), and both deflate below zero. The two price-only rules score far
higher than either.

**Robustness battery.** Both ML strategies KILLED:

| test | ml_direction | ml_meta |
|---|---|---|
| neighbourhood | **FAIL** — 48% sign flips vs 45% expected | **FAIL** — median cell -0.05, 40% positive |
| stability | ok — 2 of 3 years, mean excess -0.23 (p=0.87) | inconclusive — 0 of 3, mean -1.10 (p=0.15) |
| transfer | inconclusive — 1 of 4, mean -0.62 (p=0.30) | inconclusive — 2 of 4, mean -0.26 (p=0.65) |

Both are **KILLED** on the neighbourhood test alone: one grid is no smoother than
randomly scattered signs, the other has a losing median. The stability and
transfer counts cannot carry a verdict at three years and four symbols — see the
note on gate power in [01 — Workflow](docs/01-workflow.md).

The models disagree about which assets they work on, which is the tell:

```
                 ETH     BNB     SOL     XRP    (Sharpe vs buy & hold)
  ml_direction  -0.51   -0.99   +0.67   -1.65
  ml_meta       -1.75   -0.19   +0.50   +0.40
```

`ml_direction` on XRP was liquidated (2024-11-21).

---

## 3. Cross-sectional long/short

Out-of-sample 2022-10-30 to 2025-12-31, 6,950 bars. Positions are contracts: a
book is opened at 100% long and 100% short, its notional then follows prices
until the next rebalance, and it is liquidated, a total loss, once equity falls
to 2.5% of gross notional. The Sharpe of a liquidated book is a convention; read
the date.

### 11-symbol universe (fixed at 2021-12)

46 features. Mean AUC **0.5442**, 4/5 folds above 0.5
(0.482 / 0.521 / 0.571 / 0.591 / 0.556).

| book | total | sharpe | max dd | t-stat | trades |
|---|---|---|---|---|---|
| btc_only | 243.6% | **0.76** | -39.6% | 1.36 | 2 |
| equal_weight | 58.2% | 0.22 | -55.5% | 0.39 | 169 |
| longshort_k3 | -24.8% | -0.18 | -81.4% | -0.32 | 168 |
| longshort_k4 | -31.7% | -0.29 | -75.5% | -0.52 | 168 |
| longshort_k2 | -58.7% | -0.43 | -90.7% | -0.76 | 168 |
| static_vs_alts | -100.0% | -0.61 | -100.0% | -1.08 | 2 |

Every model book loses money; holding BTC beats all of them.

**Do not read `static_vs_alts` dying as a point for the model.** That benchmark
is rebalanced only when the set of tradable alts changes, so on this panel it
almost never trades and its short leg drifts until the account is gone
(2024-12-01). On a 42-bar schedule it would have made +14.0%, Sharpe 0.10 (a
one-off diagnostic, not recorded in the ledger). On the wide panel, membership
changes constantly, so there it is effectively rebalanced.

Verification (`nullres xsec --verify`): shuffled labels **0.4978**;
survivors-only **0.5517**, so not death-detection; 8.7% of absolute P&L from the
two symbols that delisted.

**Per-symbol skill.** Panel AUC is 0.5442. Broken down per symbol it is **0.505
at the median, with 5 of 10 symbols above 0.5** — best DOTUSDT 0.558, worst
MATICUSDT 0.445. Pooled AUC counts every (timestamp, symbol) pair together, so a
model that has only learned *which symbols are persistently better* scores above
chance without knowing when any individual symbol will do well. There is very
little within-symbol timing skill anywhere in this universe.

**46 against 37 features.** Without the nine open-interest features
(`--set data.metrics=false`) mean AUC is **0.5490**, against 0.5442 with them,
and the books are:

| book (37 features) | total | sharpe | max dd | t-stat | trades |
|---|---|---|---|---|---|
| longshort_k2 | -74.7% | -0.70 | -84.4% | -1.25 | 168 |
| longshort_k3 | -69.8% | -0.80 | -80.7% | -1.42 | 168 |
| longshort_k4 | -65.9% | -0.82 | -80.0% | -1.46 | 168 |

On this panel the extra features do not help the ranking, and every book loses
with or without them. The differences between the two sets of curves are far
larger than the difference in AUC, which is the usual sign that the curve at
~165 trades is decided by which positions landed. The same comparison on the
wide panel is **pending**: its 46-feature half has not been regenerated.

### 136-symbol universe (enumerated from the archive at 2021-12)

37 features. Top-40 by trailing dollar volume; 124 symbols ever qualify, 25 of
them delisted during the sample. Mean AUC **0.5627**, 5/5 folds above 0.5
(0.562 / 0.536 / 0.558 / 0.570 / 0.588).

| book | total | sharpe | max dd | t-stat | trades |
|---|---|---|---|---|---|
| btc_only | 243.6% | **0.76** | -39.6% | 1.36 | 2 |
| static_vs_alts | 95.4% | 0.44 | -49.0% | 0.78 | 625 |
| longshort_k15 | 2.1% | 0.02 | -56.4% | 0.03 | 555 |
| longshort_k5 | -22.4% | -0.11 | -84.2% | -0.19 | 286 |
| equal_weight | -26.5% | -0.13 | -69.0% | -0.24 | 580 |
| longshort_k10 | -38.1% | -0.30 | -79.8% | -0.53 | 432 |
| longshort_k2 | -100.0% | -0.63 | -100.0% | -1.12 | 147 |

**No long/short book beats holding BTC.** The k=2 book was liquidated on
2024-11-12.

**How k=2 died** (from the unrecorded diagnostic). It was short DOGE at weight
**-1.00** and long BNB and XRP at 0.5 each. Its other short had left the tradable
set, and `_neutralise` keeps a book dollar-neutral by rescaling the surviving
side, so the whole short side sat in one name. DOGE roughly doubled within the
rebalance period, and gross exposure went from 2x to 15.6x as equity shrank. A single
name had carried a whole side of the book like this on 687 of 6,936 bars held
(9.9%), longest stretch 40 bars.

**Gross exposure is not fixed at 2x.** Net-zero hides it: the k=5 book peaked at
4.84x. `sizing.max_leverage` does not apply to the panel (it clips a single-asset
position and `crosssec.py` never reads it). `btc_only` and `equal_weight` are the
only 1x books in the comparison.

**Cost sensitivity.** Fee held at 5bps:

| slippage/side | k=2 | k=5 | k=10 | k=15 | static |
|---|---|---|---|---|---|
| 3bps | -0.63 | -0.11 | -0.30 | 0.02 | 0.44 |
| 25bps | -0.66 | -0.59 | -0.89 | -0.66 | 0.30 |
| 50bps | -0.70 | -1.13 | -1.55 | -1.42 | 0.15 |
| 100bps | -0.77 | -2.16 | -2.80 | -2.83 | -0.16 |

k=2 is liquidated at every level. The model books have nothing left to lose to
slippage even at the configured 3bps, and realistic alt slippage makes them much
worse.

**Verification** (`--verify`): shuffled labels **0.5010** against 0.5627 real;
survivors-only **0.5687**, so not death-detection; **18.9%** of absolute P&L
(not netted) from the 25 symbols that stopped trading; largest contributors BAKE,
BNB, TRX, STORJ on the positive side and OCEAN, DOGE, TRB, REEF on the negative.

**Per-symbol AUC** over the 109 symbols with at least 200 scored bars has a
**median of 0.520, with 68 of 109 above 0.5** — best ENJUSDT 0.728, worst
REEFUSDT 0.382. Against 0.505 on the narrow panel (46 features), the ranking skill here is more
widely spread. It is a modest, verified ability to rank, and none of the books
above turns it into a return that beats doing nothing clever.

**The tail census missed the death.** It counts single-bar moves against short
positions: moves above +65% occurred 4 times in 350,840 symbol-bars, against
13,385 short-name-bars, so **0.15** expected hits. The book was ruined anyway, by
a move that built up over many bars between rebalances. A clean census is not
evidence that a book is safe.

### What the simulator still simplifies

One flat 2.5% maintenance margin for every coin and size; liquidation loses the
whole account; the check uses last-trade highs and lows, not the mark price; and
slippage in this section is a fixed number regardless of coin and size (section
4 charges it by liquidity). See
[03 — Costs](docs/03-costs.md#what-the-engine-does-not-model).

---

## 4. Rules without a model

### Momentum and funding carry

Same 136-symbol universe, top 40 by trailing volume, 10 long and 10 short,
rebalanced weekly, on the out-of-sample window of section 3 (2022-10-30 to
2025-12-31). The rules, the battery and the conditions of the verdict were
committed (`1d0ead2`) **before** either rule was run. Costs include slippage that
depends on the coin and the order, for a 100,000 USD account: 7.7 and 8.0bps a
side on average, plus the 5bps fee. 2026 has not been looked at.

| | momentum (30 days, skip 1) | carry (7-day funding) | BTC, held |
|---|---|---|---|
| total return | 24.6% | 72.1% | 243.6% |
| Sharpe | 0.13 | 0.41 | 0.76 |
| max drawdown | -55.7% | -63.6% | -39.6% |
| beta to BTC | -0.06 | -0.08 | 1 |
| median Sharpe of 9 neighbouring settings | 0.29 | 0.44 | |
| Sharpe over 7 rebalance days, min / median / max | -0.26 / 0.10 / 0.67 | 0.23 / 0.74 / 1.53 | |
| Sharpe with slippage doubled | -0.03 | 0.15 | |
| Sharpe without its 3 best coins | -0.24 | 0.01 | |
| 2023 / 2024 / 2025 | 9.3% / -19.9% / 21.0% | -32.6% / 78.5% / 63.6% | |
| bootstrap 90% interval of the Sharpe | -0.72 to 1.00 | -0.59 to 1.46 | |
| deflated Sharpe @ 241 | -1.45 | -1.18 | |
| **verdict** | **INCONCLUSIVE** | **INCONCLUSIVE** | |

Where the money came from, as a share of starting capital:

| | price, longs | price, shorts | funding | trading costs | total |
|---|---|---|---|---|---|
| momentum | 46.9% | -30.7% | 52.9% | -44.5% | 24.6% |
| carry | 8.2% | 28.2% | 89.7% | -54.0% | 72.1% |

**Momentum is close to dead.** It fails on doubled slippage and without three
coins, and more than its whole profit is funding it was not designed to collect.

**Carry is the best of the first four rules and still proves nothing.** It is positive on
every rebalance day and in every neighbouring setting. But without TRB, ZEC and SOL there is nothing left, it lost a third in
2023, and three years cannot exclude a Sharpe of zero.

**Do not read the 1.53.** The same carry book returns 35% or 707% depending only
on which day of the week it trades. That spread is the size of the luck in every
weekly number in this document. Picking the best day afterwards would be fitting it.

One coin explains much of the funding. TRB settled at -94% in September 2023
alone, so holding it paid the holder: 20.7 points of momentum's funding and 15.9
of carry's. (One-off diagnostic from the raw settlements, not in the ledger. The
same script rebuilt both totals bar by bar, independently of the engine, and got
the same 24.6% and 72.1%.)

### Relative strength and reversal

Same book, battery and window. These two definitions were committed (`2dc8c9a`)
before their own results but **after** momentum and carry had been run, so they
were chosen less blindly.

| | relative strength (30 days, BTC beta removed) | reversal (3 days) |
|---|---|---|
| total return | 28.5% | -84.6% |
| Sharpe | 0.16 | -1.29 |
| max drawdown | -58.3% | -93.2% |
| median Sharpe of 9 neighbouring settings | 0.09 | -1.19 |
| Sharpe over 7 rebalance days, min / median / max | -0.32 / 0.16 / 0.55 | -2.22 / -1.47 / -0.92 |
| Sharpe with slippage doubled | -0.00 | -1.61 |
| Sharpe without its 3 best coins | -0.36 | -1.49 |
| 2023 / 2024 / 2025 | 46.3% / -23.9% / 1.1% | 12.2% / -63.1% / -58.6% |
| bootstrap 90% interval of the Sharpe | -0.72 to 1.06 | -2.17 to -0.32 |
| deflated Sharpe @ 259 | -1.44 | -2.89 |
| **verdict** | **INCONCLUSIVE** | **KILLED** |

**Relative strength is momentum again.** It fails the same four conditions, and
taking BTC out of the signal changed nothing that matters.

**Reversal is dead without reservations.** It loses on every rebalance day and in
every neighbouring setting, one of which is liquidated, and its break-even is at
zero times the costs: it would lose even if trading were free.

### Staggered, capped carry

Carry's score held differently: seven weekly tranches a day apart, no coin above
5% of equity, the rest in cash, the account reset to target once a day. It was
committed (`7ce9d38`) before its own result but **designed after seeing carry's
results on these coins and years**, to remove the two weaknesses seen there. So
this table is not independent evidence, however good it looks.

| | staggered carry | carry | BTC, held |
|---|---|---|---|
| total return | 104.4% | 72.1% | 243.6% |
| Sharpe | 1.15 | 0.41 | 0.76 |
| max drawdown | -26.3% | -63.6% | -39.6% |
| gross exposure | 1.15x on average | 2x target | 1.09x |
| beta to BTC | -0.05 | -0.08 | 1 |
| median Sharpe of 9 neighbouring settings (worst) | 0.95 (0.72) | 0.44 | |
| Sharpe over rebalance phases, min / median / max | 0.99 / 1.07 / 1.15 (6 times of day) | 0.23 / 0.74 / 1.53 (7 days) | |
| Sharpe with slippage doubled | 0.95 | 0.15 | |
| Sharpe without its 3 best coins | 0.63 | 0.01 | |
| 2023 / 2024 / 2025 | 18.8% / 31.2% / 33.9% | -32.6% / 78.5% / 63.6% | |
| bootstrap 90% interval of the Sharpe | 0.22 to 2.13 | -0.59 to 1.46 | |
| deflated Sharpe | -0.46 @ 277 | -1.18 @ 241 | |
| **verdict** | **INCONCLUSIVE** | **INCONCLUSIVE** | |

As a share of starting capital: price of the longs 37.6%, price of the shorts
38.3%, funding 62.2%, trading costs -33.6%. Break-even is at 3.8 times the costs.

**One condition of eleven failed, and it is the one about luck.** After 277
trials, a Sharpe of 1.15 over three years is less than the best that chance alone
would be expected to produce. The bootstrap interval above zero does not answer
that: it knows nothing about the other 276. The trial count is not a perfect
judge either, since many of those trials are close relatives, but the rule was
fixed beforehand and stays.

**What cannot be said from this:** which change helped. Staggering, the cap and
the lower exposure came together, and taking them apart would mean more trials on
the same three years. The same three coins, TRB, ZEC and SOL, still earned the
most, and without them the Sharpe falls by almost half.

A separate script that imports nothing from `nullres` rebuilt the book from the
raw archive files, counting contracts bar by bar in dollars. It got the same
total, Sharpe and drawdown, and the same with slippage doubled, to 12 digits. That
rules out a coding error in the engine; it shares the engine's assumptions about
fills, impact and margin, and does not test them. (One-off, not in the ledger.)

---

## Reproducing

```bash
python -m nullres xrule --config configs/xrule_4h.toml --rule momentum
python -m nullres xrule --config configs/xrule_4h.toml --rule carry
python -m nullres xrule --config configs/xrule_4h.toml --rule relative_strength
python -m nullres xrule --config configs/xrule_4h.toml --rule reversal
python -m nullres xrule --config configs/xrule_4h.toml --rule carry_staggered
```

Every result above is described entirely by a file in `configs/`. The data
cache is not committed; `nullres fetch` rebuilds it from Binance's public
archives.

```bash
python -m nullres run    --config configs/btc_4h.toml
python -m nullres ablate --config configs/btc_4h_deriv.toml

# narrow panel
python -m nullres xsec   --config configs/xsec_4h.toml --verify

# wide panel, 46 features: NOT re-run on the corrected simulator
python -m nullres xsec   --config configs/xsec_4h.toml --universe 2021-12 \
                         --top-n 40 --verify

# wide panel, 37 features: the source of the figures in §3.2
python -m nullres xsec   --config configs/xsec_4h.toml --universe 2021-12 \
                         --top-n 40 --set data.metrics=false --verify
```

The 46-feature panel needs open-interest metrics for every symbol, a multi-hour
download (`scripts/precache_metrics.py`).

Pinned dependency versions are in `requirements.txt`. Backtest numbers are only
comparable across runs when the numerics are identical — a changed default in a
pandas rolling operation can shift every feature without failing a test.

`--verify` runs the shuffled-label control, the survivors-only refit, per-symbol
AUC, P&L attribution and the tail census, and prints them together
(`nullres/panelaudit.py`). The shuffled-label control permutes **within each
timestamp** so the label stays balanced in every regime, and draws from a stream
seeded by the timestamp so the answer does not depend on processing order.
Per-symbol skill is AUC rather than accuracy, because accuracy in a
beats-the-median panel is inflated by each symbol's own base rate.
