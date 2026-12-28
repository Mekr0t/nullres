# 05 — The graveyard

**This file is written by hand, on purpose.** Its value is in sentences like
"one bear market wearing a trend-following costume" — judgements about what a
result *means*. No amount of structured logging produces those, and a
generated version of this file would be a table of statuses that teaches
nobody anything.

What *is* generated is the evidence underneath it. Every run appends a record to
`runs/` — config, git SHA, metrics, verdict — so the numbers quoted here are
reproducible rather than remembered, and so a future experiment can be warned
that it is re-treading a dead end:

```
$ nullres log                    # the ledger
$ nullres run --config ...       # warns if this config is near a KILLED run
```

Prose without evidence rots. Evidence without prose is a spreadsheet. Deciding
what a result means stays the human's job; remembering it exactly stays the
machine's.

*For the measurements themselves, see [RESEARCH.md](../RESEARCH.md).*

Every hypothesis this repo has killed, why it died, and what it cost to find
out. Kept because the most expensive mistake in research is re-running a dead
end you already disproved and forgot about.

Add to it every time something dies. A negative result you can point at is
worth more than a positive one you can't reproduce.

---

## Predict next-bar direction with a gradient-boosted classifier

**Status:** dead. **Cost to disprove:** the original `baseline.py`.

These are the original script's own figures; it predates this harness and was not
re-run. Out-of-sample accuracy 54.25% over 47,502 bars — 18.5σ above coin-flip on the
iid reading, ~3.8σ after deflating for the 24-bar label overlap — and it still
lost 100%. It changed position 15,527 times in 47,502 bars; at 12bps that is
18.6 in log cost. The model was never the problem.

**Lesson:** run `nullres budget` first. At one-bar holds this needed **79.8%**
accuracy to break even — measured from the actual distribution of moves; the
Gaussian model flatters it to 72.4%. Nothing was ever going to close that gap.

---

## Direction prediction at any horizon, 1h / 4h / 1d

**Status:** dead. **Cost:** the whole `ml_direction` and `ml_meta` line of work.

Fold AUCs hover around coin-flip: **0.49–0.53** for `ml_direction` on 1h,
**0.47–0.56** across both models on 4h. On daily the AUCs
decay monotonically across folds and end *below* coin-flip (0.548 → 0.541 →
0.422 → 0.422) — a model fitting a regime that then ended.

Permutation importance on 32 features: only `vol_72` clears 0.01 (0.0244, next
is 0.0084), and 13 of the 32 score negative.

Every ML row in the price-only tables loses money, on all three timeframes. (With
derivatives data two are positive; they are dealt with below.)

**Lesson:** 32 technical indicators derived from OHLCV are 32 views of the same
four numbers. The information is not there to be extracted.

---

## Moving to a slower timeframe to escape costs

**Status:** dead — and it was never alive; the reasoning was simply wrong.

The intuition: daily bars move ~3.3% against the same fixed 24bps round trip,
versus 0.67% for hourly, so costs should matter less. But volatility scales as
`sqrt(bar length)`, so break-even bars scale as `1/bar_length` and break-even
**duration is invariant**:

```
1h   557 bars = 23.2 days      4h   140 bars = 23.3 days      1d   24 bars = 24.0 days
```

**Lesson:** choose the timeframe for signal quality and sample size; choose the
holding period to beat costs. Pinned by
`test_breakeven_duration_is_invariant_to_timeframe`.

---

## Donchian breakout on 4h

**Status:** dead as an alpha source — killed by judgement, not by the machine.
Alive as a drawdown tool, with caveats.

Looked like the best thing in the repo: Sharpe 0.59 vs buy & hold's 0.38,
-41% max drawdown vs -77%, on 66 untuned trades. Survived the parameter
neighbourhood test (100% of 19 cells positive, no sign flips) and cross-symbol
transfer (beat hold on 3 of 4: ETH, SOL, XRP; lost on BNB).

**The battery now returns INCONCLUSIVE, not KILLED, and that is the honest
answer.** Its mean excess Sharpe across the five years is **-0.04 with p=0.84** —
statistically indistinguishable from simply holding. The old KILLED verdict came
from a count gate ("beat hold in only 40% of years") that fires on a strategy
exactly as good as hold half the time at n=5. That was never evidence.

The kill stands anyway, on the reasoning below rather than on the gate — which
is the division of labour this repo claims: the machine reports what the
evidence supports, the graveyard decides what it means.

The case for killing it, once buy & hold is placed beside it:

```
  year     excess sharpe
  2021          +0.21
  2022          +0.56     <- most of the result
  2023          -0.50
  2024          -0.21
  2025          -0.27
```

Most of the advantage is 2022, where it cut a -64.7% year to -26.8%; 2021 adds a
smaller one and the three years since have all given some back. In 2023 and 2024
it surrendered roughly half the rally. A mechanism that beats holding in two of
five years, and whose five-year mean excess is zero, is a drawdown tool — you would hold it for the -41% instead of -77%, not for
return.

**Lesson:** a long-only filter over a bull market is profitable most years by
construction. Judge against the benchmark per period, not against zero. This
finding is what turned `verdict()` from an absolute test into an excess one.

**Second lesson, learned later and more expensively.** The original entry said
this "died on sub-period stability", and it had not — a 2-of-5 count is what a
coin flip produces half the time. The number that actually supports the kill is
the mean excess of -0.04, which says the rule adds nothing on average, and the
2022 concentration, which says what little it does is one regime. Counting
periods felt like evidence and was not.

---

## Volatility targeting

**Status:** dead on crypto. The premise was right; the mechanism is absent.

*The price statistics below are one-off analyses that no command regenerates.
They do not pass through the simulator. The battery figures are from the current
one.*

The premise held up beautifully — volatility really is an order of magnitude
more predictable than direction:

```
lag      ret     |ret|   vol_30
  1   -0.029    0.227    0.992
  6   -0.063    0.176    0.934
```

So the plan was to stop guessing direction and size by `1/sigma` instead. It
failed, for two independent reasons.

**1. No leverage effect in crypto.** Vol targeting works on equities because
volatility spikes accompany crashes — cutting exposure when vol rises avoids
losses. BTC has no such asymmetry. `corr(vol, forward 30-bar return) = +0.059`,
and the *highest*-vol quintile has the *highest* mean forward return:

```
  vol bucket    ann vol   mean fwd ret
  lowest          25.6%        +1.121%
  highest         97.6%        +1.395%
```

Up bars average 0.813%, down bars 0.824% — symmetric. De-risking on volatility
cuts the best periods as hard as the worst.

**2. Capped at 1.0, it is dominated by construction.** With `max_leverage=1.0`
the position sits at the cap on 54% of bars and can never exceed it, so it only
ever holds *less* than buy & hold — and pays fees to do so.

Battery verdict: **KILLED**, and decisively — this one needs no interpretation.
It beat buy & hold in **0 of 5 years**, and the mean excess Sharpe is **-0.19
with p=0.009**. That is evidence, not an unlucky count: the rule is reliably
worse than the thing you would have done anyway. It also trails hold on three of
the four other symbols, and is negative in absolute terms on two.

Worth contrasting with `donchian` above, which the old battery killed on the
same "0% / 40% of years" style of count. `vol_target` survives the stricter test
and donchian does not — the two were never the same finding.

**Lesson:** a real statistical regularity (vol clustering) is not the same as
an exploitable one. The regularity has to connect to returns through some
mechanism, and here it doesn't.

*Withdrawn footnote:* an earlier version recorded a higher gross Sharpe for the
uncapped, levered rule. It was computed by applying leverage to log returns,
which is one of the defects in the entry at the end of this file. Nothing is
known about that variant.

---

## Funding rates and open interest

**Status:** the DATA carries information. The STRATEGIES built on it are dead.
Those are two different claims and only the second was tested by the battery.

The one direction that brings information the price series does not contain.
Binance publishes 8-hourly funding rates (from 2020-01) and open-interest /
positioning metrics (daily archives, BTCUSDT from 2020-09).

**What the evidence says.** A matched-sample ablation — identical rows, folds
and benchmark, only the feature set differing:

```
  with derivatives      0.5455  0.5303  0.5368  0.5115  0.5343
                        mean 0.5317   std 0.0126   folds above 0.5: 5/5
  without derivatives   0.5014  0.4973  0.5224  0.5164  0.5619
                        mean 0.5199   std 0.0257   folds above 0.5: 4/5

  per-fold difference   +0.0441  +0.0330  +0.0144  -0.0049  -0.0276
  paired t-test: t = 0.92, p = 0.412
```

Reproduce: `python -m nullres ablate --config configs/btc_4h_deriv.toml`

Three observations, in descending order of confidence:

1. **`ls_accounts` — the long/short account ratio — is the single most
   important feature in the model** at 0.0312, ahead of every OHLCV transform
   (`z_168` is next at 0.0283), and four of the top ten are derivatives. That
   is new; nothing OHLCV-derived has ever led that list except `vol_72`.
2. **Consistency improved more than accuracy.** All five folds clear 0.5 with
   the data versus four without, at half the standard deviation. Mean AUC rises 0.0118.
3. **It is not statistically significant** (p = 0.41 on five folds), and the
   sign flips in two of them.

**Funding rate itself carries almost nothing.** `funding` scores 0.0002,
`funding_ma_3` -0.0004 and `funding_ma_21` -0.0010 — indistinguishable from
zero against the 0.0312 at the top of the list. The signal, such as it is,
comes from *positioning* — who is long and how much — not from the price of
carry. Worth knowing before spending more effort on funding transforms.

**Do not read the Sharpe numbers.** At ~80 trades the equity curve is decided by
which handful of positions landed. The AUCs above differ by one percentage point
and are computed over thousands of bars; a Sharpe difference computed over 80
trades is not evidence of anything. Believe the AUC.

### The battery verdict: both strategies KILLED

```
python -m nullres robust --config configs/btc_4h_deriv.toml \
    --strategy ml_direction --transfer-start 2021-12
```

| test | ml_direction | ml_meta |
|---|---|---|
| neighbourhood | **FAIL** — 48% sign flips vs 45% expected | **FAIL** — median cell -0.05, 40% positive |
| stability | ok — beat hold in 2 of 3 years | inconclusive — 0 of 3 years |
| transfer | inconclusive — beat hold on 1 of 4 | inconclusive — 2 of 4 |

**The single most damning number is not in that table.** It is the spread of
the transfer results, and the fact that the two strategies disagree about which
assets work:

```
                 ETH     BNB     SOL     XRP      (Sharpe vs buy & hold)
  ml_direction  -0.51   -0.99   +0.67   -1.65
  ml_meta       -1.75   -0.19   +0.50   +0.40
```

`ml_direction` does well on SOL and is liquidated on XRP. `ml_meta` is destroyed
by ETH and likes XRP. If positioning data carried a real, tradable signal about
crypto market structure, two models reading the same features would not disagree
like this about which assets it works on. A spread of more than 2 Sharpe across
four correlated majors is a random draw per symbol, not an edge with exceptions.

### Reconciling this with the ablation

The ablation result above still stands: adding derivatives raises mean AUC from
0.5199 to 0.5317 and `ls_accounts` is the model's most important feature. That
is a statement about **information**, measured over 6,660 bars.

The battery is a statement about **tradability**, measured over ~25 trades per
year per symbol. Both can be true, and here both are: the data contains perhaps
one percentage point of extra discrimination, and one point of AUC does not
survive contact with 24bps round trips and a 3-week holding period.

That is the same wall everything else in this file hit. It is not a modelling
failure — it is `nullres budget` again, from a different direction.

### What this does not rule out

The transfer test judged **strategies**, not the data. Untested: a
cross-sectional formulation (rank the five symbols by positioning extremity
rather than trade each independently), which is the natural use of a signal
that says "the crowd is offside on X relative to Y" and does not require any
single asset's signal to clear costs alone.

## Cross-sectional long/short

**Status:** dead. The model has a little verified ranking ability, and every book
built on it loses to holding BTC.

Rank an 11-symbol crypto universe and go long the top-k, short the bottom-k,
dollar neutral. Universe frozen as of 2021-12 including LUNAUSDT and MATICUSDT,
both later delisted. USD-M perps (you cannot short spot), funding charged.

```bash
python -m nullres xsec --config configs/xsec_4h.toml
```

**What there is.** Mean AUC **0.5442**, with folds 3-5 at 0.571 / 0.591 / 0.556.
Three checks:

| check | result | reading |
|---|---|---|
| shuffled labels | AUC 0.4978 | not a leak |
| survivors only | AUC 0.5517 | not just death-detection |
| per-symbol AUC | median **0.505**, 5 of 10 above 0.5 | **almost no per-symbol skill** |

That last row is the crack. Panel AUC is 0.5442 while the median symbol barely
beats chance — the model can hardly tell a given coin's good bars from its bad
ones. Pooled AUC counts every (timestamp, symbol) pair together, so knowing only
which symbols are persistently better already scores above chance. That is
mostly what it learned.

*This supersedes an early reading based on raw per-symbol accuracy ("skill is
concentrated in BTC"). In a beats-the-median panel, accuracy is inflated by each
symbol's own base rate, so a coin that persistently lagged scores high for a
model that learned only the lag. AUC is base-rate free.*

**And the trivial version wins.** Out-of-sample 2022-10 to 2025-12:

```
  book                 total   sharpe   max dd  t-stat  trades
  btc_only            243.6%     0.76   -39.6%    1.36       2
  equal_weight         58.2%     0.22   -55.5%    0.39     169
  longshort_k3        -24.8%    -0.18   -81.4%   -0.32     168
  longshort_k4        -31.7%    -0.29   -75.5%   -0.52     168
  longshort_k2        -58.7%    -0.43   -90.7%   -0.76     168
  static_vs_alts     -100.0%    -0.61  -100.0%   -1.08       2
```

Buy BTC and do nothing. It beats every model book on return, Sharpe, drawdown
and turnover simultaneously. The k=2 book's per-year record is 2023 **-84.3%**,
2024 **+44.5%**, 2025 **+35.7%** — and a -90.7% drawdown on a book labelled
"market neutral".

`static_vs_alts` (long BTC, short everything else) was liquidated on 2024-12-01,
and that is not a point for the model. It is rebalanced only when the set of
tradable alts changes, so here its short leg drifted for months. On a 42-bar
schedule it would have made +14.0%, Sharpe 0.10 (a one-off diagnostic, not
recorded). The benchmark's construction is a weakness; the model books lose on
their own account.

**Lesson:** a model can have genuine, measurable ranking ability and still be
worthless. ~0.54 AUC, ~168 trades and a narrow book turn into losses. Always
construct the dumbest strategy that could explain your result and check you beat
it. Here the dumbest thing available was better.

### Two measurement bugs this exposed

1. **Benchmarks were not restricted to the model's out-of-sample window.**
   `equal_weight` ran from 2021-12 while the book only traded from 2022-10, so
   it absorbed the entire bear market and reported -83.4% where the masked
   figure at the time was +15.0% (both historical). The strategy looked good for
   reasons that had nothing to do with the strategy.
2. **Delisting silently broke dollar-neutrality.** Zeroing a dead short leg
   leaves the remainder net long — for up to a full rebalance period, at exactly
   the moment the market is disorderly. A "market-neutral" book quietly becoming
   directional is worse than a directional one, because nothing in the metrics
   says so. `_neutralise` now rescales each side, or goes flat if a side dies.

*Footnote on survivorship:* the machinery is correct but barely bound here.
LUNAUSDT stopped trading on 2022-05-12, before the first test fold opened, so it
never entered the out-of-sample result at all. MATICUSDT (last traded 2024-09-04)
did. A universe fixed in 2021-12 still cannot capture assets that were never
listed on Binance perps, so this is *less* survivorship-biased, not unbiased.

## Wide cross-sectional (136 symbols)

**Status:** dead. It has the most broadly spread ranking signal in this project,
no book built on it beats holding BTC, and the narrowest one is liquidated.

The narrow version above forced a two-name book, so the obvious next move was
width. Universe enumerated mechanically from the archive — every USDT perp
trading in 2021-12 (**136** symbols), screened to the top 40 by *trailing*
dollar volume. 124 ever qualify, and 25 of those stopped trading during the
sample.

```bash
# 46 features: NOT re-run on the corrected simulator
python -m nullres xsec --config configs/xsec_4h.toml --universe 2021-12 --top-n 40 \
    --verify

# 37 features, open-interest features switched off: the figures below
python -m nullres xsec --config configs/xsec_4h.toml --universe 2021-12 --top-n 40 \
    --set data.metrics=false --verify
```

The 46-feature run needs open-interest metrics this machine does not have cached,
so only the 37-feature results exist. Whether those features help or hurt on the
wide panel is pending.

**The original width comparison was confounded, and I nearly published it.** The
narrow panel carried 46 features and the wide one 37, so a rise in AUC "because
the universe got wider" also stripped out nine features — including
`ls_accounts`, which the derivatives section above calls the single most
important feature in the model. The derivatives ablation was careful to match
samples exactly; this comparison was not. Matched at 37 features, mean AUC is
0.5490 narrow and **0.5627** wide: width is worth +0.0137, where the unmatched
pair would suggest +0.0185. The lesson is that a confound can sit inside a result
for months when the result agrees with what you expected.

**The signal is real.**

| check | result |
|---|---|
| shuffled labels | AUC 0.5010 — not a leak |
| survivors only | AUC 0.5687 — not death-detection |
| delisted contribution | 18.9% of absolute P&L, from 25 symbols |
| contributor spread | BAKE, BNB, TRX, STORJ up; OCEAN, DOGE, TRB, REEF down |
| per-symbol AUC | median **0.520**, 68 of 109 above 0.5 |

**The money is not.**

```
  book              total   sharpe   max dd  t-stat
  btc_only         243.6%     0.76   -39.6%    1.36
  static_vs_alts    95.4%     0.44   -49.0%    0.78
  longshort_k15      2.1%     0.02   -56.4%    0.03
  longshort_k5     -22.4%    -0.11   -84.2%   -0.19
  longshort_k10    -38.1%    -0.30   -79.8%   -0.53
  longshort_k2    -100.0%    -0.63  -100.0%   -1.12   liquidated 2024-11-12
```

### Why it is dead

**Correct accounting.** The same positions that score +11,364% on k=2 under the
old formula (weight x log return) make +13.6% under simple returns, before any
margin rule (a one-off diagnostic). There was no edge of the advertised size to
begin with.

**Concentration.** k=2 was short DOGE at -1.00 against BNB and XRP at 0.5 each:
its other short had left the tradable set and `_neutralise` put the whole short
side into one name. DOGE roughly doubled within the rebalance period, gross
exposure went from 2x to 15.6x, and the account was gone on 2024-11-12. An
earlier version of this entry described exactly this configuration and filed it
under "tail risk is untested": the tail census looked for single-bar moves, and
this was a drift over many bars.

**Costs.** They no longer decide anything on their own, because there is little
left to lose at the configured 8bps all-in, but they make every book worse:

```
  slippage   k=2     k=5    k=10    k=15   static
     3bps  -0.63   -0.11   -0.30    0.02     0.44
    25bps  -0.66   -0.59   -0.89   -0.66     0.30
    50bps  -0.70   -1.13   -1.55   -1.42     0.15
   100bps  -0.77   -2.16   -2.80   -2.83    -0.16      <- Sharpe
```

**And the benchmark it might hide behind is hindsight.** `static_vs_alts` is long
BTC because we know how 2022-2025 ended
([02 — Leakage](02-leakage.md#7-hindsight-in-the-research-process-itself)).

**Lesson:** ranking skill and a profitable book are different claims, and only
the first one survived. Check the second with an engine that counts money the
way an exchange does.

*Two suspicions I raised during this investigation were wrong and are recorded
so nobody re-chases them: the extreme bars are genuine market events (LUNA's
+346% is the real death-spiral bounce), not gap artifacts; and interior archive
gaps do NOT produce spanning returns, because reindexing before differencing
already yields NaN across holes.*

## The simulator that manufactured the headline

**Status:** fixed 2026-12-27. The most expensive entry in this file, because it
was not a strategy. It was the instrument.

**What it was.** Five defects. The panel dropped candidates using future data. P&L
was weight x log return, which over-credits shorts and high-volatility legs, and
weights stayed constant between trades, a free rebalance on every bar. There was
no margin or liquidation. Funding was smeared across bars. Coins that had stopped
trading were still held. Two smaller ones rode along: drawdown ignored the
starting equity, and the trial ledger counted 220 where there were 232.

**What it produced.** A wide-panel book at Sharpe 1.80 (2.02 with open-interest
features), described here as real, distributed, verified from five directions
and dying only to slippage. Re-run: liquidated. The verification was real and
beside the point — shuffled labels, survivors-only and per-symbol AUC test the
*signal*, and the signal passed. None of them tests the arithmetic that turns it
into money.

**How it hid.** 299 tests passed and nothing in them checked what a short pays.
The log-return formula is exactly right for a single 1x long, which is what the
buy & hold row is, so the one number anyone could check against the outside
world matched. The error ran in the flattering direction, and a flattering
number gets less scrutiny. A review of the code found it.

**What catches it now.** `tests/test_accounting.py` checks the engine against
ledgers worked out by hand and a bar-by-bar loop that shares no code with it,
shorts and liquidations included. `tests/test_crosssec_causality.py` rewrites
everything after a cutoff and requires the past to be bit-identical.

**What is left simplified:** one flat 2.5% maintenance margin, total loss on
liquidation, last-trade highs and lows rather than the mark price, and slippage
fixed regardless of coin and size.

**Lesson:** test the simulator's payoffs with hand-worked numbers, including the
side of the trade you find awkward, before believing anything it says.

## Short-term reversal across coins — KILLED 2026-12-27

Buy the coins that fell most over three days, short the ones that rose most,
weekly, 10 a side. Sharpe -1.29, -84.6%, negative on all 7 rebalance days and in
all 9 neighbouring settings. As a share of starting capital the two price legs
nearly cancel (+16.8% long, -11.7% short): there is no bounce to collect. What is
left is the bill, -34.0% of funding and -55.7% of trading costs. Cheaper
execution would not save it, since its Sharpe is not positive even at zero
trading costs.

Reproduce: `python -m nullres xrule --config configs/xrule_4h.toml --rule reversal`

---

## Still open

- **A better primary rule for `ml_meta`.** The meta-labeller currently filters a
  rule that is right 49.9% of the time. Filtering a coin flip yields a filtered
  coin flip.
- **Order-book imbalance and on-chain flows.** The remaining sources of
  genuinely new information, now that funding and open interest are in.
- **Funding carry without a model.** INCONCLUSIVE, not dead: positive on all 7
  rebalance days and in all 9 neighbouring settings, but Sharpe 0.41 is within
  luck and three coins carry it. Momentum and relative strength got the same
  verdict on much worse evidence. Held in seven capped tranches it reaches 1.15
  and fails only the correction for luck, but that version was designed after
  seeing the first one's results on the same years, so only later data can test
  it. See [the numbers](../RESEARCH.md#staggered-capped-carry).
- **Turning ranking skill into a book.** AUC 0.5627 across 136 symbols survived
  the correction. No construction tried so far makes money from it.
- **The 46-feature wide panel.** Not re-run; needs about 6 hours of metrics
  downloads.

*(Removed: "lower-cost execution" as the front-runner. That rested on the old
results. At 3bps slippage the wide books now score between -0.63 and 0.02, so
cheaper execution alone would not revive them.)*

*(Removed: "a wider cross-section" — done, and it died. Width raised mean AUC at
37 features from 0.5490 to 0.5627 and did not produce a book that beats BTC.)*
