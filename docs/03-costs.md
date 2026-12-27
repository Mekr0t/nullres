# 03 — Costs and execution

The arithmetic that decides whether a research direction is worth pursuing.
Almost nobody runs it before spending a month on features.

```bash
python -m nullres budget --config configs/btc_1h.toml
```

---

## The equation

For a directional strategy:

```
edge             = 2 * accuracy - 1
E|move| over h   = sigma * sqrt(h) * sqrt(2/pi)     driftless walk
gross per trade  = edge * E|move|
cost per trade   = 2 * (fee + slippage)             round trip, both sides
```

Break-even needs `gross >= cost`. Rearranged either way:

```
required_accuracy(h)  = 0.5 * (1 + cost / E|move|(h))
breakeven_hold(acc)   = (cost / (edge * sigma * sqrt(2/pi)))^2
```

Both live in `nullres/costs.py`. `tests/test_costs.py` asserts they are exact
inverses of each other, because they are the same equation rearranged and it
would be embarrassing if they disagreed.

**`sqrt(2/pi)` assumes the returns are normal, and they are not** — so
`nullres budget` measures the move instead, and prints both. On BTC 1h the
formula says 0.54% per bar against a measured 0.40%.

The error is not a constant you could divide out; it changes sign with the
horizon. Fat tails inflate sigma relative to a typical SHORT move, so the model
overstates the move and understates the accuracy you need — the flattering
direction, at exactly the holding periods people are drawn to. Aggregation pulls
longer horizons back toward normal and drift pushes them past it:

```
        ratio of measured to modelled E|move|, BTC 1h
  h=1   0.751     h=24  0.816     h=168  0.871     h=720  0.994
```

`empirical_abs_move` sums the actual overlapping windows, and
`breakeven_hold_empirical` bisects against it since no closed form survives
dropping the assumption.

## What it says about hourly BTC

Measured sigma is 0.6715% per bar. At Binance spot taker (10bps) plus 2bps
slippage, a round trip costs 0.24%.

```
hold (bars)   E|move|   measured   modelled acc   measured acc
  1             0.54%      0.40%       72.4%          79.8%
  6             1.31%      1.00%       59.1%          62.0%
  12            1.86%      1.45%       56.5%          58.3%
  24            2.62%      2.14%       54.6%          55.6%
  168           6.94%      6.05%       51.7%          52.0%
  720          14.38%     14.29%       50.8%          50.8%
```

`nullres budget` prints both columns. **Trust the measured one.**

And inverted — how long you must hold, given the accuracy you actually have:

```
accuracy    modelled bars   measured bars   measured duration
51%                   502             557          23.2 days
52%                   125             166           6.9 days
55%                    20              31          31.0 hours
60%                     5               9           9.0 hours
```

`~duration` is bars converted at *this config's* bar size. It has to be: bars
are not a unit of time, and the whole point of the next section is that duration
is what stays fixed across timeframes while the bar count does not.

**The measured out-of-sample accuracy of the gradient-boosted model on this
data is 49.7%–52.2%, AUC 0.49–0.53.** Read that against the table. A 51% model
needs to hold for three weeks. The original baseline held for one bar.

This is why the baseline lost 100%, and why no amount of feature engineering
would have rescued it. The costs were structurally larger than the signal.

## Changing timeframe is NOT a cost lever

This one is worth getting right, because the intuition points the wrong way.

Moving from 1h to 1d bars *looks* like it should help: daily bars move ~3.3%
against the same fixed 24bps round trip, versus 0.67% for hourly. The cost is a
much smaller fraction of the move.

It does not help, because volatility scales as `sqrt(bar length)`:

```
sigma      ∝ sqrt(bar_length)
breakeven bars ∝ 1 / sigma^2  ∝  1 / bar_length
breakeven DURATION = bars x bar_length = constant
```

Measured on BTCUSDT at 51% accuracy and 12bps/side — every sigma below is the
realised standard deviation of that timeframe's log returns, not the 1h figure
scaled up:

```
1h    sigma 0.6715%   ->  557 bars   =  23.2 days
4h    sigma 1.3054%   ->  140 bars   =  23.3 days
1d    sigma 3.2912%   ->   24 bars   =  24.0 days
```

**Break-even is ~23 days regardless of timeframe** (measured; the Gaussian
model says ~21 and is too forgiving). `tests/test_costs.py::
test_breakeven_duration_is_invariant_to_timeframe` pins this.

The measured numbers sit slightly *below* perfect sqrt-scaling — `0.6715% × 2`
would put 4h at 1.3430% against a realised 1.3054%. That gap is real (returns
are not iid across the aggregation) and small enough not to disturb the
conclusion. Quoting the scaled figure as if it were measured is a different
matter, and this table used to do it.

So what does timeframe change? Signal-to-noise (fewer, larger bars carry less
microstructure noise), sample size (52,000 hourly bars vs 2,200 daily), and how
precisely you can time an entry. Those are real considerations. Costs are not
among them.

Choose the **timeframe** for signal quality and sample size. Choose the
**holding period** to beat costs. They are separate decisions, and conflating
them will send you chasing a saving that does not exist.

## The three levers, in order of effect

### 1. Hold longer (in wall-clock time, not bars)

Turnover is the dominant term, and `sizing.min_hold` is a hard cap:
`n_bars / min_hold` state changes, maximum. In the 1h results,
`mean_reversion` trades 1,330 times and pays a 79.8% cost drag; `ml_direction`,
held to `min_hold=336`, trades 132 times and pays 18.1% (and still loses money —
turnover was not its only problem).

### 2. Match the label horizon to the holding period

A model trained to predict 24 bars ahead tells you nothing about whether to
hold for 500. If `nullres budget` says you need 500-bar holds, the label has to
ask a 500-bar question.

`pipeline.coherence_warnings` prints a warning when `label.horizon` and
`sizing.min_hold` differ by more than 4x, because that configuration produces
a number that means nothing.

### 3. Use hysteresis, not a single threshold

A single cutoff makes the position chatter every time the signal grazes it.
Separate entry and exit bands stop that:

```toml
long_entry = 0.56    # enter above this
long_exit  = 0.50    # but don't leave until below THIS
```

`tests/test_sizing.py` shows a signal oscillating `0.57, 0.55, 0.57, 0.55...`
producing **one** trade with hysteresis and **99** without.

## Execution timing

```
decide at close[t]  ->  fill at open[t+1]  ->  exit at open[t+2]
position[t] is held from open[t+1] to open[t+2]
cost charged on the notional traded at the fill
```

## What a position earns

A target weight is an instruction to trade once. After the fill the engine holds
a fixed number of **contracts**, and the notional follows the price until the
target changes or a scheduled rebalance arrives. Per bar, in this order:

```
fee        rate x notional traded, drift that has to be traded back included
impact     optional, see below
price P&L  sum of notional x SIMPLE return
funding    sum of notional x rate, for every settlement in (open[t+1], open[t+2]]
margin     liquidated if equity <= maintenance_rate x gross notional
```

Two shortcuts the engine used to take, and no longer does. It multiplied weights
by *log* returns, which is exact only for a single 1x long: a short on a coin
that rose 50% lost 33%, and one on a coin that doubled lost 50% instead of
everything. And it kept weights constant between trades, which is a free
rebalance on every bar. `tests/test_accounting.py` checks both against ledgers
worked out by hand.

**Liquidation is a total loss.** The check runs at the end of each bar and inside
it, against the bar's high and low, one position at a time. The account is dead
from then on: no positions, no trades, -100% in the table and a line under it
with the date. `[margin]` in the config sets the rate (default 2.5% of gross
notional) or switches the check off.

## Slippage that depends on the coin and the size

By default slippage is one number, `cost.slippage_bps`, for every coin and any
order. Setting `cost.impact_coef` above zero adds a square-root impact term, per
asset and per trade:

```
slippage   = slippage_bps/1e4 + impact_coef x sigma_day x sqrt(order_usd / adv_usd)
order_usd  = capital_usd x |weight traded|
adv_usd    = mean daily dollar volume, 180 bars up to the close before the fill
sigma_day  = daily volatility, the same bars
```

```toml
[cost]
slippage_bps = 3.0        # the half-spread, always charged
impact_coef  = 1.0        # 0 = off, the default; about 1 is typical in the literature
capital_usd  = 100000.0   # the account the weights are applied to
```

A worked example: 10,000 USD of a coin that trades 100 million a day and moves 5%
a day costs `1 x 0.05 x sqrt(0.0001)` = 5bps, on top of the flat part. Four times
the order, or a quarter of the volume, doubles it.

What to know before reading a result that uses it:

- **The account does not grow.** Orders are sized on `capital_usd` for the whole
  backtest. That understates impact for a book that compounded its profits, and
  overstates it for one that lost.
- **Unknown liquidity is charged, not waived.** A coin that stopped trading is
  exited at the liquidity of its last traded bar. A coin with fewer than 30 bars
  of history is priced as if it traded 1 million USD a day at 10% daily
  volatility, which is 1% per side for a 10,000 USD order.
- **Everything still fills.** An order larger than a day's volume gets a terrible
  price, not a rejection.
- **The cost-sensitivity table sweeps the flat part.** Impact is charged on top in
  every row. `nullres budget` ignores impact altogether.
- `nullres run` and `nullres xsec` print the average slippage each book really
  paid, and the ledger records it as `paid_slippage_bps`.

`tests/test_impact.py` checks it against hand-worked trades and a separate loop.

## What the engine does not model

Be aware of these before trusting any number it produces:

- **Partial fills and depth.** Every order fills completely. By default your size
  does not move the market either: true for $1k, false for $1M. `impact_coef`
  above adds an average price for that, not an order book.
- **Slippage correlated with signal.** Not modelled. In reality it is
  worst exactly when your signal is strongest, because everyone else's signal
  fired too.
- **Funding on the single-asset path.** Those bars are spot. `nullres xsec`
  trades perpetuals and charges every actual settlement.
- **Real margin tiers and the mark price.** One flat maintenance rate stands in
  for tiers that run from about 0.4% for BTC to several percent for small alts.
  Liquidation is checked against last-trade highs and lows, which wick further
  than the mark price the exchange uses. Auto-deleveraging is not modelled.
- **Exchange downtime.** Binance has halted during precisely the moves a
  strategy most wants to trade.
- **Maker fees.** The configs assume taker (10bps). Resting limit orders are
  cheaper but do not always fill — and modelling that honestly requires
  order-book data this repo does not load.

Nearly all of these make live results worse than the backtest. The exception is
the liquidation check, where last-trade wicks can kill a book that the mark price
would have spared. When in doubt, raise `cost.slippage_bps` and see whether your conclusion
survives.
