"""Contract-level backtest with explicit execution timing and a margin account.

The timing convention, stated once and obeyed everywhere:

    position[t]  is decided using information up to the CLOSE of bar t
    the resulting trade is FILLED at the OPEN of bar t+1
    so position[t] earns the return from OPEN[t+1] to OPEN[t+2]
    and pays cost on whatever has to be traded at the fill

Assuming a fill at the close of the bar you just predicted is the second most
common way to invent a profitable strategy that does not exist. There is no
mechanism by which you observe a bar's close and also trade at it.

**What is held is contracts, not weights.** A target weight is an instruction to
trade once. Afterwards the number of contracts is fixed and the notional moves
with the price: a short that goes against you gets BIGGER, one that works gets
smaller. A trade happens only when the target changes or on a scheduled
rebalance bar, and it resets every holding to target x equity, so its turnover
includes the drift that has to be traded back. Holding the weight constant
instead would be continuous rebalancing, free of charge.

P&L is `notional x simple return`, summed over positions. The sum of
`weight x LOG return` that used to stand here is exact only for a single 1x
long: it turned a 1x short into -33% on a price rise of 50%, and into +100% on a
fall of 50%. `returns` are still log returns, but of the resulting equity.

**Margin.** All contracts are linear and share one cross-margin account. It is
liquidated when equity falls to `maintenance_rate` x gross notional, checked at
the end of every bar and inside it, against the high and low of the bar the
position is held through. Inside the bar each leg is stressed alone, at its own
adverse extreme, with the other legs still at the open: OHLC does not say
whether two extremes coincided, and assuming they all did would liquidate
healthy hedged books. A liquidation is treated as a total loss. The account does
not come back, so nothing trades after it.

Simplifications, all worth remembering:

  - One flat maintenance rate. The exchange uses tiers per symbol and size.
  - Highs and lows are last-trade prices. The exchange liquidates on the mark
    price, which wicks less and which this repo does not load.
  - Whatever a real liquidation would have left over is not returned.
  - Funding is charged only when the caller supplies it. The panel does; the
    single-asset path does not.
  - Slippage is one flat rate for every coin and any size, unless
    `cost.impact_coef` is set. Then thin coins and larger orders cost more, by
    the square-root model in `backtest.impact`.

Not modelled at all: partial fills, the order book itself, auto-deleveraging,
exchange downtime, and the fact that slippage is worst exactly when your signal
is strongest.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nullres.backtest.impact import (
    impact_scale, infer_bars_per_day, trailing_liquidity,
)
from nullres.config import MarginConfig

# What a dead account is worth. Zero is the honest number, but everything
# downstream works on log returns and log(0) would turn every statistic into
# -inf or NaN. `summarize` reports a liquidated book as exactly -100%.
RUIN_EQUITY = 1e-6


@dataclass
class BacktestResult:
    equity: pd.Series          # cumulative equity, starts at 1.0
    returns: pd.Series         # per-bar NET log returns
    gross: pd.Series           # per-bar log returns before costs and funding
    position: pd.Series        # held after the fill, as a multiple of equity
    turnover: pd.Series        # notional traded per bar, as a multiple of equity
    cost: pd.Series            # per-bar cost in log terms: gross - returns
    #: Gross notional still open at the END of each bar, as a multiple of
    #: equity: what getting out there would take. See `restrict`.
    open_notional: pd.Series | None = None
    cost_rate: float = 0.0     # fee + flat slippage per unit traded
    slippage_rate: float = 0.0          # the flat slippage alone
    #: Size-dependent slippage, as a fraction of equity: what each bar's trades
    #: paid, and what closing `open_notional` would. None when it is off.
    impact: pd.Series | None = None
    closing_impact: pd.Series | None = None
    #: The bar whose return is the total loss, or None. Like every row here it
    #: is labelled by its decision, so the event is inside the bar after it.
    liquidated_at: pd.Timestamp | None = None
    #: (bars x assets), only with `detail`: what each holding earned from its
    #: price and from funding, as a fraction of equity right after the fill.
    #: Zero from the ruin on, because a liquidation has no legs to split into.
    price_pnl: np.ndarray | None = None
    funding_pnl: np.ndarray | None = None

    @property
    def n_trades(self) -> int:
        return int((self.turnover > 1e-12).sum())

    @property
    def total_cost(self) -> float:
        return float(self.cost.sum())

    @property
    def paid_slippage_bps(self) -> float | None:
        """Average slippage per side over everything traded, flat part included.

        None when nothing traded, or when impact is off and it is the flat rate.
        """
        traded = float(self.turnover.sum())
        if self.impact is None or traded <= 0:
            return None
        return 1e4 * (self.slippage_rate + float(self.impact.sum()) / traded)


def simulate(index: pd.Index, target: np.ndarray, log_ret: np.ndarray,
             cost_cfg, margin: MarginConfig | None = None,
             funding: np.ndarray | None = None,
             adverse_up: np.ndarray | None = None,
             adverse_down: np.ndarray | None = None,
             rebalance: np.ndarray | None = None,
             signed: bool = False,
             impact: np.ndarray | None = None,
             detail: bool = False) -> BacktestResult:
    """The accounting behind both `backtest` and `crosssec.backtest_panel`.

    Every array is (bars x assets) and row t describes the holding period of
    position[t], open[t+1] -> open[t+2].

    Args:
        target: target weights, as multiples of equity.
        log_ret: log price change over the holding period.
        margin: defaults to `MarginConfig()`, i.e. switched on.
        funding: funding rate settled during the period; longs pay it. It is
            charged on the notional at the END of the bar, because that is where
            the settlements fall whenever bars are no longer than the interval.
        adverse_up: high of the holding bar relative to its open, minus one.
        adverse_down: the same for its low. Without these two, margin is only
            checked at the end of the bar.
        rebalance: True on bars where the book is reset to target although the
            target did not change.
        signed: report `position` as net rather than gross notional.
        impact: `impact.impact_scale` at the close of t. Trading |dw| of an
            asset costs |dw| x (flat rate + impact x sqrt(|dw|)).
        detail: also return `price_pnl` and `funding_pnl`.

    There is no loop over bars. Between two trades the whole account scales
    with the equity it started from, so each stretch can be computed as if it
    started from 1.0, all of them at once, and compounded afterwards. The margin
    condition is a ratio and does not care about the scale either.
    """
    margin = MarginConfig() if margin is None else margin
    maintenance = margin.maintenance_rate if margin.enabled else 0.0
    rate = (cost_cfg.fee_bps + cost_cfg.slippage_bps) / 10_000.0
    n = len(target)
    if n == 0:
        raise ValueError("no bars to backtest")
    # A NaN here would make the ruin check false and the cost unreadable.
    if impact is not None and not (np.isfinite(impact) & (impact >= 0)).all():
        raise ValueError("impact must be finite and non-negative")

    traded = np.ones(n, dtype=bool)
    traded[1:] = (target[1:] != target[:-1]).any(axis=1)
    if rebalance is not None:
        traded |= rebalance
    start = np.maximum.accumulate(np.where(traded, np.arange(n), 0))

    # Bars after a ruin are computed too and thrown away below. They can be
    # negative or overflow, which is harmless and not worth a warning.
    with np.errstate(all="ignore"):
        # Notional at the open and at the end of each holding period, per unit
        # of equity right after the last fill.
        path = np.zeros((n + 1, target.shape[1]))
        np.cumsum(log_ret, axis=0, out=path[1:])
        opened = target * np.exp(path[:-1] - path[start])
        closed = opened * np.exp(log_ret)

        paid = np.zeros(n) if funding is None else (closed * funding).sum(axis=1)
        total_paid = np.cumsum(paid)
        paid_since = total_paid - (total_paid - paid)[start]

        # Holdings are sized on equity AFTER the fee, so a 1x long owes nothing:
        # its cash is exactly zero and no crash can take it below its margin.
        cash = 1.0 - target.sum(axis=1)
        equity_open = cash - (paid_since - paid) + opened.sum(axis=1)
        equity_marked = cash - (paid_since - paid) + closed.sum(axis=1)
        equity_close = equity_marked - paid
        gross_close = np.abs(closed).sum(axis=1)

        # A trade moves the drifted holdings of the previous bar to target. It
        # is priced against equity before the fee; the fee on the fee itself is
        # rate^2, and ignoring it overstates the cost.
        held = np.zeros_like(target)
        held[1:] = closed[:-1] / equity_close[:-1, None]
        size = np.abs(target - held)
        turnover = np.where(traded, size.sum(axis=1), 0.0)
        kept = 1.0 - rate * turnover
        if impact is not None:
            size = size[traded]
            impact_paid = np.zeros(n)
            impact_paid[traded] = (impact[traded] * size * np.sqrt(size)).sum(axis=1)
            kept -= impact_paid
            # Getting out after bar t is a trade of bar t+1, at its liquidity.
            size = np.abs(closed) / equity_close[:, None]
            following = np.minimum(np.arange(n) + 1, n - 1)
            closing_impact = (impact[following] * size * np.sqrt(size)).sum(axis=1)

        dead = ((kept <= 0) | (equity_marked <= 0)
                | (equity_close <= maintenance * gross_close))
        if margin.enabled and adverse_up is not None and adverse_down is not None:
            size = np.abs(opened)
            loss = size * np.where(opened < 0, adverse_up, -adverse_down)
            # The stressed leg is also re-marked: a short got bigger.
            notional = (size.sum(axis=1)[:, None]
                        + np.where(opened < 0, loss, -loss))
            dead |= ((opened != 0) & (equity_open[:, None] - loss
                                      <= maintenance * notional)).any(axis=1)

        gross = np.log(equity_marked / equity_open)
        cost = np.log(equity_marked / equity_close) - np.log(kept)
        size = opened.sum(axis=1) if signed else np.abs(opened).sum(axis=1)
        position = size / equity_open
        open_notional = gross_close / equity_close

        price_pnl = funding_pnl = None
        if detail:
            price_pnl = (closed - opened) / equity_open[:, None]
            funding_pnl = (np.zeros_like(closed) if funding is None
                           else -closed * funding / equity_open[:, None])

    per_bar = [gross, cost, turnover, position, open_notional]
    closing = [open_notional]
    if impact is not None:
        per_bar += [impact_paid, closing_impact]
        closing.append(closing_impact)

    ruin = int(np.argmax(dead)) if dead.any() else None
    if ruin is not None:
        before = float((gross[:ruin] - cost[:ruin]).sum())      # log equity
        # Never above RUIN_EQUITY, and a total loss even for an account that
        # had already bled below it.
        lost = np.log(RUIN_EQUITY) - max(before, 0.0)
        if kept[ruin] > 0:
            cost[ruin] = -np.log(kept[ruin])
            gross[ruin] = lost + cost[ruin]
        else:                                    # the fee alone was the ruin
            cost[ruin], gross[ruin] = -lost, 0.0
        for series in closing:                   # nothing is left to close
            series[ruin] = 0.0
        for series in per_bar:
            series[ruin + 1:] = 0.0
        if detail:
            price_pnl[ruin:] = funding_pnl[ruin:] = 0.0

    net = gross - cost
    return BacktestResult(
        equity=pd.Series(np.exp(np.cumsum(net)), index=index),
        returns=pd.Series(net, index=index),
        gross=pd.Series(gross, index=index),
        position=pd.Series(position, index=index),
        turnover=pd.Series(turnover, index=index),
        cost=pd.Series(cost, index=index),
        open_notional=pd.Series(open_notional, index=index),
        cost_rate=rate,
        slippage_rate=cost_cfg.slippage_bps / 10_000.0,
        impact=None if impact is None else pd.Series(impact_paid, index=index),
        closing_impact=(None if impact is None
                        else pd.Series(closing_impact, index=index)),
        liquidated_at=None if ruin is None else index[ruin],
        price_pnl=price_pnl,
        funding_pnl=funding_pnl,
    )


def backtest(bars: pd.DataFrame, position: pd.Series, cost_cfg,
             margin: MarginConfig | None = None) -> BacktestResult:
    """Run the position series against the bars and charge realistic costs.

    `position` is a target: it is traded to when it changes and then left to
    drift. Funding is not charged, since these bars are spot. With
    `cost.impact_coef` set, liquidity is measured on the same bars.
    """
    if not position.index.equals(bars.index):
        raise ValueError("position and bars must share an index")

    log_open = np.log(bars["open"])
    # OPEN[t+1] -> OPEN[t+2]. The last two bars have no forward fill and earn 0.
    fwd = (log_open.shift(-2) - log_open.shift(-1)).fillna(0.0)

    def excursion(column: str) -> np.ndarray:
        """Extreme of the holding bar, t+1, relative to the fill at its open."""
        move = (bars[column] / bars["open"] - 1.0).shift(-1).fillna(0.0)
        return move.to_numpy(dtype="float64")[:, None]

    scale = None
    if cost_cfg.impact_coef > 0:
        known = trailing_liquidity(bars, infer_bars_per_day(bars.index))
        scale = impact_scale(known["adv_usd"], known["sigma_day"], cost_cfg)
        scale = scale.to_numpy()[:, None]

    return simulate(
        bars.index,
        position.astype("float64").fillna(0.0).to_numpy()[:, None],
        fwd.to_numpy()[:, None], cost_cfg, margin,
        adverse_up=excursion("high"), adverse_down=excursion("low"), signed=True,
        impact=scale,
    )


def restrict(result: BacktestResult, mask) -> BacktestResult:
    """Narrow a result to a subset of bars, rebasing equity to the first of them.

    Strategies are evaluated over the whole frame with positions ZEROED outside
    the out-of-sample window, not absent from it. A result therefore carries a
    block of structural zero returns, and summarising across them is not a
    harmless dilution: zeros scale the mean by their share `f` and the standard
    deviation by `sqrt(f)`, so the reported Sharpe comes out as

        sharpe_full = sqrt(f) * sharpe_oos

    which is 0.88x on the 4h config — every strategy understated by the same
    12%. The t-statistic is immune (the factor cancels top and bottom), which is
    why this survived a test suite that checks t-stats.

    **The closing trade is charged, not dropped.** A position still open on the
    last in-window bar has to be closed, and that trade lands on the first bar
    AFTER the window — so simply masking discarded it, leaving every book
    unbilled for getting out and `n_trades` short by one. Buy & hold reported a
    single trade for a round trip.

    What is charged is closing the notional actually open by then, at the
    configured rate plus each asset's own impact, on the final in-window bar.
    Copying the cost of the next bar instead would also bill the window for that
    bar's funding and for whatever was opened next, and would bill nothing for a
    book that carries on past the window. The RETURN of the next bar stays outside — you pay to
    leave, you do not earn the bar you left in. When the window runs to the end
    of the frame there is no following bar to close on and nothing is charged.

    **A liquidation outside the window still counts.** An account that died
    earlier has a flat line inside it, which would read as a strategy that did
    nothing. The total loss is carried onto the first bar after it instead. One
    that happens after the window is not part of the measurement.
    """
    selected = np.flatnonzero(np.asarray(mask, dtype=bool))
    r, gross = result.returns[mask], result.gross[mask]
    turnover, cost = result.turnover[mask], result.cost[mask]
    impact = None if result.impact is None else result.impact[mask]
    liquidated_at = result.liquidated_at

    if selected.size and liquidated_at is not None:
        ruin = result.returns.index.get_loc(liquidated_at)
        first = int(np.searchsorted(selected, ruin))
        if first == selected.size:
            liquidated_at = None
        elif selected[first] != ruin:
            r, gross = r.copy(), gross.copy()
            r.iloc[first] = gross.iloc[first] = np.log(RUIN_EQUITY)

    if (selected.size and selected[-1] + 1 < len(result.returns)
            and result.open_notional is not None):
        closing = float(result.open_notional.iloc[selected[-1]])
        if closing > 0:
            fee = result.cost_rate * closing
            if impact is not None:
                extra = float(result.closing_impact.iloc[selected[-1]])
                fee += extra
                impact = impact.copy()
                impact.iloc[-1] += extra
            # Floored, because leverage near 1/rate could owe more than it has.
            exit_cost = -np.log(max(1.0 - fee, RUIN_EQUITY))
            r, turnover, cost = r.copy(), turnover.copy(), cost.copy()
            turnover.iloc[-1] += closing
            cost.iloc[-1] += exit_cost
            r.iloc[-1] -= exit_cost

    return BacktestResult(
        equity=np.exp(r.cumsum()),
        returns=r,
        gross=gross,
        position=result.position[mask],
        turnover=turnover,
        cost=cost,
        open_notional=(None if result.open_notional is None
                       else result.open_notional[mask]),
        cost_rate=result.cost_rate,
        slippage_rate=result.slippage_rate,
        impact=impact,
        closing_impact=(None if result.closing_impact is None
                        else result.closing_impact[mask]),
        liquidated_at=liquidated_at,
    )


def buy_and_hold(bars: pd.DataFrame, cost_cfg,
                 margin: MarginConfig | None = None) -> BacktestResult:
    """Reference strategy: fully long from the first fill, never trades again."""
    pos = pd.Series(1.0, index=bars.index)
    return backtest(bars, pos, cost_cfg, margin)
