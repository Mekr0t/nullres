"""The falsification battery for one cross-sectional rule. See `api.xrule`.

Everything a result could be tuned with is fixed here, on 2026-12-27, before
anyone had seen one: the book, the neighbourhood, the stress tests and the
verdict. None of it is an argument, because a battery whose parameters can be
moved after the fact is a search.

    book       10 coins long, 10 short, equal weight, reset every 42 bars
    grid       the rule's three settings x 5, 10 and 15 coins per side
    phases     the same book on a schedule 0, 6, ... 36 bars later
    costs      flat slippage and impact doubled; the break-even multiple
    top coins  the three that earned the most removed from the universe
    bootstrap  42-bar blocks of the net returns, 2,000 resamples

Every book is worth zero outside the walk-forward test folds of the config, the
same window `nullres xsec` measures its model on. Inside it the book is invested
from the first bar, on the ranking of the last rebalance before it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from nullres.backtest.engine import BacktestResult, restrict
from nullres.backtest.metrics import by_period, summarize
from nullres.crosssec import (
    Panel, backtest_panel, benchmarks, panel_positions, time_folds,
)
from nullres.errors import InsufficientDataError
from nullres.results import Condition
from nullres.strategies.cross import CROSS_RULES, cross_scores

log = logging.getLogger(__name__)

TOP_K = 10
REBALANCE = 42
GRID_TOP_K = (5, 10, 15)
PHASES = tuple(range(0, REBALANCE, 6))
COST_STRESS = 2.0
TOP_COINS = 3
BLOCK = 42
RESAMPLES = 2_000
SEED = 0

#: What one run adds to the multiple-testing count. The stress tests question
#: one hypothesis from several sides; they are not further chances to find one.
VARIANTS = len(GRID_TOP_K) * 3

#: Where the search for the break-even cost multiple gives up.
MAX_COST_MULTIPLE = 20.0


# ---------------------------------------------------------------------------
# The verdict
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Evidence:
    """The numbers the verdict is read from, and nothing else."""

    liquidated: bool
    sharpe: float
    grid_median: float
    deflated_sharpe: float
    bootstrap_p5: float
    phase_median: float
    phases_positive: int
    doubled_cost_sharpe: float
    without_top_sharpe: float
    years_positive: int
    years_losing: int


def decide(e: Evidence) -> tuple[str, list[Condition]]:
    """KILLED, SURVIVED or INCONCLUSIVE, with every condition behind it.

    A failed `kills` condition is KILLED. SURVIVED needs all of them. Anything
    else is INCONCLUSIVE. A value that is not a number fails its condition.
    """
    conditions = [
        Condition("primary liquidated", e.liquidated, "no", not e.liquidated, True),
        Condition("primary net Sharpe", e.sharpe, "> 0", e.sharpe > 0, True),
        Condition("median Sharpe of the grid", e.grid_median, "> 0",
                  e.grid_median > 0, True),
        Condition("deflated Sharpe", e.deflated_sharpe, "> 0",
                  e.deflated_sharpe > 0),
        Condition("bootstrap Sharpe, 5th percentile", e.bootstrap_p5, "> 0",
                  e.bootstrap_p5 > 0),
        Condition("median Sharpe over the phases", e.phase_median, "> 0",
                  e.phase_median > 0),
        Condition(f"phases with Sharpe > 0, of {len(PHASES)}", e.phases_positive,
                  ">= 6", e.phases_positive >= 6),
        Condition("Sharpe with slippage doubled", e.doubled_cost_sharpe, "> 0",
                  e.doubled_cost_sharpe > 0),
        Condition(f"Sharpe without the top {TOP_COINS} coins",
                  e.without_top_sharpe, "> 0", e.without_top_sharpe > 0),
        Condition("years with a gain", e.years_positive, ">= 2",
                  e.years_positive >= 2),
        Condition("years with a loss", e.years_losing, "<= 1",
                  e.years_losing <= 1),
    ]
    if any(c.kills and not c.passed for c in conditions):
        return "KILLED", conditions
    if all(c.passed for c in conditions):
        return "SURVIVED", conditions
    return "INCONCLUSIVE", conditions


# ---------------------------------------------------------------------------
# The pieces
# ---------------------------------------------------------------------------

def oos_window(times: pd.DatetimeIndex, cfg) -> pd.Series:
    """True on the bars of every walk-forward test fold of the config."""
    mask = pd.Series(False, index=times)
    for _, test_times in time_folds(times, cfg.split, cfg.label.horizon):
        mask.loc[test_times] = True
    if not mask.any():
        raise InsufficientDataError("no test fold in this date range")
    return mask


def rule_book(scores: pd.Series, panel: Panel, window: pd.Series,
              top_k: int = TOP_K, offset: int = 0) -> pd.DataFrame:
    """Target weights for one rule. Zero outside the window.

    Equal scores go to the coin with the higher trailing dollar volume, on both
    sides: many perps sit at exactly the default funding rate for weeks, and
    the more liquid one is cheaper to trade.
    """
    book = panel_positions(scores, panel, top_k=top_k, rebalance=REBALANCE,
                           offset=offset, tie_break=panel.adv_usd)
    book.loc[~window.to_numpy()] = 0.0
    return book


def tie_share(scores: pd.Series, panel: Panel, window: pd.Series,
              top_k: int = TOP_K) -> tuple[float, int]:
    """Share of rebalances in which equal scores fell on both sides of a cut-off.

    There the book was picked by volume, not by the rule. Also returns how many
    rebalances inside the window had enough coins to rank.
    """
    wide = scores.unstack("symbol").reindex(panel.times).to_numpy()
    tied = ranked = 0
    for i in range(0, len(wide), REBALANCE):
        row = np.sort(wide[i][~np.isnan(wide[i])])
        if not window.iloc[i] or len(row) < 2 * top_k:
            continue
        ranked += 1
        tied += bool(row[top_k - 1] == row[top_k] or row[-top_k] == row[-top_k - 1])
    return (tied / ranked if ranked else 0.0), ranked


def attribute(result: BacktestResult, positions: pd.DataFrame
              ) -> tuple[dict[str, float], pd.Series]:
    """Where the total return came from: by source, and by coin before costs.

    Both are in units of the starting capital, so the sources add up to the
    total return exactly. The price of that is weight: a bar counts for as much
    as the account was worth by then. `result` needs `detail=True`, and must not
    be masked. A liquidation has no sides, so what it took is its own source.
    """
    equity = result.equity.to_numpy()
    before = np.r_[1.0, equity[:-1]]
    price, funding = result.price_pnl, result.funding_pnl
    marked = 1.0 + price.sum(axis=1)
    # `cost` is trading and funding together. What remains is the trading.
    kept = np.exp(-result.cost.to_numpy()) * marked / (marked + funding.sum(axis=1))
    invested = (before * kept)[:, None]
    price, funding = price * invested, funding * invested

    weights = positions.to_numpy()
    out = {"price_long": float(price[weights > 0].sum()),
           "price_short": float(price[weights < 0].sum()),
           "funding": float(funding.sum())}
    change = equity - before
    lost = 0.0
    if result.liquidated_at is not None:
        ruin = result.returns.index.get_loc(result.liquidated_at)
        lost, change[ruin] = float(change[ruin]), 0.0
    out["trading_costs"] = float(change.sum()) - sum(out.values())
    out["liquidation"] = lost
    by_coin = pd.Series((price + funding).sum(axis=0), index=positions.columns)
    return out, by_coin.sort_values(ascending=False)


def market_exposure(returns: pd.Series, reference: pd.Series) -> dict[str, float]:
    """Beta and correlation of per-bar net returns to the reference asset's."""
    own = np.expm1(returns.to_numpy())
    market = np.expm1(reference.reindex(returns.index).fillna(0.0).to_numpy())
    if own.std() == 0 or market.std() == 0:
        return {"beta": 0.0, "correlation": 0.0}
    covariance = np.cov(own, market)
    return {"beta": float(covariance[0, 1] / covariance[1, 1]),
            "correlation": float(np.corrcoef(own, market)[0, 1])}


def bootstrap_sharpe(returns: pd.Series, bars_per_year: int, block: int = BLOCK,
                     resamples: int = RESAMPLES, seed: int = SEED) -> dict[str, float]:
    """Moving-block bootstrap of the annualised Sharpe of per-bar log returns.

    Blocks of consecutive bars keep the dependence inside a holding period,
    which drawing single bars would destroy. Returns the 5th and 95th percentile
    and the share of resamples at or below zero.
    """
    r = returns.to_numpy(dtype="float64")
    block = min(block, len(r))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(r) - block + 1,
                          size=(resamples, -(-len(r) // block)))
    sharpes = np.zeros(resamples)
    for i, row in enumerate(starts):
        sample = r[(row[:, None] + np.arange(block)).ravel()[:len(r)]]
        spread = sample.std(ddof=1) if len(sample) > 1 else 0.0
        if spread > 0:
            sharpes[i] = sample.mean() / spread * np.sqrt(bars_per_year)
    low, high = np.percentile(sharpes, [5, 95])
    return {"p5": float(low), "p95": float(high),
            "p_not_positive": float((sharpes <= 0).mean())}


def breakeven_multiple(sharpe_at) -> float:
    """Largest multiple of all trading costs that still leaves a positive Sharpe.

    `sharpe_at(m)` backtests at `m` times the costs. 0 means that the book does
    not pay even for free, `MAX_COST_MULTIPLE` that the search stopped there.
    """
    if not sharpe_at(0.0) > 0:
        return 0.0
    low, high = 0.0, 1.0
    while sharpe_at(high) > 0:
        low, high = high, 2 * high
        if high > MAX_COST_MULTIPLE:
            return MAX_COST_MULTIPLE
    while high - low > 0.05:
        middle = (low + high) / 2
        low, high = (middle, high) if sharpe_at(middle) > 0 else (low, middle)
    return low


# ---------------------------------------------------------------------------
# The battery
# ---------------------------------------------------------------------------

def run_battery(panel: Panel, cfg, rule: str, n_trials: int,
                verbose: bool = True) -> dict[str, Any]:
    """Every measurement and the verdict, as the fields of `XruleResult`."""
    spec, bpy = CROSS_RULES[rule], cfg.data.bars_per_year
    window = oos_window(panel.times, cfg)

    def say(text: str) -> None:
        if verbose:
            log.info("  %s", text)

    def simulate(book, cost=cfg.cost, offset=0, detail=False):
        return backtest_panel(book, panel, cost, rebalance=REBALANCE,
                              margin=cfg.margin, offset=offset, detail=detail)

    def measure(book, cost=cfg.cost, offset=0) -> dict:
        return summarize(simulate(book, cost, offset), bpy, n_trials, window)

    def row(metrics: dict, **setting) -> dict:
        return {**setting, **{k: metrics[k] for k in (
            "sharpe", "total_return", "max_dd", "liquidated")}}

    say("primary book")
    scores = [cross_scores(rule, panel.closes, panel.settlements, panel.tradable,
                           cfg.data.interval, params) for params in spec.grid]
    signal = scores[spec.grid.index(spec.primary)]
    book = rule_book(signal, panel, window)
    if not book.to_numpy().any():
        raise InsufficientDataError(
            f"the {rule} rule never had {2 * TOP_K} coins to rank, so there is "
            f"no book to measure")
    result = simulate(book, detail=True)
    primary = summarize(result, bpy, n_trials, window)
    returns = restrict(result, window).returns
    sources, by_coin = attribute(result, book)
    reference = panel.ret_next.get("BTCUSDT")
    exposure = None if reference is None else market_exposure(returns, reference)
    years = by_period(result, bpy, mask=window)
    ties, rebalances = tie_share(signal, panel, window)

    say("neighbourhood")
    grid = pd.DataFrame([
        row(measure(rule_book(s, panel, window, top_k=k)), **params, top_k=k)
        for params, s in zip(spec.grid, scores) for k in GRID_TOP_K])

    say("rebalance phases")
    phases = pd.DataFrame([
        row(measure(rule_book(signal, panel, window, offset=o), offset=o), offset=o)
        for o in PHASES])

    say("costs")

    def costs(fee: float, slippage: float):
        return replace(cfg.cost, fee_bps=cfg.cost.fee_bps * fee,
                       slippage_bps=cfg.cost.slippage_bps * slippage,
                       impact_coef=cfg.cost.impact_coef * slippage)

    doubled = measure(book, costs(1.0, COST_STRESS))
    breakeven = breakeven_multiple(lambda m: measure(book, costs(m, m))["sharpe"])

    say("without the top coins")
    top = by_coin.head(TOP_COINS)
    rest = signal[~signal.index.get_level_values("symbol").isin(top.index)]
    without_top = measure(rule_book(rest, panel, window))

    say("bootstrap and benchmarks")
    bootstrap = bootstrap_sharpe(returns, bpy)
    passive = {name: summarize(r, bpy, n_trials, window) for name, r in benchmarks(
        panel, cfg.cost, panel.times[window], rebalance=REBALANCE,
        margin=cfg.margin).items()}

    gains = years["total_return"] if len(years) else pd.Series(dtype="float64")
    verdict, conditions = decide(Evidence(
        liquidated=primary["liquidated"] is not None,
        sharpe=primary["sharpe"],
        # skipna=False: a cell that could not be measured must not pass.
        grid_median=float(grid["sharpe"].median(skipna=False)),
        deflated_sharpe=primary["deflated_sharpe"],
        bootstrap_p5=bootstrap["p5"],
        phase_median=float(phases["sharpe"].median(skipna=False)),
        phases_positive=int((phases["sharpe"] > 0).sum()),
        doubled_cost_sharpe=doubled["sharpe"],
        without_top_sharpe=without_top["sharpe"],
        years_positive=int((gains > 0).sum()),
        years_losing=int((gains < 0).sum()),
    ))
    return dict(
        params=dict(spec.primary), top_k=TOP_K, rebalance=REBALANCE,
        window=window, positions=book, primary=primary, sources=sources,
        by_coin=by_coin, market=exposure, grid=grid, phases=phases, years=years,
        doubled_costs=doubled, breakeven_multiple=breakeven, top_coins=top,
        without_top=without_top, bootstrap=bootstrap, benchmarks=passive,
        tie_share=ties, n_rebalances=rebalances, verdict=verdict,
        conditions=conditions)
