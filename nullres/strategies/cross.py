"""Rule-based cross-sectional signals, no model: momentum, funding carry,
relative strength against BTC and short-term reversal.

Each rule turns bars and settled funding into a score per (ts, symbol);
`crosssec.panel_positions` buys the highest scores and shorts the lowest.

The definitions, primary parameters and grids below were fixed on 2026-12-27,
each before its own result was seen. Changing them after looking at performance
turns a test into a search. momentum and carry came first, with nothing known;
relative_strength and reversal were written down after those two had been run,
so whoever chose them already knew how the same coins and years treated momentum.

carry_staggered was designed on 2026-12-27 AFTER seeing carry's results on the
same coins and years, namely their spread over rebalance days and their
dependence on three coins. What it shows up to 2025 is therefore not independent
evidence. Only later data can test it.

momentum: log(close[t-skip] / close[t-skip-lookback]).
    Hypothesis: the coins that outperformed over the last weeks keep doing so,
    because attention and flows arrive gradually. The skipped day keeps
    short-term reversal out of the signal. Why it might fail: the trade is
    crowded and crash-prone. Past winners are where the leverage sits, so they
    can fall together while beaten-down shorts squeeze, and in crypto the
    horizon over which trends persist is short and unstable.

carry: -(settled funding over the window / days in it).
    Hypothesis: funding is what the crowded side pays to stay in. Buying low or
    negative funding and shorting high funding collects the difference, and
    avoids the positions most exposed to a flush. Why it might fail: high
    funding often accompanies a strong trend, so the short leg can be run over
    by far more than the funding it collects, and very negative funding can
    mean a coin that is falling for good reason.

carry_staggered: the score, primary and grid of carry, held as another book.
    Seven weekly books one day apart are averaged, so that no single rebalance
    day decides, and no coin may weigh more than MAX_WEIGHT, so that no few
    coins do. `rulebattery.rule_book` builds it. Hypothesis: carry's. Why it
    might fail: carry's reasons, and the cap leaves money in cash.

relative_strength: momentum of what BTC does not explain, per unit of noise.
    With per-bar log returns r (coin) and b (BTCUSDT), beta is the OLS slope,
    with intercept, of r on b over the `beta_days` ending at the close of t.
    residual = r - beta * b with that one beta; the intercept stays in, being
    the drift that is measured. The score is the sum of the residuals in
    [t-skip-lookback, t-skip] over (their standard deviation * sqrt(bars)).
    BTCUSDT is not scored, and it must be in the closes.
    Hypothesis: a trend that belongs to the coin persists better than one it
    borrowed from BTC, and dividing by the noise stops the wildest coins from
    filling both ends of the ranking. Why it might fail: it is still momentum,
    with the same crowding and crash risk. Beta is estimated with error and
    moves between regimes, so some of BTC's move stays in the "residual", and
    one factor leaves out whatever else the altcoins share.

reversal: -(log(close[t] / close[t-lookback])) over (the standard deviation of
    the bar log returns of the last `vol_days` * sqrt(bars in lookback)).
    Hypothesis: a fast fall is partly forced selling and thin books, so recent
    losers bounce relative to recent winners. No demeaning: the dollar-neutral
    book already removes the move the whole market shares. Why it might fail:
    the ranking changes within days, so turnover and costs are high, and the
    losers may be dying coins that keep falling instead of bouncing.

A score at bar t uses only what was known at the close of t; the fill is at the
open of t+1. Bars are indexed by OPEN time, so that close is t + interval.
Inputs must follow `load_panel`: a bar in which nothing traded is NaN, never a
repeated or filled price.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from nullres.errors import ConfigError


def _bar_step(interval: str) -> pd.Timedelta:
    # pandas wants "min" for minutes and has deprecated the lowercase "d".
    unit = {"m": "min", "d": "D"}.get(interval[-1], interval[-1])
    return pd.Timedelta(interval[:-1] + unit)


def _to_bars(days: float, step: pd.Timedelta, name: str, minimum: int = 1) -> int:
    span = pd.Timedelta(days=days)
    if span % step != pd.Timedelta(0) or span // step < minimum:
        raise ConfigError(
            f"{name}={days} days is not a whole number (>= {minimum}) of {step} bars"
        )
    return span // step


def _regular_grid(closes: pd.DataFrame, step: pd.Timedelta) -> pd.DataFrame:
    """Reindex to every bar, so that counting rows is counting time.

    A bar missing for all symbols at once leaves no row in a panel, and a shift
    by rows would then silently reach further back than asked.
    """
    if not len(closes):
        return closes
    times = closes.index
    if ((times - times[0]) % step != pd.Timedelta(0)).any():
        raise ConfigError(f"bar times are not aligned to a {step} grid")
    return closes.reindex(pd.date_range(times.min(), times.max(), freq=step))


# A variance this far below the squares it was computed from is rounding noise.
_ZERO_VARIANCE = 1e-10


def _finish(score: pd.DataFrame, closes: pd.DataFrame,
            tradable: pd.DataFrame) -> pd.Series:
    """Back to the caller's bars, NaN where not tradable, stacked (ts, symbol)."""
    allowed = tradable.reindex(index=closes.index, columns=closes.columns,
                               fill_value=False).astype(bool)
    out = score.reindex(closes.index).where(allowed).stack(future_stack=True)
    out.index.names = ["ts", "symbol"]
    return out


def momentum(closes: pd.DataFrame, funding: dict[str, pd.DataFrame] | None,
             tradable: pd.DataFrame, interval: str,
             lookback_days: float = 30, skip_days: float = 1) -> pd.Series:
    """Past log return, ending `skip_days` ago. `funding` is unused.

    Only the two endpoint closes are read; if either bar is missing the score is
    NaN rather than borrowed from a neighbour.
    """
    step = _bar_step(interval)
    lookback = _to_bars(lookback_days, step, "lookback_days")
    skip = _to_bars(skip_days, step, "skip_days", minimum=0)
    log_close = np.log(_regular_grid(closes, step))
    return _finish(log_close.shift(skip) - log_close.shift(skip + lookback),
                   closes, tradable)


def carry(closes: pd.DataFrame, funding: dict[str, pd.DataFrame] | None,
          tradable: pd.DataFrame, interval: str,
          window_days: float = 7) -> pd.Series:
    """Minus the funding settled per day in (close - window, close].

    Rates are summed, never averaged: a coin settling hourly pays eight times as
    often as one settling every 8h. NaN unless the coin has every bar of the
    window and at least one settlement in it.
    """
    step = _bar_step(interval)
    window = _to_bars(window_days, step, "window_days")
    grid = _regular_grid(closes, step)
    covered = grid.notna().astype(float).rolling(window).sum() == window
    bar_close = (grid.index + step).as_unit("ns")
    window_start = bar_close - pd.Timedelta(days=window_days)

    score = pd.DataFrame(np.nan, index=grid.index, columns=grid.columns)
    for symbol in grid.columns:
        events = (funding or {}).get(symbol)
        if events is None or not len(events):
            continue
        rates = events["funding_rate"].dropna().sort_index()
        # Stamps jitter by a few ms; a settlement on the close is known at it.
        settled = pd.DatetimeIndex(rates.index).round("s").as_unit("ns")
        total = np.concatenate([[0.0], np.cumsum(rates.to_numpy(dtype=float))])
        last = settled.searchsorted(bar_close, side="right")
        first = settled.searchsorted(window_start, side="right")
        # Rates have 8 decimals. Rounding removes cumsum noise, which would
        # otherwise order coins with identical funding by their older history.
        paid = np.round(total[last] - total[first], 10)
        score[symbol] = np.where(last > first, -paid / window_days, np.nan)

    return _finish(score.where(covered), closes, tradable)


def relative_strength(closes: pd.DataFrame,
                      funding: dict[str, pd.DataFrame] | None,
                      tradable: pd.DataFrame, interval: str,
                      lookback_days: float = 30, skip_days: float = 1,
                      beta_days: float = 60) -> pd.Series:
    """Momentum of the return BTC does not explain, over its own noise.

    Hypothesis: a trend that is the coin's own persists. It may fail like any
    momentum (crowding, crashes), and beta is only an estimate. `funding` is
    unused.

    NaN if the coin or BTC misses a bar of the beta window or of the skipped-back
    lookback window, and where the residuals have no variance. BTC itself is
    never scored.
    """
    if "BTCUSDT" not in closes.columns:
        raise ConfigError("relative_strength needs BTCUSDT in the closes")
    step = _bar_step(interval)
    lookback = _to_bars(lookback_days, step, "lookback_days", minimum=2)
    skip = _to_bars(skip_days, step, "skip_days", minimum=0)
    beta_bars = _to_bars(beta_days, step, "beta_days", minimum=3)

    ret = np.log(_regular_grid(closes, step)).diff()
    btc = ret["BTCUSDT"]
    cross, square, btc_square = ret.mul(btc, axis=0), ret ** 2, btc ** 2

    # A rolling sum is NaN if any bar of its window is, so no pair is dropped.
    def total(x):
        return x.rolling(beta_bars).sum()

    sum_b, sum_bb = total(btc), total(btc_square)
    var_b = sum_bb - sum_b ** 2 / beta_bars
    cov = total(cross) - total(ret).mul(sum_b, axis=0) / beta_bars
    beta = cov.div(var_b.where(var_b > _ZERO_VARIANCE * sum_bb), axis=0)

    # Sums of the residuals r - beta*b, expanded so that each bar t applies its
    # own beta to a whole window without a loop.
    def window(x):
        return x.rolling(lookback).sum().shift(skip)

    explained_square = (beta ** 2).mul(window(btc_square), axis=0)
    residual = window(ret) - beta.mul(window(btc), axis=0)
    residual_square = (window(square) - 2 * beta * window(cross)
                       + explained_square)
    deviation = residual_square - residual ** 2 / lookback
    scale = window(square) + explained_square
    deviation = deviation.where(deviation > _ZERO_VARIANCE * scale)
    score = residual / np.sqrt(deviation / (lookback - 1) * lookback)
    score["BTCUSDT"] = np.nan
    return _finish(score, closes, tradable)


def reversal(closes: pd.DataFrame, funding: dict[str, pd.DataFrame] | None,
             tradable: pd.DataFrame, interval: str,
             lookback_days: float = 3, vol_days: float = 30) -> pd.Series:
    """Minus the recent log return, in units of the coin's usual noise.

    Hypothesis: short-term losers bounce relative to winners. It may fail
    because turnover is high and the losers may be dying. `funding` is unused.

    NaN unless the coin has every bar of the last `vol_days` and moved at all.
    """
    step = _bar_step(interval)
    lookback = _to_bars(lookback_days, step, "lookback_days")
    vol_bars = _to_bars(vol_days, step, "vol_days", minimum=2)
    log_close = np.log(_regular_grid(closes, step))
    ret = log_close.diff()
    # A rolling std keeps rounding residue from earlier large moves, so a flat
    # window is recognised by its spread instead, which is exact.
    window = ret.rolling(vol_bars)
    noise = window.std().where(window.max() - window.min() > _ZERO_VARIANCE)
    move = log_close - log_close.shift(lookback)
    return _finish(-move / (noise * np.sqrt(lookback)), closes, tradable)


# Largest weight of one coin in a capped book, as a share of equity. The same
# for every number of coins per side.
MAX_WEIGHT = 0.05


@dataclass(frozen=True)
class CrossRule:
    score: Callable[..., pd.Series]
    primary: dict[str, float]
    grid: tuple[dict[str, float], ...]
    # The shape of the book. The defaults are one weekly book without a cap.
    tranches: int = 1                    # weekly books, evenly apart, averaged
    max_weight: float | None = None


CROSS_RULES: dict[str, CrossRule] = {
    "momentum": CrossRule(
        momentum,
        primary={"lookback_days": 30, "skip_days": 1},
        grid=tuple({"lookback_days": d, "skip_days": 1} for d in (14, 30, 60)),
    ),
    "carry": CrossRule(
        carry,
        primary={"window_days": 7},
        grid=tuple({"window_days": d} for d in (3, 7, 21)),
    ),
    "carry_staggered": CrossRule(
        carry,
        primary={"window_days": 7},
        grid=tuple({"window_days": d} for d in (3, 7, 21)),
        tranches=7,
        max_weight=MAX_WEIGHT,
    ),
    "relative_strength": CrossRule(
        relative_strength,
        primary={"lookback_days": 30, "skip_days": 1, "beta_days": 60},
        grid=tuple({"lookback_days": d, "skip_days": 1, "beta_days": 60}
                   for d in (14, 30, 60)),
    ),
    "reversal": CrossRule(
        reversal,
        primary={"lookback_days": 3, "vol_days": 30},
        grid=tuple({"lookback_days": d, "vol_days": 30} for d in (1, 3, 7)),
    ),
}


def cross_scores(name: str, closes: pd.DataFrame,
                 funding: dict[str, pd.DataFrame] | None,
                 tradable: pd.DataFrame, interval: str,
                 params: dict | None = None) -> pd.Series:
    """Score Series for a registered rule, ready for `panel_positions`.

    Args:
        closes: ts x symbol prices (not logs), indexed by bar open time.
        funding: symbol -> `load_funding` frame, indexed by settlement time.
        tradable: ts x symbol bool, decided at the close of t.
        interval: bar interval, e.g. "4h".
        params: replaces the primary parameters, for running the grid.
    """
    if name not in CROSS_RULES:
        raise ConfigError(f"unknown rule {name!r}; choose from {sorted(CROSS_RULES)}")
    rule = CROSS_RULES[name]
    return rule.score(closes, funding, tradable, interval,
                      **(rule.primary if params is None else params))
