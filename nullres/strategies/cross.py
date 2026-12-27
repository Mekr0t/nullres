"""Rule-based cross-sectional signals: momentum and funding carry, no model.

Each rule turns bars and settled funding into a score per (ts, symbol);
`crosssec.panel_positions` buys the highest scores and shorts the lowest.

The definitions, primary parameters and grids below were fixed on 2026-12-27,
before anyone had seen a result. Changing them after looking at performance
turns a test into a search.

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


@dataclass(frozen=True)
class CrossRule:
    score: Callable[..., pd.Series]
    primary: dict[str, float]
    grid: tuple[dict[str, float], ...]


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
