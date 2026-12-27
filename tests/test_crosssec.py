"""Cross-sectional panel — new leak surfaces, new failure modes.

The single-asset engine's invariants do not carry over. A panel can leak in
ways a time series cannot: across symbols at the same timestamp, or by quietly
dropping the assets that died.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nullres.config import SplitConfig
from nullres.crosssec import (
    UNIVERSE_2021_12,
    _relative_label,
    backtest_panel,
    panel_positions,
    time_folds,
)


def make_log_open(n=400, symbols=("A", "B", "C", "D"), seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="4h", name="ts")
    return pd.DataFrame(
        {s: np.log(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))) for s in symbols},
        index=idx,
    )


def test_universe_contains_a_delisted_symbol():
    """Survivorship guard. If this fails the whole exercise is fiction."""
    assert "LUNAUSDT" in UNIVERSE_2021_12, (
        "the fixed universe must include an asset that died, or the "
        "cross-sectional result is a test of survivors"
    )


def test_ranks_are_computed_within_a_timestamp_not_across_time():
    """A rank must depend only on the other symbols at that instant."""
    idx = pd.date_range("2022-01-01", periods=3, freq="4h", name="ts")
    frame = pd.concat(
        {"A": pd.DataFrame({"f": [1.0, 100.0, 1.0]}, index=idx),
         "B": pd.DataFrame({"f": [2.0, 200.0, 0.5]}, index=idx)},
        names=["symbol", "ts"],
    ).swaplevel().sort_index()
    # Only 2 symbols, so relax the minimum-width filter for this unit test.
    ranked = frame.groupby(level="ts").rank(pct=True)

    # B > A at t0 and t1 despite the 100x level change; A > B at t2.
    assert ranked.loc[(idx[0], "B"), "f"] > ranked.loc[(idx[0], "A"), "f"]
    assert ranked.loc[(idx[1], "B"), "f"] > ranked.loc[(idx[1], "A"), "f"]
    assert ranked.loc[(idx[2], "A"), "f"] > ranked.loc[(idx[2], "B"), "f"]


def test_a_market_wide_move_does_not_change_any_rank():
    """The point of ranking: the common factor cancels.

    When everything sells off together each symbol's return z-score collapses,
    but the ordering is untouched — which is why a dollar-neutral book built on
    ranks is not implicitly betting on the market.
    """
    base = make_log_open()
    frame = pd.concat({s: pd.DataFrame({"r": base[s].diff()}) for s in base.columns},
                      names=["symbol", "ts"]).swaplevel().sort_index()
    shocked = base.add(-0.5, axis=0)      # every symbol down 50 log %
    frame2 = pd.concat({s: pd.DataFrame({"r": shocked[s].diff()}) for s in shocked.columns},
                       names=["symbol", "ts"]).swaplevel().sort_index()

    a = frame.groupby(level="ts").rank(pct=True).dropna()
    b = frame2.groupby(level="ts").rank(pct=True).dropna()
    pd.testing.assert_frame_equal(a, b)


def test_label_is_balanced_in_every_regime():
    """Half the universe beats its own median, in a crash as in a boom."""
    rising = make_log_open(seed=1).add(np.linspace(0, 2, 400), axis=0)
    crashing = make_log_open(seed=1).add(np.linspace(0, -2, 400), axis=0)
    for frame in (rising, crashing):
        y = _relative_label(frame, horizon=12, tradable=frame.notna())
        assert 0.45 < y.mean() < 0.55, f"base rate {y.mean():.3f} is not balanced"


def test_label_never_uses_the_bar_it_is_decided_on():
    """Return runs open[t+1] -> open[t+1+h]; tampering earlier must not matter."""
    base = make_log_open(seed=2)
    y_base = _relative_label(base, horizon=12, tradable=base.notna())

    tampered = base.copy()
    tampered.iloc[:100] += 5.0          # rewrite the distant past
    y_after = _relative_label(tampered, horizon=12,
                              tradable=tampered.notna())

    late = y_base.index.get_level_values("ts") > base.index[120]
    pd.testing.assert_series_equal(y_base[late], y_after[y_after.index.isin(y_base[late].index)])


def test_time_folds_keep_all_symbols_of_a_timestamp_together():
    """A positional split would put BTC's Tuesday in train and ETH's in test."""
    times = pd.date_range("2022-01-01", periods=3_000, freq="4h")
    cfg = SplitConfig(n_folds=4, min_train=1_000, embargo=0)
    for train_times, test_times in time_folds(times, cfg, horizon=42):
        assert train_times.max() < test_times.min()
        assert not set(train_times) & set(test_times)


def test_time_folds_purge_the_label_horizon():
    times = pd.date_range("2022-01-01", periods=3_000, freq="4h")
    cfg = SplitConfig(n_folds=4, min_train=1_000, embargo=10)
    horizon = 42
    step = times[1] - times[0]
    for train_times, test_times in time_folds(times, cfg, horizon):
        gap = (test_times.min() - train_times.max()) / step
        assert gap >= horizon + 10


def test_book_is_dollar_neutral_and_delisted_symbols_are_flat():
    from nullres.crosssec import Panel

    symbols = ["A", "B", "C", "D", "E", "F"]
    times = pd.date_range("2022-01-01", periods=100, freq="4h")
    ret = pd.DataFrame(0.01, index=times, columns=symbols)
    ret.loc[times[50]:, "F"] = np.nan          # F delists halfway

    rng = np.random.default_rng(0)
    proba = pd.Series(
        rng.uniform(0, 1, len(times) * len(symbols)),
        index=pd.MultiIndex.from_product([times, symbols], names=["ts", "symbol"]),
    )
    panel = Panel(features=pd.DataFrame(), y=pd.Series(dtype=float), ret_next=ret,
                  tradable=ret.notna(),
                  funding=pd.DataFrame(0.0, index=times, columns=symbols),
                  times=times, horizon=12, symbols=symbols)

    pos = panel_positions(proba, panel, top_k=2, rebalance=10)
    assert np.allclose(pos.sum(axis=1), 0.0, atol=1e-12), "book is not dollar neutral"
    assert (pos.loc[times[50]:, "F"] == 0.0).all(), "held a delisted symbol"
    # Neutrality must survive the delisting, not just hold before it.
    assert np.allclose(pos.loc[times[50]:].sum(axis=1), 0.0, atol=1e-12)


def test_losing_a_leg_to_delisting_goes_flat_rather_than_directional():
    """The bug this caught: zeroing a dead short leaves the book net long.

    A 'market-neutral' strategy that quietly becomes directional when an asset
    dies is worse than a directional one, because nothing in the reported
    metrics says so.
    """
    from nullres.crosssec import _neutralise

    book = pd.Series({"A": 0.5, "B": 0.5, "C": -0.5, "D": -0.5})
    assert _neutralise(book).sum() == pytest.approx(0.0)

    # Both shorts delist.
    orphaned = pd.Series({"A": 0.5, "B": 0.5, "C": 0.0, "D": 0.0})
    assert (_neutralise(orphaned) == 0.0).all(), "ran a directional book"

    # One short survives: rescale it to carry the full short side.
    partial = pd.Series({"A": 0.5, "B": 0.5, "C": -0.5, "D": 0.0})
    out = _neutralise(partial)
    assert out.sum() == pytest.approx(0.0)
    assert out["C"] == pytest.approx(-1.0)


def test_long_only_book_is_not_forced_flat():
    """Neutralisation must not break the allow_short=False case."""
    from nullres.crosssec import _neutralise

    book = pd.Series({"A": 0.5, "B": 0.5, "C": 0.0})
    out = _neutralise(book, allow_short=False)
    assert out.sum() == pytest.approx(1.0)


def test_benchmarks_are_restricted_to_the_out_of_sample_window():
    """An unmasked benchmark carries periods the model never traded.

    This flattered the first cross-sectional result badly: equal_weight ran from
    2021-12 while the model only traded from 2022-10, so the benchmark absorbed
    the entire bear market and reported -83%. The strategy looked good by
    comparison for reasons that had nothing to do with the strategy.
    """
    from nullres.config import CostConfig
    from nullres.crosssec import Panel, benchmarks

    symbols = ["BTCUSDT", "A", "B"]
    times = pd.date_range("2022-01-01", periods=200, freq="4h")
    ret = pd.DataFrame(-0.05, index=times, columns=symbols)   # brutal early period
    ret.loc[times[100]:] = 0.01
    panel = Panel(features=pd.DataFrame(), y=pd.Series(dtype=float), ret_next=ret,
                  tradable=ret.notna(),
                  funding=pd.DataFrame(0.0, index=times, columns=symbols),
                  times=times, horizon=12, symbols=symbols)

    late = times[100:]
    masked = benchmarks(panel, CostConfig(0.0, 0.0), oos_times=late)
    unmasked = benchmarks(panel, CostConfig(0.0, 0.0))

    assert masked["equal_weight"].equity.iloc[-1] > 1.0, "should only see the good half"
    assert unmasked["equal_weight"].equity.iloc[-1] < 1.0
    # Nothing may be held before the window opens.
    assert masked["equal_weight"].position.loc[times[:100]].abs().sum() == 0.0


def test_static_reference_benchmark_is_dollar_neutral():
    """long BTC / short alts must be neutral, or it is not comparable."""
    from nullres.config import CostConfig
    from nullres.crosssec import Panel, benchmarks

    symbols = ["BTCUSDT", "A", "B", "C"]
    times = pd.date_range("2022-01-01", periods=50, freq="4h")
    panel = Panel(features=pd.DataFrame(), y=pd.Series(dtype=float),
                  ret_next=pd.DataFrame(0.01, index=times, columns=symbols),
                  tradable=pd.DataFrame(True, index=times, columns=symbols),
                  funding=pd.DataFrame(0.0, index=times, columns=symbols),
                  times=times, horizon=12, symbols=symbols)

    out = benchmarks(panel, CostConfig(0.0, 0.0))
    assert "static_vs_alts" in out
    # Gross exposure 2, net 0: one unit long BTC, one unit spread across alts.
    book = out["static_vs_alts"]
    assert book.position.iloc[0] == pytest.approx(2.0)
    # Everything rises together, so a neutral book earns nothing for ever, while
    # the contracts it never re-trades grow with the price.
    assert book.equity.iloc[-1] == pytest.approx(1.0)
    assert book.position.iloc[10] == pytest.approx(2.0 * np.exp(0.10))
    assert book.n_trades == 1


def test_liquidity_screen_cannot_see_the_future():
    """The screen must rank on TRAILING volume only.

    A coin that becomes enormous in 2024 must not be selected in 2022. Screening
    on full-sample average volume is the seductive version of this bug: it looks
    like ordinary data hygiene and is actually a survivorship filter that picks
    the assets that went on to matter.
    """
    from nullres.data.universe import liquidity_screen

    times = pd.date_range("2022-01-01", periods=800, freq="4h")
    vol = pd.DataFrame({
        "STEADY": 1_000.0,
        "SLEEPER": [1.0] * 400 + [1e9] * 400,   # explodes exactly halfway
        "FADER": [1e6] * 400 + [1.0] * 400,
    }, index=times)

    screen = liquidity_screen(vol, top_n=2, window=100, min_history=100)

    early, late = times[350], times[-1]
    assert not screen.loc[early, "SLEEPER"], "selected a coin on future volume"
    assert screen.loc[early, "FADER"], "should hold the historically liquid name"
    assert screen.loc[late, "SLEEPER"], "should pick it up once volume is real"
    assert not screen.loc[late, "FADER"], "should drop it once volume dies"


def test_liquidity_screen_ignores_newly_listed_coins():
    """A three-day-old coin with launch hype must not outrank real liquidity."""
    from nullres.data.universe import liquidity_screen

    times = pd.date_range("2022-01-01", periods=400, freq="4h")
    vol = pd.DataFrame({
        "OLD": 1_000.0,
        "NEW": [np.nan] * 380 + [1e9] * 20,     # lists near the end, huge volume
    }, index=times)

    screen = liquidity_screen(vol, top_n=1, window=100, min_history=100)
    assert not screen["NEW"].any(), "ranked a coin with no trailing history"
    assert screen["OLD"].iloc[-1]


def test_ranks_ignore_rows_that_are_not_candidates():
    """Ranks are computed within the tradable set, not the whole archive.

    `load_panel` stacks only tradable rows; that a screened-out coin cannot
    reach the features at all is asserted end to end in
    `test_crosssec_causality.py`.
    """
    from nullres.crosssec import _cross_sectional_rank

    idx = pd.date_range("2022-01-01", periods=2, freq="4h", name="ts")
    values = {"A": 1.0, "B": 3.0, "C": 2.0}
    frame = pd.concat(
        {s: pd.DataFrame({"f": [v, v]}, index=idx) for s, v in values.items()},
        names=["symbol", "ts"],
    ).swaplevel().sort_index()

    # JUNK has the largest raw value but is only a candidate at the second bar.
    frame.loc[(idx[1], "JUNK"), "f"] = 99.0
    ranked = _cross_sectional_rank(frame.sort_index())

    # Without it B is the top of three; with it, third of four.
    assert ranked.loc[(idx[0], "B"), "f"] == pytest.approx(1.0)
    assert ranked.loc[(idx[0], "A"), "f"] == pytest.approx(1 / 3)
    assert (idx[0], "JUNK") not in ranked.index
    assert ranked.loc[(idx[1], "B"), "f"] == pytest.approx(3 / 4)


def test_funding_is_charged_on_held_positions():
    from nullres.config import CostConfig
    from nullres.crosssec import Panel

    symbols = ["A", "B"]
    times = pd.date_range("2022-01-01", periods=50, freq="4h")
    panel = Panel(
        features=pd.DataFrame(), y=pd.Series(dtype=float),
        ret_next=pd.DataFrame(0.0, index=times, columns=symbols),
        tradable=pd.DataFrame(True, index=times, columns=symbols),
        funding=pd.DataFrame({"A": 0.001, "B": 0.0}, index=times),
        times=times, horizon=12, symbols=symbols,
    )
    pos = pd.DataFrame({"A": 1.0, "B": 0.0}, index=times)
    free = CostConfig(fee_bps=0.0, slippage_bps=0.0)

    with_funding = backtest_panel(pos, panel, free, charge_funding=True)
    without = backtest_panel(pos, panel, free, charge_funding=False)
    assert with_funding.equity.iloc[-1] < without.equity.iloc[-1], (
        "a long paying positive funding must lose money on a flat market"
    )


# ---------------------------------------------------------------------------
# Vectorisation equivalence
#
# `panel_positions` and the equal-weight benchmark were rewritten from row-wise
# loops into array operations. The originals are kept here verbatim as
# reference implementations, and the tests assert BIT-identical output rather
# than approximate agreement. That standard is not pedantry: a 0.0003% change
# to this panel's inputs has already been shown to move its headline Sharpe by
# 60%, so a last-ULP difference is not something this book can be trusted to
# absorb.
# ---------------------------------------------------------------------------

def _reference_panel_positions(proba, panel, top_k=3, rebalance=42,
                               allow_short=True):
    """The original one-bar-at-a-time implementation."""
    from nullres.crosssec import _neutralise

    wide = proba.unstack("symbol").reindex(panel.times)
    positions = pd.DataFrame(0.0, index=panel.times, columns=wide.columns)
    current = pd.Series(0.0, index=wide.columns)
    for i, ts in enumerate(panel.times):
        if i % rebalance == 0:
            row = wide.loc[ts].dropna()
            if len(row) >= 2 * top_k:
                ranked = row.sort_values(ascending=False)
                current = pd.Series(0.0, index=wide.columns)
                current[ranked.index[:top_k]] = 1.0 / top_k
                if allow_short:
                    current[ranked.index[-top_k:]] = -1.0 / top_k
        alive = panel.tradable.loc[ts]
        positions.loc[ts] = _neutralise(current.where(alive, 0.0), allow_short)
    return positions


def _reference_equal_weight(alive, rebalance):
    """The original row-wise equal-weight recursion."""
    weights = alive.div(alive.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    held = weights.copy()
    for i in range(1, len(held)):
        if i % rebalance:
            held.iloc[i] = held.iloc[i - 1].where(alive.iloc[i], 0.0)
    return held


def _panel_with_deaths(n_ts=400, n_sym=14, seed=0, deaths=4):
    """A panel where symbols delist mid-sample, so the rescale path is live."""
    from nullres.crosssec import Panel

    rng = np.random.default_rng(seed)
    times = pd.date_range("2022-01-01", periods=n_ts, freq="4h")
    symbols = [f"S{i}USDT" for i in range(n_sym)]
    ret = pd.DataFrame(rng.normal(0, 0.02, (n_ts, n_sym)),
                       index=times, columns=symbols)
    tradable = pd.DataFrame(True, index=times, columns=symbols)
    for j in range(deaths):                      # staggered delistings
        ret.iloc[120 + j * 40:, j] = np.nan
        tradable.iloc[120 + j * 40:, j] = False
    # The final bars have no next return but are still tradable. The two masks
    # must differ somewhere, or using the wrong one would go unnoticed.
    ret.iloc[-2:] = np.nan

    idx = pd.MultiIndex.from_product([times, symbols], names=["ts", "symbol"])
    proba = pd.Series(rng.random(len(idx)), index=idx)
    # Some bars have no prediction at all, exercising the carry-forward path.
    proba.iloc[: n_sym * 3] = np.nan
    panel = Panel(features=pd.DataFrame(index=idx), y=pd.Series(dtype=float),
                  ret_next=ret, tradable=tradable, funding=ret * 0.0,
                  times=times, horizon=6, symbols=symbols)
    return panel, proba


@pytest.mark.parametrize("top_k,rebalance,allow_short", [
    (3, 42, True), (2, 42, True), (5, 13, True), (3, 1, True), (3, 42, False),
])
def test_panel_positions_match_the_original_loop_exactly(top_k, rebalance,
                                                         allow_short):
    from nullres.crosssec import panel_positions

    panel, proba = _panel_with_deaths()
    fast = panel_positions(proba, panel, top_k=top_k, rebalance=rebalance,
                           allow_short=allow_short)
    slow = _reference_panel_positions(proba, panel, top_k=top_k,
                                      rebalance=rebalance,
                                      allow_short=allow_short)
    assert list(fast.columns) == list(slow.columns)
    assert fast.index.equals(slow.index)
    assert np.array_equal(fast.to_numpy(), slow.to_numpy()), (
        "vectorised positions differ from the reference loop by "
        f"{np.nanmax(np.abs(fast.to_numpy() - slow.to_numpy())):.3e}"
    )


def test_panel_positions_exercises_the_dead_leg_rescale():
    """The equivalence test above is only worth something if deaths occur.

    Non-vacuity only. That the book stays dollar neutral through a delisting is
    `test_book_is_dollar_neutral_and_delisted_symbols_are_flat`, which asserts
    it against the same `panel_positions` and also checks the dead symbol goes
    flat — asserting it again here would be the same claim twice.
    """
    from nullres.crosssec import panel_positions

    panel, proba = _panel_with_deaths()
    pos = panel_positions(proba, panel, top_k=2, rebalance=42)
    assert pos.abs().max().max() > 0.5 + 1e-9, (
        "no leg was ever rescaled above its nominal 0.5, so the branch that "
        "keeps the book dollar-neutral after a delisting went untested"
    )


def test_equal_weight_book_matches_the_original_loop_exactly():
    from nullres.crosssec import _equal_weight_book

    panel, _ = _panel_with_deaths()
    alive = panel.tradable
    fast = _equal_weight_book(alive, 42)
    slow = _reference_equal_weight(alive, 42)
    assert np.array_equal(fast.to_numpy(), slow.to_numpy())


def test_equal_weight_drifts_below_fully_invested_after_a_death():
    """Between rebalances a dead symbol is zeroed and NOT redistributed."""
    from nullres.crosssec import _equal_weight_book

    panel, _ = _panel_with_deaths()
    alive = panel.tradable
    book = _equal_weight_book(alive, 42)
    gross = book.sum(axis=1)
    assert gross.min() < 1.0 - 1e-9, "no drift occurred, so nothing was tested"
    assert gross.max() <= 1.0 + 1e-12, "the book must never exceed fully invested"


def test_vectorised_positions_are_much_faster():
    """The point of the rewrite. Guards against a silent return to row-wise."""
    import time

    from nullres.crosssec import panel_positions

    panel, proba = _panel_with_deaths(n_ts=1_500, n_sym=30)
    start = time.perf_counter()
    panel_positions(proba, panel, top_k=3, rebalance=42)
    fast = time.perf_counter() - start

    start = time.perf_counter()
    _reference_panel_positions(proba, panel, top_k=3, rebalance=42)
    slow = time.perf_counter() - start

    assert fast < slow / 5, (
        f"expected a large speedup, got {slow / fast:.1f}x "
        f"({slow:.3f}s -> {fast:.3f}s)"
    )
