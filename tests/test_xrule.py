"""`nullres xrule`: the rule book, the battery around it and the verdict.

Synthetic data only. The definitions are pre-registered, so nothing here may
say how a rule does on a real market.
"""

from __future__ import annotations

import json
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import nullres.crosssec as C
from nullres import api, report
from nullres import rulebattery as B
from nullres.backtest.metrics import summarize
from nullres.cli import main
from nullres.config import (
    CostConfig, DataConfig, LabelConfig, RunConfig, SplitConfig, load_config,
)
from nullres.crosssec import Panel, backtest_panel, load_rule_panel, panel_positions
from nullres.errors import ConfigError, DataUnavailableError, InsufficientDataError
from nullres.runlog import count_trials, find_similar, load_runs
from nullres.strategies.cross import CROSS_RULES, cross_scores
from tests import test_crosssec_causality as ml

CONFIG = Path(__file__).resolve().parent.parent / "configs" / "xrule_4h.toml"
N = 3_100                                  # well into a second year
TIMES = pd.date_range("2022-01-01", periods=N, freq="4h", name="ts")
COINS = ["BTCUSDT"] + [f"C{j:02d}USDT" for j in range(35)]


def make_cfg() -> RunConfig:
    return RunConfig(
        name="xrule_test",
        data=DataConfig(interval="4h", start="2022-01", end="2023-03", funding=True),
        label=LabelConfig(horizon=42),
        split=SplitConfig(n_folds=4, min_train=500, embargo=42),
        cost=CostConfig(fee_bps=5.0, slippage_bps=3.0, impact_coef=1.0))


def world(drift: float = 0.0, seed: int = 0, times: pd.DatetimeIndex = TIMES):
    """(bars, funding) per coin. `drift` spreads the coins' trends per bar."""
    bars, funding = {}, {}
    n = len(times)
    settled = pd.date_range(times[0], times[-1], freq="8h")
    for j, coin in enumerate(COINS):
        rng = np.random.default_rng([seed, j])
        trend = drift * ((j * 7) % 36 / 17.5 - 1.0)
        close = 100 * np.exp(np.cumsum(rng.normal(trend, 0.008, n)))
        open_ = np.r_[100.0, close[:-1]]
        bars[coin] = pd.DataFrame({
            "open": open_, "high": np.maximum(open_, close) * 1.002,
            "low": np.minimum(open_, close) * 0.998, "close": close,
            "volume": 1e8 * 0.95 ** j * rng.uniform(0.9, 1.1, n) / close,
            "trades": 1_000.0}, index=times)
        # Half of the coins sit at the default rate, as real ones do.
        rate = 1e-4 if j % 2 else rng.normal(1e-4, 1e-4, len(settled)).round(8)
        funding[coin] = pd.DataFrame({"funding_rate": rate}, index=settled)
    return bars, funding


def stub(monkeypatch, bars, funding):
    monkeypatch.setattr(C, "load_binance", lambda symbol, *a, **k: bars.get(symbol))

    def auxiliary(cfg, verbose, bars):
        assert cfg.funding and not cfg.metrics, "open interest must never be asked for"
        return funding[cfg.symbol], None

    monkeypatch.setattr(C, "load_auxiliary", auxiliary)
    monkeypatch.setattr(api, "resolve_universe", lambda *a, **k: (COINS, False))


def load(monkeypatch, bars, funding) -> Panel:
    stub(monkeypatch, bars, funding)
    return load_rule_panel(make_cfg(), COINS, verbose=False, top_n=34)


@pytest.fixture(scope="module")
def walk():
    """A random walk with a tenth of the coins dying along the way."""
    bars, funding = world(seed=3)
    for j in (4, 9, 14):
        bars[COINS[j]] = bars[COINS[j]].iloc[:1_100 + 90 * j]
    with pytest.MonkeyPatch.context() as patch:
        return load(patch, bars, funding)


@pytest.fixture(scope="module")
def walk_battery(walk):
    return B.run_battery(walk, make_cfg(), "momentum", n_trials=9, verbose=False)


def signal(panel, rule="momentum", params=None):
    return cross_scores(rule, panel.closes, panel.settlements, panel.tradable,
                        "4h", params)


# ---------------------------------------------------------------------------
# The loader
# ---------------------------------------------------------------------------

def test_both_loaders_describe_the_same_market(monkeypatch):
    """The rule panel is the ML panel without the model's half."""
    bars = ml.rewrite_after(ml.make_bars(), 600)        # deaths, halts, demotions
    full = ml.load(monkeypatch, bars)
    monkeypatch.setattr(C, "build_features", lambda *a, **k: pytest.fail("built"))
    lean = load_rule_panel(ml.make_cfg(), ml.SYMBOLS, verbose=False, top_n=ml.TOP_N)

    for name in ("ret_next", "tradable", "funding", "adverse_up", "adverse_down",
                 "adv_usd", "sigma_day"):
        pd.testing.assert_frame_equal(getattr(full, name), getattr(lean, name),
                                      check_exact=True)
    assert full.times.equals(lean.times) and full.horizon == lean.horizon
    assert full.symbols == lean.symbols and full.delisted == lean.delisted
    assert full.closes is None and full.settlements is None

    dead = lean.closes["DDDUSDT"]                       # flat zero-volume bars
    assert dead.iloc[:601].notna().all() and dead.iloc[601:].isna().all()
    assert np.array_equal(lean.closes["CCCUSDT"], bars["CCCUSDT"]["close"])
    assert lean.settlements["CCCUSDT"].equals(ml.make_aux("CCCUSDT")[0])


def test_loading_reports_progress(monkeypatch):
    lines = []
    monkeypatch.setattr(C.log, "info", lambda text, *a: lines.append(text % a))
    stub(monkeypatch, *world())
    load_rule_panel(make_cfg(), COINS)
    assert "  bars   10/36" in lines and "  bars   36/36" in lines
    assert "  funding   36/36" in lines


def test_the_window_is_the_one_the_model_is_measured_on(monkeypatch):
    cfg = ml.make_cfg()
    panel = ml.load(monkeypatch, ml.make_bars())
    proba, _ = C.fit_predict_panel(panel, cfg, verbose=False)
    scored = proba.dropna().index.get_level_values("ts").unique().sort_values()
    window = B.oos_window(panel.times, cfg)
    assert window.index[window].equals(pd.DatetimeIndex(scored))


def test_the_shipped_config_gives_the_window_of_the_published_panel():
    ours, theirs = load_config(CONFIG), load_config(CONFIG.with_name("xsec_4h.toml"))
    assert ours.split == theirs.split and ours.margin == theirs.margin
    assert ours.label.horizon == theirs.label.horizon
    for key in ("interval", "start", "end", "funding"):
        assert getattr(ours.data, key) == getattr(theirs.data, key)
    assert not ours.data.metrics
    assert (ours.cost.impact_coef, ours.cost.capital_usd) == (1.0, 100_000.0)


# ---------------------------------------------------------------------------
# The book
# ---------------------------------------------------------------------------

def tiny(scores: dict, volume: dict, n=4):
    times = pd.date_range("2022-01-01", periods=n, freq="4h", name="ts")

    def frame(values):
        return pd.DataFrame([values] * n, index=times, dtype="float64")

    zeros = frame(dict.fromkeys(scores, 0.0))
    panel = Panel(features=pd.DataFrame(), y=pd.Series(dtype=float), ret_next=zeros,
                  tradable=zeros == 0, funding=zeros, times=times, horizon=1,
                  symbols=list(scores), adv_usd=frame(volume))
    series = frame(scores).stack()
    series.index.names = ["ts", "symbol"]
    return series, panel


def sides(book):
    row = book.iloc[0]
    return set(row.index[row > 0]), set(row.index[row < 0])


def test_ties_go_to_the_more_liquid_coin_on_both_sides():
    scores, panel = tiny(
        {"A": 3, "B": 2, "C": 2, "D": 1, "E": 0, "F": 0, "G": -1},
        {"A": 1, "B": 5, "C": 9, "D": 99, "E": 7, "F": 8, "G": 1})
    book = panel_positions(scores, panel, top_k=2, tie_break=panel.adv_usd)
    assert sides(book) == ({"A", "C"}, {"G", "F"})
    # Turn the volumes round and the other coin of each pair gets in.
    book = panel_positions(scores, panel, top_k=2, tie_break=-panel.adv_usd)
    assert sides(book) == ({"A", "B"}, {"G", "E"})


@pytest.mark.parametrize("n_coins", [4, 5, 9])
def test_a_tie_across_the_whole_book_never_puts_a_coin_on_both_sides(n_coins):
    names = [chr(65 + j) for j in range(n_coins)]
    scores, panel = tiny(dict.fromkeys(names, 0.5),
                         {s: 10.0 - j for j, s in enumerate(names)})
    book = panel_positions(scores, panel, top_k=2, tie_break=panel.adv_usd)
    assert sides(book) == ({"A", "B"}, {"C", "D"})
    assert np.allclose(book.sum(axis=1), 0) and np.allclose(book.abs().sum(axis=1), 2)
    # A coin without a volume estimate comes last, not first.
    panel.adv_usd["A"] = np.nan
    book = panel_positions(scores, panel, top_k=2, tie_break=panel.adv_usd)
    assert sides(book)[0] == {"B", "C"}


def test_without_ties_the_tie_rule_changes_nothing(walk):
    scores = signal(walk)
    plain = panel_positions(scores, walk, top_k=10)
    assert plain.to_numpy().any()
    pd.testing.assert_frame_equal(
        plain, panel_positions(scores, walk, top_k=10, tie_break=walk.adv_usd),
        check_exact=True)


@pytest.mark.parametrize("row, straddles", [
    ([5, 4, 3, 2, 1, 0], False),
    ([5, 4, 4, 2, 1, 0], True),                 # the long cut-off
    ([5, 4, 3, 1, 1, 0], True),                 # the short one
    ([5, 5, 3, 2, 0, 0], False),                # ties inside a side decide nothing
])
def test_tie_share_counts_ties_at_the_cut_off_only(row, straddles):
    names = list("ABCDEF")
    scores, panel = tiny(dict(zip(names, row)), dict.fromkeys(names, 1.0))
    window = pd.Series(True, index=panel.times)
    assert B.tie_share(scores, panel, window, top_k=2) == (float(straddles), 1)
    assert B.tie_share(scores, panel, ~window, top_k=2) == (0.0, 0)


@pytest.mark.parametrize("offset", B.PHASES)
def test_a_phase_moves_the_schedule_and_nothing_else(walk, offset):
    scores = signal(walk)
    window = B.oos_window(walk.times, make_cfg())
    book = B.rule_book(scores, walk, window, offset=offset)
    assert not book[~window].to_numpy().any()
    assert np.allclose(book[window].abs().sum(axis=1), 2.0)

    # On its rebalance bars the book is what a fresh ranking of that bar gives.
    wide = scores.unstack("symbol")
    for i in range(offset + 42 * 20, N - 200, 42 * 7):
        ranked = wide.iloc[i].dropna().sort_values()
        assert set(book.columns[book.iloc[i] > 0]) == set(ranked.index[-10:])
        assert set(book.columns[book.iloc[i] < 0]) == set(ranked.index[:10])

    # In between, a target changes only when a coin can no longer be held.
    changed = np.flatnonzero((book != book.shift()).any(axis=1) & window
                             & window.shift(fill_value=False))
    for i in changed[(changed - offset) % 42 != 0]:
        assert (walk.tradable.iloc[i] != walk.tradable.iloc[i - 1]).any()

    # The engine resets drifted holdings on the same bars.
    result = backtest_panel(book, walk, make_cfg().cost, rebalance=42, offset=offset)
    due = window & ((np.arange(N) - offset) % 42 == 0)
    assert (result.turnover[due] > 0).all()
    quiet = window & ~due & ~pd.Series(np.isin(np.arange(N), changed), TIMES)
    assert (result.turnover[quiet].iloc[1:] == 0).all()


def test_the_offset_leaves_the_default_book_alone(walk):
    scores = signal(walk)
    late = panel_positions(scores, walk, top_k=5, rebalance=42, offset=12)
    assert not late.iloc[:12].to_numpy().any()
    pd.testing.assert_frame_equal(
        panel_positions(scores, walk, top_k=5),
        panel_positions(scores, walk, top_k=5, offset=0), check_exact=True)


@pytest.mark.parametrize("rule", sorted(CROSS_RULES))
def test_no_position_depends_on_anything_after_it(monkeypatch, rule):
    """Prices, volumes, funding and deaths after T are rewritten, end to end."""
    cut = 1_511
    bars, funding = world(seed=5)
    after = np.arange(N) > cut
    other_bars, other_funding = {}, {}
    for j, coin in enumerate(COINS):
        rng = np.random.default_rng([77, j])
        b = other_bars[coin] = bars[coin].copy()
        shock = np.exp(np.cumsum(rng.normal(0, 0.05, after.sum())))
        for column in ("open", "high", "low", "close"):
            b.loc[after, column] *= shock
        b.loc[after, "volume"] *= rng.uniform(0.01, 100.0, after.sum())
        f = other_funding[coin] = funding[coin].copy()
        late = f.index > TIMES[cut + 1]          # the close of bar `cut` is known
        f.loc[late, "funding_rate"] = rng.normal(0, 1e-3, late.sum())
    # Not BTC: with another last bar the folds themselves would move.
    other_bars[COINS[3]] = other_bars[COINS[3]].iloc[:cut + 1]

    def books(b, f):
        panel = load(monkeypatch, b, f)
        window = B.oos_window(panel.times, make_cfg())
        for params in CROSS_RULES[rule].grid:
            scores = signal(panel, rule, params)
            for k in B.GRID_TOP_K:
                yield B.rule_book(scores, panel, window, top_k=k, **shape(rule))
        for offset in B.phase_offsets(CROSS_RULES[rule].tranches):
            yield B.rule_book(signal(panel, rule), panel, window, offset=offset,
                              **shape(rule))

    seen = 0
    for a, b in zip(books(bars, funding), books(other_bars, other_funding)):
        a, b = (x.reindex(columns=COINS, fill_value=0.0) for x in (a, b))
        assert np.array_equal(a.iloc[:cut + 1], b.iloc[:cut + 1])
        assert a.iloc[:cut + 1].to_numpy().any()
        assert not a.iloc[cut + 1:].equals(b.iloc[cut + 1:])    # it did bite
        seen += 1
    assert seen == 9 + len(B.phase_offsets(CROSS_RULES[rule].tranches))


# ---------------------------------------------------------------------------
# The staggered book
# ---------------------------------------------------------------------------

def shape(rule):
    spec = CROSS_RULES[rule]
    return {"tranches": spec.tranches, "max_weight": spec.max_weight}


def by_hand(scores, panel, window, top_k, offset):
    """The `carry_staggered` book, one coin and one bar at a time."""
    wide = scores.unstack("symbol").reindex(panel.times)
    coins = list(wide.columns)
    value, volume = wide.to_numpy(), panel.adv_usd[coins].to_numpy()
    alive = panel.tradable[coins].to_numpy()
    total = np.zeros(value.shape)
    for j in range(7):
        start, held = offset + 6 * j, {}
        for t in range(start, len(value)):
            if (t - start) % 42 == 0:
                ranked = [c for c in range(len(coins)) if not np.isnan(value[t, c])]
                if len(ranked) >= 2 * top_k:
                    liquid = np.nan_to_num(volume[t], nan=-np.inf)
                    longs = sorted(ranked, key=lambda c: (-value[t, c], -liquid[c]))
                    longs = longs[:top_k]
                    rest = [c for c in ranked if c not in longs]
                    shorts = sorted(rest, key=lambda c: (value[t, c], -liquid[c]))
                    held = {**dict.fromkeys(longs, 1), **dict.fromkeys(shorts[:top_k], -1)}
            sizes = {side: sum(1 for c, s in held.items() if s == side and alive[t, c])
                     for side in (1, -1)}
            if sizes[1] and sizes[-1]:
                for c, side in held.items():
                    if alive[t, c]:
                        total[t, c] += side / sizes[side] / 7
    out = np.zeros(value.shape)
    for t in np.flatnonzero(window.to_numpy()):
        row = [min(max(w, -0.05), 0.05) for w in total[t]]
        long = sum(w for w in row if w > 0)
        short = -sum(w for w in row if w < 0)
        if long > 0 and short > 0:
            smaller = min(long, short)
            out[t] = [w * smaller / (long if w > 0 else short) for w in row]
    return pd.DataFrame(out, index=panel.times, columns=coins), total


def test_the_registered_shapes():
    spec = CROSS_RULES["carry_staggered"]
    carry = CROSS_RULES["carry"]
    assert (spec.score, spec.primary, spec.grid) == (carry.score, carry.primary,
                                                     carry.grid)
    assert (spec.tranches, spec.max_weight) == (7, 0.05)
    for name in set(CROSS_RULES) - {"carry_staggered"}:
        assert shape(name) == {"tranches": 1, "max_weight": None}
    assert B.phase_offsets(1) == tuple(range(0, 42, 6))
    assert B.phase_offsets(7) == (0, 1, 2, 3, 4, 5)


@pytest.mark.parametrize("top_k, offset", [(5, 0), (10, 0), (10, 4), (15, 0)])
def test_the_staggered_book_by_hand(walk, top_k, offset):
    scores = signal(walk, "carry")
    window = B.oos_window(walk.times, make_cfg())
    book = B.rule_book(scores, walk, window, top_k=top_k, offset=offset,
                       **shape("carry_staggered"))
    expected, unclipped = by_hand(scores, walk, window, top_k, offset)
    np.testing.assert_allclose(book[expected.columns], expected, rtol=0, atol=1e-12)

    assert np.abs(unclipped[window.to_numpy()]).max() > 0.05 + 1e-3   # it binds
    assert book.abs().to_numpy().max() <= 0.05
    assert np.abs(book.sum(axis=1)).max() < 1e-12
    gross = book[window].abs().sum(axis=1)
    assert 0 < gross.min() and gross.max() <= 2 and gross.min() < 2 - 1e-3
    assert not book[~window].to_numpy().any()


def test_a_shift_of_six_bars_is_the_same_staggered_book(walk):
    scores = signal(walk, "carry")
    window = pd.Series(True, index=walk.times)
    a, b = (B.rule_book(scores, walk, window, offset=o, **shape("carry_staggered"))
            for o in (0, 6))
    # From bar 42 every tranche of both books has started.
    np.testing.assert_allclose(a.iloc[42:], b.iloc[42:], rtol=0, atol=1e-12)
    assert a.iloc[42:].to_numpy().any()


def test_a_book_with_an_empty_side_is_flat():
    book = pd.DataFrame({"A": [0.2, 0.1], "B": [0.0, -0.02], "C": [0.01, 0.0]})
    out = B._capped(book, 0.05)
    assert not out.iloc[0].any()
    np.testing.assert_allclose(out.iloc[1], [0.02, -0.02, 0.0])


@pytest.mark.parametrize("rule", sorted(set(CROSS_RULES) - {"carry_staggered"}))
def test_the_weekly_rules_keep_the_plain_book(walk, rule):
    scores = signal(walk, rule)
    window = B.oos_window(walk.times, make_cfg())
    plain = panel_positions(scores, walk, top_k=10, rebalance=42, offset=12,
                            tie_break=walk.adv_usd)
    plain.loc[~window.to_numpy()] = 0.0
    pd.testing.assert_frame_equal(
        B.rule_book(scores, walk, window, offset=12, **shape(rule)), plain,
        check_exact=True)


def test_the_staggered_battery(walk):
    cfg = make_cfg()
    out = B.run_battery(walk, cfg, "carry_staggered", n_trials=9, verbose=False)
    assert (out["tranches"], out["max_weight"], out["rebalance"]) == (7, 0.05, 42)
    assert len(out["grid"]) == 9 and out["phases"]["offset"].tolist() == [*range(6)]
    condition = next(c for c in out["conditions"] if c.name.startswith("phases"))
    assert condition.name == "phases with Sharpe > 0, of 6"
    assert condition.needs == ">= 5"
    # One account, reset to target every 6 bars.
    again = backtest_panel(out["positions"], walk, cfg.cost, rebalance=6)
    assert (summarize(again, 2_190, 9, out["window"])["sharpe"]
            == out["primary"]["sharpe"] == out["phases"]["sharpe"].iloc[0])
    # Ties are counted over the daily rankings.
    assert out["n_rebalances"] > 6 * int(out["window"].iloc[::42].sum())
    assert out["n_rebalances"] <= int(out["window"].iloc[::6].sum())


# ---------------------------------------------------------------------------
# The pieces of the battery
# ---------------------------------------------------------------------------

def test_the_sources_add_up_to_the_total_return(walk, walk_battery):
    sources, primary = walk_battery["sources"], walk_battery["primary"]
    assert primary["liquidated"] is None and sources["liquidation"] == 0.0
    assert sum(sources.values()) == pytest.approx(primary["total_return"], abs=1e-9)
    assert sources["trading_costs"] < 0
    before_costs = sources["price_long"] + sources["price_short"] + sources["funding"]
    assert walk_battery["by_coin"].sum() == pytest.approx(before_costs)


def test_the_sources_by_hand():
    """Two coins, one bar held, then out: every number on paper."""
    times = pd.date_range("2022-01-01", periods=3, freq="4h")
    ret = pd.DataFrame({"L": np.log([1.10, 1, 1]), "S": np.log([1.20, 1, 1])}, times)
    funding = pd.DataFrame({"L": [0.01, 0, 0], "S": [0.02, 0, 0]}, times)
    panel = Panel(features=pd.DataFrame(), y=pd.Series(dtype=float), ret_next=ret,
                  tradable=ret.notna(), funding=funding, times=times, horizon=1)
    book = pd.DataFrame({"L": [1.0, 0, 0], "S": [-1.0, 0, 0]}, times)
    result = backtest_panel(book, panel, CostConfig(fee_bps=100, slippage_bps=0),
                            detail=True)
    sources, by_coin = B.attribute(result, book)
    start = 0.98                                         # 2 x 1% on the way in
    assert sources["price_long"] == pytest.approx(0.10 * start)
    assert sources["price_short"] == pytest.approx(-0.20 * start)
    assert sources["funding"] == pytest.approx((-0.011 + 0.024) * start)
    assert sources["trading_costs"] == pytest.approx(-0.02 - 0.01 * 2.3 * start)
    assert by_coin["S"] == pytest.approx((-0.20 + 0.024) * start)


def test_a_liquidation_is_its_own_source():
    times = pd.date_range("2022-01-01", periods=6, freq="4h")
    ret = pd.DataFrame({"L": [0.05, 0, 0, 0, 0, 0],
                        "S": [0.0, 0, np.log(3.0), 0, 0, 0]}, times)
    panel = Panel(features=pd.DataFrame(), y=pd.Series(dtype=float), ret_next=ret,
                  tradable=ret.notna(), funding=ret * 0, times=times, horizon=1)
    book = pd.DataFrame({"L": 1.0, "S": -1.0}, times)
    result = backtest_panel(book, panel, CostConfig(), detail=True)
    sources, _ = B.attribute(result, book)
    assert result.liquidated_at == times[2]
    assert sources["liquidation"] < -1.0 and sources["price_long"] > 0
    assert sum(sources.values()) == pytest.approx(-1.0, abs=1e-5)


def test_detail_does_not_change_the_result(walk, walk_battery):
    book = walk_battery["positions"]
    a, b = (backtest_panel(book, walk, make_cfg().cost, rebalance=42, detail=d)
            for d in (False, True))
    assert a.price_pnl is None and a.funding_pnl is None
    assert a.returns.equals(b.returns)
    legs = 1.0 + b.price_pnl.sum(axis=1)
    assert np.allclose(np.log(legs), b.gross, atol=1e-12)


def test_beta_and_correlation():
    times = pd.date_range("2022-01-01", periods=500, freq="4h")
    market = pd.Series(np.random.default_rng(0).normal(0, 0.01, 500), times)
    half = np.log1p(-0.5 * np.expm1(market))
    out = B.market_exposure(half, market)
    assert out == {"beta": pytest.approx(-0.5), "correlation": pytest.approx(-1.0)}
    assert B.market_exposure(half * 0, market) == {"beta": 0.0, "correlation": 0.0}


def test_bootstrap_is_reproducible_and_sane():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.01, 6_000)
    noise -= noise.mean()
    flat, good = pd.Series(noise), pd.Series(noise + 0.001)

    zero = B.bootstrap_sharpe(flat, 2_190)
    assert zero == B.bootstrap_sharpe(flat, 2_190)
    assert zero != B.bootstrap_sharpe(flat, 2_190, seed=1)
    assert 0.4 < zero["p_not_positive"] < 0.6
    # An iid Sharpe has a standard error of 1/sqrt(years).
    expected = 1.645 / np.sqrt(6_000 / 2_190)
    assert zero["p5"] == pytest.approx(-expected, rel=0.15)
    assert zero["p95"] == pytest.approx(expected, rel=0.15)

    strong = B.bootstrap_sharpe(good, 2_190)
    assert strong["p5"] > 3 and strong["p_not_positive"] == 0.0

    # Returns that repeat within a block carry less evidence, so the interval
    # must be wider than for the same number of independent bars.
    sticky = pd.Series(np.repeat(noise[:150], 40))
    wide = B.bootstrap_sharpe(sticky, 2_190)
    assert wide["p95"] - wide["p5"] > 3 * (zero["p95"] - zero["p5"])
    assert B.bootstrap_sharpe(flat * 0, 2_190)["p_not_positive"] == 1.0


def test_breakeven_multiple():
    assert B.breakeven_multiple(lambda m: 3.3 - m) == pytest.approx(3.3, abs=0.06)
    assert B.breakeven_multiple(lambda m: 0.4 - m) == pytest.approx(0.4, abs=0.06)
    assert B.breakeven_multiple(lambda m: -1.0) == 0.0
    assert B.breakeven_multiple(lambda m: 1.0) == B.MAX_COST_MULTIPLE


# ---------------------------------------------------------------------------
# The verdict
# ---------------------------------------------------------------------------

PASSING = B.Evidence(
    liquidated=False, sharpe=1.0, grid_median=0.5, deflated_sharpe=0.1,
    bootstrap_p5=0.1, phase_median=0.5, phases_positive=6,
    doubled_cost_sharpe=0.2, without_top_sharpe=0.2, years_positive=2,
    years_losing=1)


def test_everything_passing_survives():
    verdict, conditions = B.decide(PASSING)
    assert verdict == "SURVIVED" and all(c.passed for c in conditions)
    assert len(conditions) == len(fields(B.Evidence))


@pytest.mark.parametrize("change, verdict", [
    ({"liquidated": True}, "KILLED"),
    ({"sharpe": 0.0}, "KILLED"),
    ({"sharpe": float("nan")}, "KILLED"),
    ({"grid_median": 0.0}, "KILLED"),
    ({"deflated_sharpe": 0.0}, "INCONCLUSIVE"),
    ({"bootstrap_p5": 0.0}, "INCONCLUSIVE"),
    ({"phase_median": 0.0}, "INCONCLUSIVE"),
    ({"phases_positive": 5}, "INCONCLUSIVE"),
    ({"doubled_cost_sharpe": 0.0}, "INCONCLUSIVE"),
    ({"without_top_sharpe": 0.0}, "INCONCLUSIVE"),
    ({"years_positive": 1}, "INCONCLUSIVE"),
    ({"years_losing": 2}, "INCONCLUSIVE"),
])
def test_each_condition_alone_flips_the_verdict(change, verdict):
    got, conditions = B.decide(replace(PASSING, **change))
    assert got == verdict
    assert sum(not c.passed for c in conditions) == 1


@pytest.mark.parametrize("positive, verdict", [(5, "SURVIVED"), (4, "INCONCLUSIVE")])
def test_all_but_one_of_six_phases(positive, verdict):
    assert B.decide(replace(PASSING, phases_positive=positive), n_phases=6)[0] == verdict


@pytest.mark.parametrize("liquidated, sharpe, doubled, verdict", [
    (False, 1.0, 0.5, "SURVIVED"),
    (False, 1.0, 0.0, "INCONCLUSIVE"),
    (False, 1.0, -1.0, "INCONCLUSIVE"),
    (False, 1.0, float("nan"), "INCONCLUSIVE"),
    (False, 0.0, 0.5, "KILLED"),
    (False, -1.0, -2.0, "KILLED"),
    (False, float("nan"), 0.5, "KILLED"),
    (True, 1.0, 0.5, "KILLED"),
])
def test_the_holdout_verdict(liquidated, sharpe, doubled, verdict):
    got, conditions = B.decide_holdout(liquidated, sharpe, doubled)
    assert got == verdict and len(conditions) == 3


def test_killing_beats_everything_else():
    worst = replace(PASSING, sharpe=-1.0, bootstrap_p5=-2.0, years_losing=3)
    assert B.decide(worst)[0] == "KILLED"


# ---------------------------------------------------------------------------
# The whole thing
# ---------------------------------------------------------------------------

def test_a_random_walk_does_not_survive(walk_battery):
    assert walk_battery["verdict"] != "SURVIVED"


def test_planted_momentum_survives(monkeypatch):
    panel = load(monkeypatch, *world(drift=0.001, seed=1))
    out = B.run_battery(panel, make_cfg(), "momentum", n_trials=9, verbose=False)
    assert out["verdict"] == "SURVIVED", [c for c in out["conditions"] if not c.passed]
    assert out["primary"]["sharpe"] > 2
    assert out["sources"]["price_long"] > 0 and out["sources"]["price_short"] > 0
    assert out["breakeven_multiple"] > 2


def test_the_battery_is_the_registered_one(walk, walk_battery):
    out, cfg = walk_battery, make_cfg()
    assert (out["top_k"], out["rebalance"]) == (10, 42)
    assert len(out["grid"]) == B.VARIANTS == 9
    assert sorted(set(out["grid"]["top_k"])) == [5, 10, 15]
    assert out["phases"]["offset"].tolist() == [0, 6, 12, 18, 24, 30, 36]
    # The primary is one of the cells and the first phase.
    cell = out["grid"].query("lookback_days == 30 and top_k == 10")
    sharpe = out["primary"]["sharpe"]
    assert cell["sharpe"].item() == sharpe == out["phases"]["sharpe"].iloc[0]
    assert set(out["benchmarks"]) == {"btc_only", "equal_weight", "static_vs_alts"}
    assert out["years"]["period"].tolist() == ["2022", "2023"]

    window = out["window"]
    doubled = replace(cfg.cost, slippage_bps=6.0, impact_coef=2.0)
    again = backtest_panel(out["positions"], walk, doubled, rebalance=42)
    assert (summarize(again, 2_190, 9, window)["sharpe"]
            == out["doubled_costs"]["sharpe"] < sharpe)
    assert list(out["top_coins"].index) == list(out["by_coin"].index[:3])
    assert out["n_rebalances"] == int(window.iloc[::42].sum())


def test_a_liquidated_primary_is_killed(walk):
    cfg = make_cfg()
    cfg.margin.maintenance_rate = 0.6                    # 2x gross cannot carry this
    out = B.run_battery(walk, cfg, "momentum", n_trials=9, verbose=False)
    assert out["verdict"] == "KILLED"
    assert out["conditions"][0].value is True and not out["conditions"][0].passed


def test_no_book_is_an_error_not_a_verdict(walk):
    empty = replace(walk, settlements={})
    with pytest.raises(InsufficientDataError, match="never had 20 coins"):
        B.run_battery(empty, make_cfg(), "carry", n_trials=9, verbose=False)


# ---------------------------------------------------------------------------
# The command, the holdout and the ledger
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("change, kwargs, message", [
    ({"end": "2026-01"}, {}, "holdout"),
    ({"end": "2026"}, {}, "holdout"),
    ({}, {"universe_month": "2022-01"}, "later than data.start"),
    *[({"end": end}, {"holdout": True}, "freely chosen end")
      for end in ("2025-12", "2026", "2026-06", "2026-11-30", "2026Q4", "2027-01",
                  "2027")],
    *[({"end": "2026-12", **change}, {"holdout": True, **kwargs}, message)
      for change, kwargs, message in [
          ({"start": "2022-01"}, {}, "data.start=2022-01"),
          ({"interval": "1d"}, {}, "data.interval=1d"),
          ({}, {"universe_month": "2021-11"}, "universe=2021-11"),
          ({}, {"top_n": 30}, "top_n=30")]],
    ({"funding": False}, {}, "funding"),
    ({"metrics": True}, {}, "data.metrics=false"),
    ({}, {"rule": "value"}, "unknown rule"),
    ({}, {"rule": None}, "carry.*momentum"),
])
def test_refusals_come_before_any_data(monkeypatch, change, kwargs, message):
    monkeypatch.setattr(api, "resolve_universe", lambda *a, **k: pytest.fail("loaded"))
    cfg = load_config(CONFIG)
    for key, value in change.items():
        setattr(cfg.data, key, value)
    with pytest.raises(ConfigError, match=message):
        api.xrule(cfg, **{"rule": "momentum", **kwargs})


def test_ledger_and_cli(monkeypatch, tmp_path, capsys):
    stub(monkeypatch, *world(seed=3))
    monkeypatch.chdir(tmp_path)
    argv = ["xrule", "-c", str(CONFIG), "--top-n", "34",
            "--set", "split.min_train=500", "--set", "split.n_folds=4"]

    assert main([*argv, "--rule", "carry"]) == 0
    out = capsys.readouterr().out
    first = load_runs()[0]
    assert first.command == "xrule" and first.variants == 9
    assert first.args == {"rule": "carry", "universe": "2021-12", "top_n": 34}
    assert first.verdict in ("KILLED", "INCONCLUSIVE")
    assert first.metrics["n_trials_used"] == 9 == count_trials(load_runs())
    assert "liquidated" in first.metrics["primary"]
    assert first.metrics["primary"]["paid_slippage_bps"] > 3
    assert f"VERDICT: {first.verdict}" in out
    for name in first.metrics["conditions"]:
        assert name in out
    assert "static_vs_alts" in out

    # A re-run is the same look: same count, same deflation, same everything.
    assert main(["-q", *argv, "--rule", "carry"]) == 0
    again = load_runs()[-1]
    assert again.config_hash == first.config_hash and again.metrics == first.metrics

    # The other rule is another hypothesis, and not a near miss of the first.
    assert main(["-q", *argv, "--rule", "momentum"]) == 0
    assert count_trials(load_runs()) == 18
    cfg, killed = load_config(CONFIG), replace(first, verdict="KILLED")
    cfg.split.min_train, cfg.split.n_folds = 500, 4
    assert find_similar(cfg, [killed], args=api.xrule_args("carry", top_n=34))
    assert not find_similar(cfg, [killed], args=api.xrule_args("momentum", top_n=34))
    assert not find_similar(cfg, [killed], args={"universe": "2021-12", "top_n": 34})


# ---------------------------------------------------------------------------
# The holdout
# ---------------------------------------------------------------------------

NEW_YEAR = pd.Timestamp("2026-01-01")
HOLDOUT_TIMES = pd.date_range("2025-03-01", "2026-12-31 20:00", freq="4h", name="ts")


@pytest.fixture
def small_panel(monkeypatch):
    """Let the holdout command run on the synthetic world instead of the real one."""
    monkeypatch.setattr(api, "HOLDOUT_PANEL", {
        **api.HOLDOUT_PANEL, "data.start": "2025-03", "top_n": 34})


def holdout_cfg(end="2026-12"):
    cfg = make_cfg()
    cfg.data.start, cfg.data.end = "2025-03", end
    return cfg


@pytest.fixture(scope="module")
def trending():
    """Coins that keep their trends from 2025-03 to the end of 2026."""
    with pytest.MonkeyPatch.context() as patch:
        stub(patch, *world(drift=0.001, seed=1, times=HOLDOUT_TIMES))
        return load_rule_panel(holdout_cfg(), COINS, verbose=False, top_n=34)


def judge(panel, rule="momentum"):
    return B.run_battery(panel, holdout_cfg(), rule, n_trials=1, verbose=False,
                         holdout_from=NEW_YEAR)


@pytest.mark.parametrize("rule", ["momentum", "carry_staggered"])
def test_the_holdout_measures_2026_and_the_primary_only(monkeypatch, trending, rule):
    measured = []
    real = B.rule_book

    def counted(*args, **kwargs):
        measured.append(kwargs.get("top_k", 10))
        assert not kwargs.get("offset")
        return real(*args, **kwargs)

    monkeypatch.setattr(B, "rule_book", counted)
    out = judge(trending, rule)
    assert measured == [10, 10]                  # the primary, and without the top
    assert out["grid"] is None and out["phases"] is None
    window = out["window"]
    assert window.index[window].equals(HOLDOUT_TIMES[HOLDOUT_TIMES >= NEW_YEAR])
    assert out["years"]["period"].tolist() == ["2026"]
    # Flat before the window, invested from its first bar.
    assert not out["positions"][~window].to_numpy().any()
    assert out["positions"][window].iloc[0].abs().sum() > 0
    assert [c.name for c in out["conditions"]] == [
        "primary liquidated", "primary net Sharpe", "Sharpe with slippage doubled"]


def rewritten(panel, rows):
    """The panel with every return reversed on `rows`; no ranking input changes."""
    flip = pd.Series(rows, index=panel.times)
    return replace(panel, ret_next=panel.ret_next.mask(flip, -panel.ret_next, axis=0))


def test_profit_before_2026_does_not_count(trending):
    before = trending.times < NEW_YEAR
    base = judge(trending)
    assert base["verdict"] == "SURVIVED"
    other = judge(rewritten(replace(trending, funding=trending.funding.mask(
        pd.Series(before, index=trending.times), 0.01, axis=0)), before))
    # Equal up to rounding: the engine's running sums start before the window.
    def same(a, b):
        if isinstance(b, dict):
            return a.keys() == b.keys() and all(same(a[k], b[k]) for k in b)
        if isinstance(b, float):
            return a == pytest.approx(b, rel=1e-9, abs=1e-12, nan_ok=True)
        return a == b

    for key in ("primary", "doubled_costs", "without_top", "sources", "bootstrap",
                "breakeven_multiple", "market", "verdict"):
        assert same(other[key], base[key]), key
    for name, metrics in base["benchmarks"].items():
        assert same(other["benchmarks"][name], metrics), name

    # Gains up to 2025, loses in 2026: the whole window would pass, 2026 does not.
    bad = rewritten(trending, ~before)
    out = judge(bad)
    assert out["verdict"] == "KILLED" and out["primary"]["total_return"] < 0
    book = panel_positions(signal(bad), bad, top_k=10, tie_break=bad.adv_usd)
    earlier = summarize(backtest_panel(book, bad, holdout_cfg().cost, rebalance=42),
                        2_190, mask=pd.Series(before, index=bad.times))
    assert earlier["sharpe"] > 1


def test_the_holdout_command(monkeypatch, tmp_path, small_panel):
    stub(monkeypatch, *world(seed=3, times=HOLDOUT_TIMES))
    monkeypatch.chdir(tmp_path)
    result = api.xrule(holdout_cfg("2026-12-31"), "carry_staggered", top_n=34,
                       holdout=True, verbose=False)
    record = json.loads(next((tmp_path / "runs").glob("*.json")).read_text())
    assert record["args"]["holdout"] is True and record["variants"] == 1
    assert result.n_trials == 1
    assert not {"grid_sharpes", "phase_sharpes"} & set(record["metrics"])
    assert record["metrics"]["tranches"] == 7

    text = report.format_xrule(result)
    for words in ("HOLDOUT RUN", "holdout window: 2026-01-01 .. 2026-12-31",
                  "2026 alone was judged", "roughly half the time", "7 tranches"):
        assert words in text
    assert "neighbourhood" not in text and "rebalance phase" not in text
    assert "worth the 2026 holdout" not in text

    for change, word in [({}, "paper trading only"),
                         ({"sharpe": -0.1}, "did not pay in 2026"),
                         ({"doubled_cost_sharpe": -0.1}, "Failed: Sharpe with")]:
        numbers = {"liquidated": False, "sharpe": 1.0, "doubled_cost_sharpe": 1.0,
                   **change}
        verdict, conditions = B.decide_holdout(**numbers)
        text = report.xrule_body(replace(result, verdict=verdict,
                                         conditions=conditions))
        assert f"VERDICT: {verdict}" in text and word in text
        assert "paper trading only" in text or verdict != "SURVIVED"
        assert "worth the 2026 holdout" not in text


@pytest.mark.parametrize("times, message", [
    (HOLDOUT_TIMES[:-1], "panel ends at"),
    (HOLDOUT_TIMES[HOLDOUT_TIMES < "2026-12-01"], "panel ends at"),
    (HOLDOUT_TIMES[HOLDOUT_TIMES >= NEW_YEAR], "history from before"),
])
def test_a_holdout_panel_that_does_not_cover_the_year_is_refused(
        monkeypatch, tmp_path, small_panel, times, message):
    stub(monkeypatch, *world(times=times))
    monkeypatch.chdir(tmp_path)
    with pytest.raises((DataUnavailableError, InsufficientDataError), match=message):
        api.xrule(holdout_cfg(), "momentum", top_n=34, holdout=True, verbose=False)
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("n_missing", [1, len(COINS)])
def test_a_holdout_without_december_funding_is_refused(
        monkeypatch, tmp_path, small_panel, n_missing):
    bars, funding = world(times=HOLDOUT_TIMES)
    late = list(funding)[:n_missing]
    stub(monkeypatch, bars, {s: f[f.index < "2026-12-01"] if s in late else f
                             for s, f in funding.items()})
    monkeypatch.chdir(tmp_path)
    with pytest.raises(DataUnavailableError, match="funding settlement"):
        api.xrule(holdout_cfg(), "momentum", top_n=34, holdout=True, verbose=False)


def test_every_verdict_renders(walk, walk_battery):
    from nullres.audit import check_survivorship

    base = api.XruleResult(
        cfg=make_cfg(), rule="momentum", universe_month="2021-12", top_n=34,
        holdout=False, panel=walk, n_trials=9,
        survivorship=check_survivorship(walk.symbols, walk.delisted), **walk_battery)
    for change, word in [({}, "2026 holdout"), ({"bootstrap_p5": -0.1}, "Failed: boot"),
                         ({"sharpe": -0.1}, "Write down why")]:
        verdict, conditions = B.decide(replace(PASSING, **change))
        text = report.xrule_body(replace(base, verdict=verdict, conditions=conditions))
        assert f"VERDICT: {verdict}" in text and word in text
