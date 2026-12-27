"""The panel must not know what happens next — including WHETHER anything does.

`audit.check_point_in_time` proves that no feature value reads the future. It
says nothing about which rows exist, and that is where this panel leaked: a coin
was a candidate at t only if it still had a label a week later. Every value was
honest and the list of names was not.

So the main test here does not look for a particular bug. It rewrites everything
after a cutoff and demands that nothing before it moves.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import nullres.crosssec as C
from nullres.config import (
    CostConfig, DataConfig, LabelConfig, ModelConfig, RunConfig, SplitConfig,
)
from nullres.data.synthetic import synthetic_funding, synthetic_metrics

N = 1_000
HORIZON = 12
TOP_N = 7
TIMES = pd.date_range("2022-01-01", periods=N, freq="4h", name="ts")
# Descending liquidity, so the top 7 are the first seven until someone moves.
SYMBOLS = ["BTCUSDT", "AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT", "EEEUSDT",
           "FFFUSDT", "GGGUSDT", "HHHUSDT", "IIIUSDT", "JUNKUSDT"]
RESERVES = SYMBOLS[TOP_N:]
FREE = CostConfig(fee_bps=0.0, slippage_bps=0.0)


def make_bars(seed: int = 0) -> dict[str, pd.DataFrame]:
    out = {}
    for j, symbol in enumerate(SYMBOLS):
        rng = np.random.default_rng([seed, j])
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, N)))
        open_ = np.r_[100.0, close[:-1]] * np.exp(rng.normal(0, 0.001, N))
        out[symbol] = pd.DataFrame({
            "open": open_,
            "high": np.maximum(open_, close) * 1.002,
            "low": np.minimum(open_, close) * 0.998,
            "close": close,
            "volume": 1e6 * 0.6 ** j * rng.uniform(0.9, 1.1, N) / close,
            "trades": rng.uniform(1_000, 2_000, N),
        }, index=TIMES)
    return out


def make_cfg() -> RunConfig:
    return RunConfig(
        data=DataConfig(interval="4h", start="2022-01", end="2022-06",
                        cache_dir="does-not-exist", funding=True, metrics=True),
        label=LabelConfig(horizon=HORIZON),
        split=SplitConfig(n_folds=3, min_train=400, embargo=3),
        model=ModelConfig(max_iter=15, learning_rate=0.2, max_depth=3,
                          min_samples_leaf=20),
    )


def make_aux(symbol: str, rewrite_from=None):
    """(funding, metrics) over the full range, optionally altered from a date.

    Generated on `TIMES` rather than on the symbol's own bars: the synthetic
    generators draw by length, so a shorter history would reshuffle its past.
    """
    seed = SYMBOLS.index(symbol)
    grid = pd.DataFrame(index=TIMES)
    frames = synthetic_funding(grid, seed), synthetic_metrics(grid, seed)
    if rewrite_from is not None:
        for frame in frames:
            frame.loc[frame.index >= rewrite_from] *= 7.0
    return frames


def load(monkeypatch, bars, top_n=TOP_N, rewrite_aux_from=None):
    """`load_panel` on in-memory bars. No network, no cache."""
    monkeypatch.setattr(C, "load_binance",
                        lambda symbol, *a, **k: bars.get(symbol))
    monkeypatch.setattr(C, "load_auxiliary", lambda cfg, verbose, bars: (
        make_aux(cfg.symbol, rewrite_aux_from)))
    monkeypatch.setattr(C, "_guard_metrics_fetch", lambda *a, **k: None)
    return C.load_panel(make_cfg(), SYMBOLS, verbose=False, top_n=top_n)


def in_fold(k: int, offset: int) -> int:
    """Position in the panel of bar `offset` of test fold `k`."""
    folds = list(C.time_folds(TIMES, make_cfg().split, HORIZON))
    return TIMES.get_loc(folds[k][1][offset])


def rewrite_after(bars, cut: int) -> dict[str, pd.DataFrame]:
    """A different future: new prices, new volumes, deaths, and demotions."""
    out = {}
    for j, (symbol, original) in enumerate(bars.items()):
        rng = np.random.default_rng([99, j])
        b = original.copy()
        after = np.arange(N) > cut
        shock = np.exp(np.cumsum(rng.normal(0, 0.05, after.sum())))
        b.loc[after, ["open", "high", "low", "close"]] = (
            b.loc[after, ["open", "high", "low", "close"]].mul(shock, axis=0))
        b.loc[after, "volume"] *= rng.uniform(0.2, 5.0, after.sum())
        out[symbol] = b
    # Gone from the archive, dead but still printing bars, halted for a while a
    # little later, and dropped from the top-N.
    out["AAAUSDT"] = out["AAAUSDT"].iloc[:cut + 1]
    freeze(out, "DDDUSDT", cut + 1)
    freeze(out, "BBBUSDT", cut + 6, cut + 40)
    demote(out, "FFFUSDT", cut)
    return out


def freeze(bars, symbol: str, start: int, stop: int = N) -> None:
    """What the archive prints when nothing trades: the last price, no volume."""
    b = bars[symbol] = bars[symbol].copy()
    price = [b.columns.get_loc(c) for c in ("open", "high", "low", "close")]
    b.iloc[start:stop, price] = b["close"].iloc[start - 1]
    b.iloc[start:stop, b.columns.get_loc("volume")] = 0.0


def demote(bars, symbol: str, cut: int) -> None:
    """Push `symbol` out of the top-N after `cut`: it goes quiet, others surge."""
    volume = bars[symbol].columns.get_loc("volume")
    bars[symbol].iloc[cut + 1:, volume] = 1e-9
    for other in RESERVES:
        bars[other].iloc[cut + 1:, volume] *= 1e4


def test_nothing_before_a_cutoff_depends_on_anything_after_it(monkeypatch):
    """The whole path, load to books, against a rewritten future."""
    bars = make_bars()
    cut = in_fold(1, 100)

    def everything(source, aux_from=None):
        panel = load(monkeypatch, source, rewrite_aux_from=aux_from)
        proba, reports = C.fit_predict_panel(panel, make_cfg(), verbose=False)
        assert len(reports) == 3
        books = {
            "tradable": panel.tradable,
            "k2": C.panel_positions(proba, panel, top_k=2, rebalance=7),
            "k3_long": C.panel_positions(proba, panel, top_k=3, rebalance=5,
                                         allow_short=False),
        }
        # Benchmarks only expose what a book earned. Intercept what it HELD.
        with monkeypatch.context() as patch:
            patch.setattr(C, "backtest_panel", lambda pos, *a, **k: pos)
            books.update(C.benchmarks(panel, FREE, rebalance=7))
        return panel, proba, books

    before, proba_before, books_before = everything(bars)
    after, proba_after, books_after = everything(
        rewrite_after(bars, cut), aux_from=TIMES[cut] + pd.Timedelta("4h"))

    # Non-vacuity: the future really did change, for names that were live.
    known = TIMES[:cut + 1]
    gone = ["AAAUSDT", "BBBUSDT", "DDDUSDT", "FFFUSDT"]
    assert before.tradable.loc[TIMES[cut], gone].all()
    assert before.tradable.loc[TIMES[cut + HORIZON], gone].all()
    assert not after.tradable.loc[TIMES[cut + HORIZON], gone].any()
    assert proba_before.loc[TIMES[cut]].notna().all()
    held = books_before["k2"].loc[TIMES[cut - HORIZON:cut + 1], gone]
    assert (held != 0).any().any(), "no doomed symbol was held, so nothing is tested"

    def past(x):
        return x[x.index.get_level_values("ts") <= TIMES[cut]]

    pd.testing.assert_frame_equal(past(before.features), past(after.features),
                                  check_exact=True)
    pd.testing.assert_series_equal(past(proba_before), past(proba_after),
                                   check_exact=True)
    assert books_before.keys() == books_after.keys()
    assert {"equal_weight", "btc_only", "static_vs_alts"} <= books_before.keys()
    for name, book in books_before.items():
        cols = book.columns.union(books_after[name].columns)
        a, b = (x.reindex(columns=cols).fillna(0.0).astype(float).loc[known]
                for x in (book, books_after[name]))
        pd.testing.assert_frame_equal(a, b, check_exact=True, obj=name)

    # Labels and returns are allowed to look ahead, but only as far as they say.
    settled = TIMES[cut - (1 + HORIZON)]
    y_a, y_b = before.y, after.y
    ts = y_a.index.get_level_values("ts")
    pd.testing.assert_series_equal(
        y_a[ts <= settled],
        y_b[y_b.index.get_level_values("ts") <= settled], check_exact=True)
    pd.testing.assert_frame_equal(before.ret_next.loc[TIMES[:cut - 1]],
                                  after.ret_next.loc[TIMES[:cut - 1],
                                                     before.ret_next.columns],
                                  check_exact=True)
    # So are funding and the range of the holding bar, and no further.
    for name, last in (("funding", cut - 2), ("adverse_up", cut - 1),
                       ("adverse_down", cut - 1)):
        a, b = getattr(before, name), getattr(after, name)
        pd.testing.assert_frame_equal(
            a.loc[TIMES[:last + 1]], b.loc[TIMES[:last + 1], a.columns],
            check_exact=True, obj=name)


@pytest.mark.parametrize("fate", ["delists", "leaves the top-N"])
def test_a_doomed_candidate_is_still_ranked_and_held(monkeypatch, fate):
    """You do not know on Monday that it will be gone by Friday."""
    bars = make_bars()
    last = in_fold(1, 100)
    if fate == "delists":
        bars["FFFUSDT"] = bars["FFFUSDT"].iloc[:last + 1]
    else:
        demote(bars, "FFFUSDT", last)

    panel = load(monkeypatch, bars)
    proba, _ = C.fit_predict_panel(panel, make_cfg(), verbose=False)
    at_risk = TIMES[last - HORIZON:last + 1]
    assert panel.tradable.loc[at_risk, "FFFUSDT"].all()
    assert not panel.tradable.loc[TIMES[last + HORIZON], "FFFUSDT"]

    mine = proba.xs("FFFUSDT", level="symbol")
    assert mine.reindex(at_risk).notna().all(), "dropped before its last bar"
    assert panel.y.xs("FFFUSDT", level="symbol").reindex(at_risk).notna().all(), (
        "the exit price is known, so the label is too")

    # Make it the favourite: the book must be able to hold it to its last bar.
    proba[proba.index.get_level_values("symbol") == "FFFUSDT"] = 2.0
    pos = C.panel_positions(proba, panel, top_k=2, rebalance=1)
    assert (pos.loc[at_risk, "FFFUSDT"] > 0).all()
    assert (pos.loc[TIMES[last + HORIZON]:, "FFFUSDT"] == 0).all()


def test_a_coin_that_stopped_trading_is_dead_whatever_the_archive_prints(
        monkeypatch):
    """Most delisted perps print flat zero-volume bars for months.

    The book could hold one and earn an honest-looking 0% on it, and
    `delisted` missed it because its last bar was recent.
    """
    bars = make_bars()
    last = in_fold(1, 100)
    freeze(bars, "CCCUSDT", last + 1)
    printed = load(monkeypatch, bars)
    bars["CCCUSDT"] = bars["CCCUSDT"].iloc[:last + 1]
    absent = load(monkeypatch, bars)

    # Same coin, same day, two ways of not trading: one treatment.
    assert printed.delisted == absent.delisted == {}, "not 60 days ago yet"
    for name in ("tradable", "ret_next", "features", "adverse_up", "adverse_down"):
        pd.testing.assert_frame_equal(getattr(printed, name),
                                      getattr(absent, name), check_exact=True)
    assert printed.tradable["CCCUSDT"].iloc[last]
    assert not printed.tradable["CCCUSDT"].iloc[last + 1:].any()
    # Its place in the top-N is free again at once.
    assert (printed.tradable.sum(axis=1).iloc[200:] == TOP_N).all()


def test_delisted_is_dated_by_the_last_trade(monkeypatch):
    bars = make_bars()
    freeze(bars, "CCCUSDT", 300)                 # three months before the end
    freeze(bars, "JUNKUSDT", 1)
    bars["JUNKUSDT"].iloc[0, bars["JUNKUSDT"].columns.get_loc("volume")] = 0.0
    panel = load(monkeypatch, bars, top_n=None)
    assert panel.delisted == {"CCCUSDT": TIMES[299]}
    assert "JUNKUSDT" not in panel.symbols, "it never traded at all"


def test_a_halted_coin_cannot_be_traded_but_keeps_its_price(monkeypatch):
    bars = make_bars()
    freeze(bars, "CCCUSDT", 600, 603)
    panel = load(monkeypatch, bars, top_n=None)
    alive, ret = panel.tradable["CCCUSDT"], panel.ret_next["CCCUSDT"]
    assert alive.iloc[599] and alive.iloc[603] and not alive.iloc[600:603].any()

    b = bars["CCCUSDT"]
    assert ret.iloc[598] == pytest.approx(
        np.log(b["close"].iloc[599] / b["open"].iloc[599]))
    assert ret.iloc[599] == 0.0 and ret.iloc[600:603].isna().all()


def test_the_panel_carries_real_settlements_and_the_range_of_the_holding_bar(
        monkeypatch):
    bars = make_bars()
    panel = load(monkeypatch, bars)
    for symbol in ("BTCUSDT", "DDDUSDT"):
        raw = make_aux(symbol)[0]["funding_rate"]
        met = raw[(raw.index > TIMES[1]) & (raw.index <= TIMES[-1])]
        assert panel.funding[symbol].sum() == pytest.approx(met.sum(), abs=1e-15)
        # 8h settlements on 4h bars: one at the exit of every other row.
        assert panel.funding[symbol].iloc[0] == raw[TIMES[2]]
        assert panel.funding[symbol].iloc[1] == 0.0

        b = bars[symbol]
        assert panel.adverse_up[symbol].iloc[10] == pytest.approx(
            b["high"].iloc[11] / b["open"].iloc[11] - 1)
        assert panel.adverse_down[symbol].iloc[10] == pytest.approx(
            b["low"].iloc[11] / b["open"].iloc[11] - 1)


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_holding_into_a_delisting_earns_the_move_to_the_last_close(monkeypatch,
                                                                   side):
    """LUNA's last bar is the trade. Skipping it is the bug this file is about."""
    bars = make_bars()
    last = in_fold(1, 100)
    dying = bars["CCCUSDT"].iloc[:last + 1].copy()
    crash = dying["open"].iloc[-1] * 0.2              # -80% inside the last bar
    dying.iloc[-1, dying.columns.get_loc("close")] = crash
    dying.iloc[-1, dying.columns.get_loc("low")] = crash
    bars["CCCUSDT"] = dying

    panel = load(monkeypatch, bars)
    ret = panel.ret_next["CCCUSDT"]
    # Decided one bar before the last, filled at the last open, marked at the
    # last close. Decided ON the last bar, there is nothing left to earn.
    assert ret[TIMES[last - 1]] == pytest.approx(np.log(0.2))
    assert ret[TIMES[last]] == 0.0
    assert ret[TIMES[last + 1]:].isna().all()

    proba = pd.Series(0.5, index=panel.features.index)
    proba[proba.index.get_level_values("symbol") == "CCCUSDT"] = 0.5 + side / 4
    pos = C.panel_positions(proba, panel, top_k=2, rebalance=1)
    assert np.sign(pos.loc[TIMES[last - 1], "CCCUSDT"]) == side

    # Isolate the leg, so the assertion is about this coin and not the other
    # three.
    leg = pos * (pos.columns == "CCCUSDT")
    book = C.backtest_panel(leg, panel, FREE, charge_funding=False)
    assert np.sign(book.gross[TIMES[last - 1]]) == -side
    assert abs(book.gross[TIMES[last - 1]]) > 0.1
    assert (book.position[TIMES[last + 1]:] == 0).all(), "still holding a corpse"
    assert (book.gross[TIMES[last]:] == 0).all()


def test_interior_gap_is_priced_at_the_last_close(monkeypatch):
    """An outage is not a delisting: the position is marked, then resumes."""
    bars = make_bars()
    gap = 600
    full = bars["CCCUSDT"]
    bars["CCCUSDT"] = full.drop(full.index[gap])

    # Unscreened: the screen needs an unbroken trailing window, so it would
    # turn a one-bar gap into a month of ineligibility and hide the pricing.
    panel = load(monkeypatch, bars, top_n=None)
    ret, close, open_ = panel.ret_next["CCCUSDT"], full["close"], full["open"]
    assert ret.iloc[gap - 2] == pytest.approx(
        np.log(close.iloc[gap - 1] / open_.iloc[gap - 1]))
    assert ret.iloc[gap - 1] == pytest.approx(
        np.log(open_.iloc[gap + 1] / close.iloc[gap - 1]))
    assert np.isnan(ret.iloc[gap]) and not panel.tradable["CCCUSDT"].iloc[gap]
    assert panel.tradable["CCCUSDT"].iloc[gap + 1]


def test_a_short_lived_symbol_is_not_dropped_for_dying_young(monkeypatch):
    """"At least 500 bars" is a fact about how long the coin went on to live."""
    bars = make_bars()
    bars["AAAUSDT"] = bars["AAAUSDT"].iloc[:300]

    panel = load(monkeypatch, bars)
    assert "AAAUSDT" in panel.symbols
    assert "AAAUSDT" in panel.features.index.get_level_values("symbol")
    # Point-in-time eligibility: the screen's trailing window, then its last bar.
    alive = panel.tradable["AAAUSDT"]
    assert not alive.iloc[:179].any()
    assert alive.iloc[179:300].all()
    assert not alive.iloc[300:].any()


@pytest.mark.parametrize("n_bars", [1, 2, 5])
def test_a_symbol_with_almost_no_history_does_not_crash(monkeypatch, n_bars):
    bars = make_bars()
    bars["AAAUSDT"] = bars["AAAUSDT"].iloc[:n_bars]

    unscreened = load(monkeypatch, bars, top_n=None)
    assert unscreened.tradable["AAAUSDT"].sum() == n_bars
    # Too short for the trailing window, so the screen never admits it.
    assert "AAAUSDT" not in load(monkeypatch, bars).symbols


def test_candidates_are_exactly_the_tradable_rows(monkeypatch):
    """Rows come from `tradable`. A missing label is NaN, not a missing row."""
    panel = load(monkeypatch, make_bars())
    stacked = panel.tradable.stack()
    assert set(panel.features.index) == set(stacked[stacked].index)
    assert panel.y.index.equals(panel.features.index)

    # Unknown exactly where the horizon runs past the end, nowhere else.
    unknown = panel.y[panel.y.isna()].index.get_level_values("ts").unique()
    assert list(unknown) == list(TIMES[-(1 + HORIZON):])
    # And those rows are predicted even though they cannot be scored.
    proba, reports = C.fit_predict_panel(panel, make_cfg(), verbose=False)
    assert proba.loc[TIMES[-1]].notna().all()
    assert reports[-1]["test"] - reports[-1]["scored"] == TOP_N * (1 + HORIZON)


def test_no_book_asks_whether_the_next_return_exists(monkeypatch):
    """The last bar has no next return and is as tradable as any other.

    It is the one place `tradable` and "has a return" still disagree, so it is
    where a book that quietly went back to the latter would show.
    """
    panel = load(monkeypatch, make_bars())
    assert panel.ret_next.iloc[-1].isna().all()

    proba = pd.Series(np.arange(len(panel.features), dtype=float),
                      index=panel.features.index)
    monkeypatch.setattr(C, "backtest_panel", lambda pos, *a, **k: pos)
    books = C.benchmarks(panel, FREE, rebalance=7)
    books["k2"] = C.panel_positions(proba, panel, top_k=2, rebalance=7)
    for name, book in books.items():
        assert book.iloc[-1].abs().sum() > 0, f"{name} went flat on the last bar"


def test_a_screened_out_symbol_cannot_reach_the_features(monkeypatch):
    """Ranks and medians are over the tradable set, not the whole archive."""
    bars = make_bars()
    base = load(monkeypatch, bars)
    rng = np.random.default_rng(5)
    price = ["open", "high", "low", "close"]
    junk = bars["JUNKUSDT"]
    bars["JUNKUSDT"] = junk.assign(**junk[price].mul(rng.uniform(0.5, 1, N),
                                                     axis=0))
    after = load(monkeypatch, bars)
    pd.testing.assert_frame_equal(base.features, after.features, check_exact=True)
    pd.testing.assert_series_equal(base.y, after.y, check_exact=True)


def test_survivors_only_control_keeps_the_masks_aligned(monkeypatch):
    """The control rebuilds the panel, so it must carry `tradable` with it."""
    from nullres.panelaudit import shuffled_label_auc, survivors_only_auc

    bars = make_bars()
    bars["CCCUSDT"] = bars["CCCUSDT"].iloc[:600]
    panel = load(monkeypatch, bars)
    panel.delisted = {"CCCUSDT": TIMES[599]}

    seen = []
    real = C.fit_predict_panel
    monkeypatch.setattr(C, "fit_predict_panel", lambda p, cfg, verbose: (
        seen.append(p), real(p, cfg, verbose))[1])
    assert 0.3 < survivors_only_auc(panel, make_cfg()) < 0.7
    assert 0.3 < shuffled_label_auc(panel, make_cfg()) < 0.7
    assert "CCCUSDT" not in seen[0].tradable.columns
    assert list(seen[0].tradable.columns) == list(seen[0].ret_next.columns)
    assert seen[1].tradable.equals(panel.tradable)


def test_a_liquidation_reaches_the_report_and_the_ledger(monkeypatch, tmp_path):
    """`api.xsec` end to end: config in, a dead book visible at every exit."""
    import json

    from nullres import api, report

    panel = load(monkeypatch, make_bars())
    monkeypatch.setattr(C, "load_panel", lambda *a, **k: panel)
    monkeypatch.chdir(tmp_path)
    cfg = make_cfg()
    cfg.margin.maintenance_rate = 0.6            # 2x gross cannot carry this
    result = api.xsec(cfg, symbols=SYMBOLS, top_k=2, rebalance=7, verbose=False)

    assert result.books["btc_only"]["liquidated"] is None
    when = result.books["longshort_k2"]["liquidated"]
    assert when is not None and result.books["longshort_k2"]["total_return"] == -1.0
    text = report.xsec_body(result)
    assert f"LIQUIDATED: longshort_k2 on {when:%Y-%m-%d %H:%M}" in text
    assert "LIQUIDATED at 2bps" in text and "60.0% of gross notional" in text

    record = json.loads(next((tmp_path / "runs").glob("*.json")).read_text())
    assert record["metrics"]["longshort_k2"]["liquidated"] == str(when)
    assert record["metrics"]["btc_only"]["liquidated"] is None
