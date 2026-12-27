"""Slippage that depends on the coin and on the order size.

The expected numbers are worked out by hand or by a plain loop that shares no
code with the engine. With `impact_coef` at its default of 0 nothing may change.
"""

from __future__ import annotations

import copy
import json
from dataclasses import fields, replace

import numpy as np
import pandas as pd
import pytest

from nullres import report
from nullres.backtest.engine import RUIN_EQUITY, backtest, restrict, simulate
from nullres.backtest.impact import (
    MIN_BARS, UNKNOWN_ADV_USD, UNKNOWN_SIGMA_DAY, WINDOW, impact_scale,
    infer_bars_per_day, trailing_liquidity,
)
from nullres.backtest.metrics import summarize
from nullres.cli import _apply_override
from nullres.config import CostConfig, MarginConfig, load_config
from nullres.crosssec import Panel, backtest_panel, benchmarks
from nullres.errors import ConfigError
from nullres.runlog import config_distance, config_hash, count_trials, load_runs
from tests.test_crosssec_causality import SYMBOLS, load, make_cfg, rewrite_after
from tests.test_crosssec_causality import make_bars as panel_bars

FLAT = CostConfig(fee_bps=5.0, slippage_bps=3.0)
IMPACT = CostConfig(fee_bps=5.0, slippage_bps=3.0, impact_coef=1.0)
ONLY_IMPACT = CostConfig(fee_bps=0.0, slippage_bps=0.0, impact_coef=1.0)
RATE = 8e-4


def make_panel(opens: pd.DataFrame, adv=1e8, sigma=0.05, **fields_) -> Panel:
    """`adv` and `sigma` are a number, a dict per symbol, or a full frame."""
    def frame(values):
        if isinstance(values, pd.DataFrame):
            return values
        if isinstance(values, dict):
            values = [values[s] for s in opens.columns]
        return pd.DataFrame(np.broadcast_to(values, opens.shape).astype(float),
                            index=opens.index, columns=opens.columns)

    log_open = np.log(opens)
    return Panel(features=pd.DataFrame(), y=pd.Series(dtype=float),
                 ret_next=log_open.shift(-2) - log_open.shift(-1),
                 tradable=opens.notna(), funding=frame(0.0), times=opens.index,
                 horizon=1, symbols=list(opens.columns),
                 adv_usd=frame(adv), sigma_day=frame(sigma), **fields_)


def still(columns, n=6) -> pd.DataFrame:
    """Prices that never move, so that costs are all there is."""
    return pd.DataFrame(100.0, columns=list(columns),
                        index=pd.date_range("2022-01-01", periods=n, freq="4h"))


def random_book(seed, n=150, m=5):
    """Random prices, targets, liquidity and funding, with some symbols flat."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2022-01-01", periods=n, freq="4h")
    names = [f"S{i}" for i in range(m)]
    opens = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.02, (n, m)), axis=0)),
                         index=index, columns=names)
    block = np.repeat(rng.normal(0, 0.3, (n // 10 + 1, m)), 10, axis=0)[:n]
    block[np.repeat(rng.random((n // 10 + 1, m)) < 0.3, 10, axis=0)[:n]] = 0.0
    panel = make_panel(
        opens,
        adv=pd.DataFrame(np.exp(rng.normal(17, 2, (n, m))), index=index, columns=names),
        sigma=pd.DataFrame(rng.uniform(0.01, 0.2, (n, m)), index=index, columns=names))
    panel.funding = pd.DataFrame(rng.normal(0, 1e-4, (n, m)), index=index, columns=names)
    return pd.DataFrame(block, index=index, columns=names), panel


def naive(book, panel, cost, rebalance):
    """Contracts and cash, one bar and one coin at a time."""
    cash, held = 1.0, dict.fromkeys(book.columns, 0.0)
    previous, equity, slipped, closing = None, [], [], []
    price = dict.fromkeys(book.columns, 1.0)

    def slippage(symbol, row, weight):
        sigma = panel.sigma_day[symbol].iloc[row]
        order = cost.capital_usd * abs(weight)
        share = order / panel.adv_usd[symbol].iloc[row]
        return abs(weight) * cost.impact_coef * sigma * share ** 0.5

    for t in range(len(book)):
        target = book.iloc[t]
        worth = cash + sum(held[s] * price[s] for s in held)
        paid = 0.0
        if previous is None or (target != previous).any() or t % rebalance == 0:
            fee = 0.0
            for s in held:
                trade = target[s] - held[s] * price[s] / worth
                paid += slippage(s, t, trade)
                fee += abs(trade) * (cost.fee_bps + cost.slippage_bps) / 1e4
            worth *= 1.0 - fee - paid
            held = {s: target[s] * worth / price[s] for s in held}
            cash = worth - sum(target[s] * worth for s in held)
        previous = target
        for s in held:
            price[s] *= np.exp(np.nan_to_num(panel.ret_next[s].iloc[t]))
            cash -= held[s] * price[s] * panel.funding[s].iloc[t]
        worth = cash + sum(held[s] * price[s] for s in held)
        equity.append(worth)
        slipped.append(paid)
        after = min(t + 1, len(book) - 1)
        closing.append(sum(slippage(s, after, held[s] * price[s] / worth)
                           for s in held))
    return np.array(equity), np.array(slipped), np.array(closing)


# ---------------------------------------------------------------------------
# Off means off
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(5))
def test_switched_off_nothing_changes(seed):
    """Not merely close: the same bits, whatever the liquidity says."""
    book, panel = random_book(seed)
    bare = replace(panel, adv_usd=None, sigma_day=None)
    window = np.arange(len(book)) % 150 < 100

    def outcome(p, cost):
        return backtest_panel(book, p, cost, rebalance=7)

    a = outcome(bare, FLAT)
    b = outcome(panel, replace(FLAT, capital_usd=1e9))
    assert b.impact is None and b.closing_impact is None
    # A scale of exactly zero runs the other code path to the same numbers.
    zero = simulate(book.index, book.to_numpy(),
                    panel.ret_next.fillna(0.0).to_numpy(), FLAT,
                    funding=panel.funding.to_numpy(),
                    rebalance=np.arange(len(book)) % 7 == 0,
                    impact=np.zeros(book.shape))
    for other in (b, zero):
        for left, right in ((a, other), (restrict(a, window), restrict(other, window))):
            for name in ("equity", "returns", "gross", "cost", "turnover",
                         "position", "open_notional"):
                assert np.array_equal(getattr(left, name), getattr(right, name)), name
    assert "paid_slippage_bps" not in summarize(a, 2_190)


# ---------------------------------------------------------------------------
# What a trade costs
# ---------------------------------------------------------------------------

def test_one_trade_by_hand():
    """10,000 USD of a coin trading 100m a day at 5% daily volatility.

    Impact 0.05 * sqrt(1e4 / 1e8) = 5bps. With 8bps of fee and half-spread that
    is 13bps of a tenth of the account.
    """
    panel = make_panel(still("A"))
    result = backtest_panel(pd.DataFrame({"A": 0.1}, index=panel.times), panel, IMPACT)
    assert result.impact.iloc[0] == pytest.approx(0.1 * 5e-4, rel=1e-12)
    assert result.equity.iloc[-1] == pytest.approx(1 - 0.1 * 13e-4, rel=1e-12)
    assert (result.impact.iloc[1:] == 0).all()
    assert result.paid_slippage_bps == pytest.approx(3 + 5)


@pytest.mark.parametrize("change,factor", [
    ({"weight": 0.4}, 2.0), ({"weight": -0.4}, 2.0), ({"adv": 4e8}, 0.5),
    ({"adv": 2.5e7}, 2.0), ({"sigma": 0.10}, 2.0), ({"capital": 4e5}, 2.0),
    ({"coef": 0.5}, 0.5)])
def test_the_square_root_law(change, factor):
    def per_side(weight=0.1, adv=1e8, sigma=0.05, capital=1e5, coef=1.0):
        panel = make_panel(still("A"), adv=adv, sigma=sigma)
        cost = replace(ONLY_IMPACT, capital_usd=capital, impact_coef=coef)
        return backtest_panel(pd.DataFrame({"A": weight}, index=panel.times),
                              panel, cost).paid_slippage_bps

    assert per_side() == pytest.approx(5.0)
    assert per_side(**change) == pytest.approx(5.0 * factor)


def test_each_coin_pays_for_its_own_liquidity():
    """Not the book's average: 0.5 of each, one 100 times thinner."""
    panel = make_panel(still("AB"), adv={"A": 5e8, "B": 5e6}, sigma=0.05)
    book = pd.DataFrame({"A": 0.5, "B": -0.5}, index=panel.times)
    result = backtest_panel(book, panel, ONLY_IMPACT)
    # sqrt(5e4 / 5e8) = 0.01 and sqrt(5e4 / 5e6) = 0.1
    assert result.impact.iloc[0] == pytest.approx(0.5 * 0.05 * (0.01 + 0.1))


@pytest.mark.parametrize("seed", range(6))
def test_against_a_bar_by_bar_loop(seed):
    book, panel = random_book(seed)
    result = backtest_panel(book, panel, IMPACT, rebalance=7,
                            margin=MarginConfig(enabled=False))
    equity, slipped, closing = naive(book, panel, IMPACT, rebalance=7)
    assert result.liquidated_at is None
    assert slipped.max() > 1e-3, "nothing to compare"
    np.testing.assert_allclose(result.equity, equity, rtol=1e-10)
    np.testing.assert_allclose(result.impact, slipped, rtol=1e-8, atol=1e-15)
    np.testing.assert_allclose(result.closing_impact, closing, rtol=1e-8, atol=1e-15)


def test_impact_alone_can_ruin_an_account():
    panel = make_panel(still("A"), adv=1e4, sigma=1.0)
    result = backtest_panel(pd.DataFrame({"A": 1.0}, index=panel.times), panel, IMPACT)
    assert result.liquidated_at == panel.times[0]
    assert result.equity.iloc[-1] == pytest.approx(RUIN_EQUITY)
    assert (result.impact.iloc[1:] == 0).all()
    assert (result.closing_impact == 0).all()


# ---------------------------------------------------------------------------
# Getting out at the end of a window
# ---------------------------------------------------------------------------

def test_the_closing_trade_pays_per_coin_at_the_liquidity_of_that_day():
    """Two coins still open after bar 2, sold at the liquidity known at bar 3."""
    opens = still("AB")
    adv = pd.DataFrame({"A": 1e8, "B": 1e8}, index=opens.index)
    adv.iloc[3] = [4e6, 1e6]
    panel = make_panel(opens, adv=adv, sigma=0.05)
    result = backtest_panel(pd.DataFrame({"A": 0.4, "B": -0.1}, index=opens.index),
                            panel, IMPACT)
    inside = restrict(result, np.arange(6) < 3)

    # sqrt(4e4 / 4e6) = sqrt(1e4 / 1e6) = 0.1, so 0.5% on each.
    impact = 0.5 * 0.05 * 0.1
    entry = result.impact.iloc[0]
    # Weights are of equity after the entry fee, and prices do not move.
    assert inside.impact.sum() == pytest.approx(entry + impact)
    assert inside.returns.iloc[-1] == pytest.approx(np.log(1 - 0.5 * RATE - impact))
    assert inside.turnover.sum() == pytest.approx(1.0)
    assert inside.paid_slippage_bps == pytest.approx(3 + 1e4 * (entry + impact))
    assert result.impact.iloc[2] == 0, "the original must not be modified"


def test_the_closing_trade_costs_what_really_closing_would():
    book, panel = random_book(3)
    end = 97                                         # mid-block, so it has drifted
    window = np.arange(len(book)) <= end
    charged = restrict(backtest_panel(book, panel, IMPACT), window)
    flat = book.copy()
    flat.iloc[end + 1:] = 0.0
    real = backtest_panel(flat, panel, IMPACT)
    assert charged.equity.iloc[-1] == pytest.approx(real.equity.iloc[end + 1], rel=1e-12)
    assert charged.impact.sum() == pytest.approx(real.impact.sum(), rel=1e-12)


# ---------------------------------------------------------------------------
# Measuring liquidity
# ---------------------------------------------------------------------------

def make_bars(n=400, seed=0, freq="4h", volume=1e4):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close,
         "volume": volume * rng.uniform(0.5, 1.5, n), "trades": 1.0},
        index=pd.date_range("2022-01-01", periods=n, freq=freq))


@pytest.mark.parametrize("freq,per_day", [("1h", 24), ("4h", 6), ("1D", 1)])
def test_liquidity_is_daily_whatever_the_bar(freq, per_day):
    bars = make_bars(freq=freq)
    assert infer_bars_per_day(bars.index) == per_day
    known = trailing_liquidity(bars, per_day)
    t = 300
    window = bars.iloc[t - WINDOW + 1:t + 1]
    moves = np.diff(np.log(bars["close"].iloc[t - WINDOW:t + 1]))
    assert known["adv_usd"].iloc[t] == pytest.approx(
        per_day * (window["volume"] * window["close"]).mean())
    assert known["sigma_day"].iloc[t] == pytest.approx(
        np.std(moves, ddof=1) * per_day ** 0.5)


def test_both_paths_charge_the_same():
    bars = make_bars()
    known = trailing_liquidity(bars, 6)
    panel = make_panel(bars[["open"]].rename(columns={"open": "A"}),
                       adv=known[["adv_usd"]].set_axis(["A"], axis=1),
                       sigma=known[["sigma_day"]].set_axis(["A"], axis=1))
    weights = np.where(np.arange(400) // 50 % 2, -0.5, 0.8)
    single = backtest(bars, pd.Series(weights, index=bars.index), IMPACT)
    book = backtest_panel(pd.DataFrame({"A": weights}, index=bars.index), panel, IMPACT)
    np.testing.assert_allclose(single.impact, book.impact, rtol=1e-12)
    np.testing.assert_allclose(single.returns, book.returns, rtol=1e-12, atol=1e-18)


def test_later_bars_do_not_change_earlier_costs():
    bars, cut = make_bars(), 250
    changed = bars.copy()
    changed.loc[changed.index > bars.index[cut], "volume"] *= 50.0
    changed.loc[changed.index > bars.index[cut], "close"] *= 3.0
    position = pd.Series(np.arange(400) // 10 % 2, index=bars.index, dtype=float)
    before = backtest(bars, position, IMPACT).impact
    after = backtest(changed, position, IMPACT).impact
    # The trade decided at the close of `cut` is the last one that knows nothing.
    assert before.iloc[:cut + 1].equals(after.iloc[:cut + 1])
    assert not before.iloc[cut + 1:].equals(after.iloc[cut + 1:])


def test_the_panel_measures_liquidity_point_in_time(monkeypatch):
    bars, cut = panel_bars(), 500
    now = load(monkeypatch, bars)
    later = load(monkeypatch, rewrite_after(bars, cut))
    shared = [s for s in now.symbols if s in later.symbols]
    for name in ("adv_usd", "sigma_day"):
        a, b = getattr(now, name)[shared], getattr(later, name)[shared]
        assert a.iloc[:cut + 1].equals(b.iloc[:cut + 1])
        assert not a.equals(b)
    symbol = shared[0]
    assert now.adv_usd[symbol].iloc[400] == pytest.approx(
        6 * (bars[symbol]["volume"] * bars[symbol]["close"]).iloc[221:401].mean())


# ---------------------------------------------------------------------------
# Liquidity nobody knows
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("adv,sigma", [
    (np.nan, np.nan), (0.0, 0.0), (0.0, np.nan), (-1.0, np.inf), (np.inf, 0.0)])
def test_unknown_liquidity_is_charged_as_thin(adv, sigma):
    panel = make_panel(still("A"), adv=adv, sigma=sigma)
    result = backtest_panel(pd.DataFrame({"A": 0.1}, index=panel.times), panel,
                            ONLY_IMPACT)
    assert (UNKNOWN_ADV_USD, UNKNOWN_SIGMA_DAY) == (1e6, 0.10)
    assert result.paid_slippage_bps == pytest.approx(100.0)     # 0.1 * sqrt(1e4 / 1e6)


def test_a_new_coin_is_unknown_until_it_has_some_history():
    known = trailing_liquidity(make_bars(), 6)
    assert known["adv_usd"].first_valid_index() == known.index[MIN_BARS - 1]
    assert known["sigma_day"].first_valid_index() == known.index[MIN_BARS]
    scale = impact_scale(known["adv_usd"], known["sigma_day"], IMPACT)
    assert scale.iloc[0] == pytest.approx(0.1 * np.sqrt(1e5 / 1e6))


@pytest.mark.parametrize("corpse", ["no more bars", "flat bars without volume"])
def test_leaving_a_dead_coin_costs_its_last_known_liquidity(monkeypatch, corpse):
    bars, death = panel_bars(), 600
    symbol = SYMBOLS[1]
    alive = bars[symbol].copy()
    if corpse == "no more bars":
        bars[symbol] = alive.iloc[:death]
    else:
        dead = np.arange(len(alive)) >= death
        bars[symbol].loc[dead, "volume"] = 0.0
        bars[symbol].loc[dead, ["open", "high", "low", "close"]] = (
            alive["close"].iloc[death - 1])
    panel = load(monkeypatch, bars, top_n=None)

    book = pd.DataFrame(0.0, index=panel.times, columns=panel.ret_next.columns)
    # Held for longer than the window, so a fading average would show.
    leave = death + WINDOW + 20
    book.loc[book.index[400:leave], symbol] = -0.1
    result = backtest_panel(book, panel, ONLY_IMPACT, margin=MarginConfig(enabled=False))

    last = trailing_liquidity(alive, 6).iloc[death - 1]
    size = result.turnover.iloc[leave]
    assert size > 0.05
    assert result.impact.iloc[leave] == pytest.approx(
        size ** 1.5 * last["sigma_day"] * np.sqrt(1e5 / last["adv_usd"]), rel=1e-9)


def test_impact_without_any_liquidity_data_is_refused():
    book, panel = random_book(0)
    with pytest.raises(ValueError, match="adv_usd"):
        backtest_panel(book, replace(panel, adv_usd=None), IMPACT)
    with pytest.raises(ValueError, match="finite"):
        simulate(book.index, book.to_numpy(), np.zeros(book.shape), IMPACT,
                 impact=np.full(book.shape, np.nan))


# ---------------------------------------------------------------------------
# Config and ledger
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [
    {"impact_coef": -0.1}, {"impact_coef": float("nan")},
    {"impact_coef": float("inf")}, {"capital_usd": 0.0}, {"capital_usd": -1.0},
    {"capital_usd": float("nan")}, {"capital_usd": float("inf")}])
def test_nonsense_is_refused(bad):
    with pytest.raises(ConfigError):
        CostConfig(**bad)
    (key, value), = bad.items()
    with pytest.raises(ConfigError):
        _apply_override(load_config("configs/xsec_4h.toml"), f"cost.{key}={value}")


def test_only_a_run_with_impact_is_a_new_experiment():
    base = load_config("configs/xsec_4h.toml")

    def changed(**values):
        cfg = copy.deepcopy(base)
        cfg.cost = replace(cfg.cost, **values)
        return cfg

    # The value already in the ledger.
    assert config_hash(base) == "3d7c17a06847"
    assert config_hash(changed(capital_usd=5e6)) == config_hash(base)
    assert config_distance(changed(capital_usd=5e6), base) == (0, [])

    on = changed(impact_coef=1)
    assert config_hash(on) != config_hash(base)
    assert config_hash(on) == config_hash(changed(impact_coef=1.0))
    assert config_hash(changed(impact_coef=1.0, capital_usd=5e6)) != config_hash(on)
    assert config_distance(on, base) == (1, ["cost.impact_coef"])


def test_the_real_ledger_still_counts_the_same():
    runs = load_runs("runs")
    if not runs:
        pytest.skip("no ledger in this checkout")
    before = [r for r in runs if not r.config.get("cost.impact_coef")]
    assert count_trials(before) == 232


# ---------------------------------------------------------------------------
# The rest of the pipeline passes it on
# ---------------------------------------------------------------------------

def test_benchmarks_and_the_cost_table_keep_impact_on():
    from nullres.api import _cost_sensitivity

    book, panel = random_book(1)
    names = {"S0": "BTCUSDT"}
    book = book.rename(columns=names)
    panel = replace(panel, **{
        f.name: getattr(panel, f.name).rename(columns=names) for f in fields(panel)
        if f.name in ("ret_next", "tradable", "funding", "adv_usd", "sigma_day")})
    cfg = load_config("configs/xsec_4h.toml")
    cfg.cost = IMPACT
    everything = pd.Series(True, index=panel.times)

    for result in benchmarks(panel, IMPACT, rebalance=10).values():
        assert result.impact.sum() > 0

    table = _cost_sensitivity(cfg, panel, {2: book}, (2,), everything, panel.times, 10)
    for _, row in table.iterrows():
        cost = replace(IMPACT, slippage_bps=row["slippage_bps"])
        expected = summarize(backtest_panel(book, panel, cost, rebalance=10), 2_190)
        assert row["k=2"] == expected["sharpe"]


def test_the_panel_controls_carry_every_field(monkeypatch):
    import nullres.crosssec as C
    from nullres.panelaudit import shuffled_label_auc, survivors_only_auc

    panel = load(monkeypatch, panel_bars())
    dead = panel.symbols[-1]
    panel.delisted = {dead: panel.times[-1]}
    seen = []
    monkeypatch.setattr(C, "fit_predict_panel", lambda p, cfg, verbose: (
        seen.append(p), (None, [{"auc": 0.5}]))[1])
    shuffled_label_auc(panel, None)
    survivors_only_auc(panel, None)
    for name in ("adv_usd", "sigma_day", "adverse_up", "adverse_down"):
        assert getattr(seen[0], name).equals(getattr(panel, name))
        assert getattr(seen[1], name).equals(getattr(panel, name).drop(columns=dead))


def test_xsec_reports_and_records_what_was_paid(monkeypatch, tmp_path):
    """`api.xsec` end to end, with impact on and off."""
    import nullres.crosssec as C
    from nullres import api

    panel = load(monkeypatch, panel_bars())
    monkeypatch.setattr(C, "load_panel", lambda *a, **k: panel)
    monkeypatch.chdir(tmp_path)

    def run(**cost):
        cfg = make_cfg()
        cfg.cost = replace(cfg.cost, **cost)
        result = api.xsec(cfg, symbols=SYMBOLS, top_k=2, rebalance=7, verbose=False)
        newest = max((tmp_path / "runs").glob("*.json"),
                     key=lambda p: p.stat().st_mtime_ns)
        return result, report.xsec_body(result), json.loads(newest.read_text())

    off, text, record = run()
    assert "Average slippage" not in text and "mpact" not in text
    assert "paid_slippage_bps" not in record["metrics"]["longshort_k2"]

    on, text, record = run(impact_coef=0.5, capital_usd=1_000.0)
    paid = on.books["longshort_k2"]["paid_slippage_bps"]
    assert paid > on.cfg.cost.slippage_bps
    assert record["metrics"]["longshort_k2"]["paid_slippage_bps"] == paid
    assert "0.5 x daily volatility" in text and "1,000 USD" in text
    assert f"{'longshort_k2':<18}{paid:>7.1f}bps" in text
    assert on.books["longshort_k2"]["sharpe"] < off.books["longshort_k2"]["sharpe"]


def test_a_book_that_never_traded_paid_nothing():
    panel = make_panel(still("A"))
    metrics = {"idle": summarize(
        backtest_panel(pd.DataFrame({"A": 0.0}, index=panel.times), panel, IMPACT),
        2_190)}
    assert metrics["idle"]["paid_slippage_bps"] is None
    assert "no trades" in "\n".join(report._impact_block(IMPACT, metrics))
