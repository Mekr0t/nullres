"""The simulator must account for money the way an exchange does.

The old engine multiplied weights by LOG returns, summed them and exponentiated.
That is exact for a single 1x long and wrong for everything else, always in the
flattering direction for a short: +50% against it cost 33%, and nothing could
ever cost everything. Every expected number here is worked out by hand or by a
plain bar-by-bar loop that shares no code with the engine.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nullres import report
from nullres.backtest.engine import RUIN_EQUITY, backtest, restrict
from nullres.backtest.metrics import by_period, format_table, summarize
from nullres.config import CostConfig, MarginConfig, load_config
from nullres.crosssec import Panel, _settled_funding, backtest_panel, benchmarks
from nullres.errors import ConfigError

FREE = CostConfig(fee_bps=0.0, slippage_bps=0.0)
TWELVE = CostConfig(fee_bps=10.0, slippage_bps=2.0)
NO_MARGIN = MarginConfig(enabled=False)


def make_bars(opens, high=None, low=None):
    """Bars that do not move between open and close unless told to."""
    opens = np.asarray(opens, dtype=float)
    return pd.DataFrame(
        {"open": opens, "high": opens if high is None else high,
         "low": opens if low is None else low, "close": opens,
         "volume": 1.0, "trades": 1.0},
        index=pd.date_range("2022-01-01", periods=len(opens), freq="4h"))


def make_panel(prices: dict, funding=None, up=None, down=None) -> Panel:
    """`prices` are opens. Row t of the rest describes holding position[t]."""
    opens = pd.DataFrame(prices, dtype=float)
    opens.index = pd.date_range("2022-01-01", periods=len(opens), freq="4h")
    log_open = np.log(opens)

    def frame(values):
        out = pd.DataFrame(0.0, index=opens.index, columns=opens.columns)
        for (row, symbol), value in (values or {}).items():
            out.loc[opens.index[row], symbol] = value
        return out

    return Panel(features=pd.DataFrame(), y=pd.Series(dtype=float),
                 ret_next=log_open.shift(-2) - log_open.shift(-1),
                 tradable=opens.notna(), funding=frame(funding),
                 times=opens.index, horizon=1, symbols=list(opens.columns),
                 adverse_up=None if up is None else frame(up),
                 adverse_down=None if down is None else frame(down))


def through_both(opens, weight, cost=FREE, **kwargs):
    """The same constant position through the single-asset and the panel path."""
    bars = make_bars(opens)
    single = backtest(bars, pd.Series(weight, index=bars.index), cost, **kwargs)
    panel = make_panel({"A": opens})
    book = backtest_panel(pd.DataFrame({"A": weight}, index=panel.times), panel,
                          cost, **kwargs)
    return single, book


# ---------------------------------------------------------------------------
# P&L
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("move,expected", [
    (-0.50, 0.50), (0.50, -0.50), (1.00, None), (2.00, None)])
def test_a_1x_short_pays_what_a_linear_contract_pays(move, expected):
    """The table from the review. It read +100%, -33%, -50% and -67%."""
    for result in through_both([100, 100, 100 * (1 + move), 100 * (1 + move)], -1.0):
        metrics = summarize(result, 2_190)
        if expected is None:
            assert metrics["liquidated"] == result.returns.index[0]
            assert metrics["total_return"] == -1.0
        else:
            assert metrics["liquidated"] is None
            assert metrics["total_return"] == pytest.approx(expected)


def test_a_1x_long_is_the_price_ratio():
    """The one case the old engine had right must not move, fee included."""
    rng = np.random.default_rng(0)
    opens = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, 500)))
    for result in through_both(opens, 1.0, TWELVE):
        assert result.equity.iloc[-1] == pytest.approx(
            (1 - 0.0012) * opens[-1] / opens[1], rel=1e-12)
        assert np.allclose(result.position, 1.0)


def test_two_assets_against_a_ledger_worked_out_by_hand():
    """Drift, a scheduled rebalance and costs, in units of starting equity.

    100bps per side. Long A and short B at 0.5 each, rebalanced every 2 bars.

      bar 0  trade 0.5 + 0.5 = 1.0 x equity 1       equity 0.99
             A +20%, B +10%: contracts 0.495 -> 0.594, -0.495 -> -0.5445
             P&L 0.099 - 0.0495                     equity 1.0395
      bar 1  no trade
             A -10%, B flat: 0.594 -> 0.5346
             P&L -0.0594                            equity 0.9801
      bar 2  back to +/-0.49005: trades 0.04455 + 0.05445 = 0.099
             fee 0.00099                            equity 0.97911
             A flat, B -20%: -0.489555 -> -0.391644
             P&L +0.097911                          equity 1.077021
    """
    panel = make_panel({"A": [100, 100, 120, 108, 108, 108],
                        "B": [50, 50, 55, 55, 44, 44]})
    book = pd.DataFrame({"A": 0.5, "B": -0.5}, index=panel.times)
    result = backtest_panel(book, panel, CostConfig(100.0, 0.0), rebalance=2)

    assert result.equity.iloc[:3].tolist() == pytest.approx(
        [1.0395, 0.9801, 1.077021], rel=1e-12)
    assert result.turnover.iloc[:3].tolist() == pytest.approx(
        [1.0, 0.0, 0.099 / 0.9801], rel=1e-12)
    # Held after the fill: on target, then drifted, then on target again.
    assert result.position.iloc[:3].tolist() == pytest.approx(
        [1.0, (0.594 + 0.5445) / 1.0395, 1.0], rel=1e-12)
    assert np.exp(result.cost.iloc[:3]).tolist() == pytest.approx(
        [1 / 0.99, 1.0, 0.9801 / 0.97911], rel=1e-12)
    assert np.allclose(result.cost, result.gross - result.returns)


def test_a_constant_target_is_traded_once():
    """Weights held constant for free are a rebalance every bar, unpaid."""
    rng = np.random.default_rng(1)
    prices = {s: 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 60))) for s in "AB"}
    panel = make_panel(prices)
    book = pd.DataFrame({"A": 0.5, "B": -0.5}, index=panel.times)

    drifting = backtest_panel(book, panel, TWELVE)
    assert drifting.n_trades == 1
    assert drifting.cost.iloc[1:].abs().max() < 1e-15
    assert drifting.position.iloc[1:].std() > 0, "notional must follow the price"

    scheduled = backtest_panel(book, panel, TWELVE, rebalance=10)
    assert np.flatnonzero(scheduled.turnover > 1e-12).tolist() == [
        0, 10, 20, 30, 40, 50]
    assert scheduled.position.iloc[::10].tolist() == pytest.approx([1.0] * 6)


def test_benchmarks_follow_their_own_schedules():
    rng = np.random.default_rng(2)
    panel = make_panel({s: 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 40)))
                        for s in ("BTCUSDT", "A", "B")})
    books = benchmarks(panel, TWELVE, rebalance=10)
    assert books["equal_weight"].n_trades == 4
    assert books["btc_only"].n_trades == books["static_vs_alts"].n_trades == 1


def naive_ledger(target, ret, funding, up, down, rate, schedule, maintenance):
    """One bar at a time, in contracts. Written to be read, not to be fast."""
    n, m = target.shape
    equity, held, out = 1.0, [0.0] * m, []
    for t in range(n):
        changed = t == 0 or any(target[t][i] != target[t - 1][i] for i in range(m))
        turnover = 0.0
        if changed or t % schedule == 0:
            traded = sum(abs(target[t][i] * equity - held[i]) for i in range(m))
            turnover = traded / equity
            equity -= traded * rate
            held = [target[t][i] * equity for i in range(m)]
        gross = sum(abs(h) for h in held)
        for i, h in enumerate(held):
            move = up[t][i] if h < 0 else down[t][i]
            stressed = gross - abs(h) + abs(h) * (1 + move)
            if h and equity + h * move <= maintenance * stressed:
                return out, t
        pnl = sum(h * ret[t][i] for i, h in enumerate(held))
        held = [h * (1 + ret[t][i]) for i, h in enumerate(held)]
        equity += pnl
        equity -= sum(h * funding[t][i] for i, h in enumerate(held))
        if equity <= maintenance * sum(abs(h) for h in held):
            return out, t
        out.append((equity, turnover))
    return out, None


def random_case(seed):
    """Leverage grows with the seed, so the later accounts die."""
    rng = np.random.default_rng(seed)
    n, m = 300, 4
    ret = rng.normal(0, 0.03, (n, m))
    target = (rng.normal(0, 0.1 * 1.6 ** seed, (n, m))
              * (rng.random((n, m)) < 0.8))
    changes = np.where(rng.random(n) < 0.1, np.arange(n), 0)
    return {"target": target[np.maximum.accumulate(changes)], "ret": ret,
            "funding": (rng.normal(0, 0.001, (n, m))
                        * (rng.random((n, m)) < 0.5)),
            "up": np.maximum(ret, 0) + 0.01, "down": np.minimum(ret, 0) - 0.01}


@pytest.mark.parametrize("seed", range(12))
def test_the_engine_agrees_with_a_bar_by_bar_ledger(seed):
    case = random_case(seed)
    panel = make_panel({s: [1.0] * len(case["ret"]) for s in "ABCD"})

    def frame(values):
        return pd.DataFrame(values, index=panel.times, columns=list("ABCD"))

    panel.ret_next, panel.funding = frame(np.log1p(case["ret"])), frame(case["funding"])
    panel.adverse_up, panel.adverse_down = frame(case["up"]), frame(case["down"])
    result = backtest_panel(frame(case["target"]), panel, TWELVE, rebalance=7)

    expected, ruin = naive_ledger(**case, rate=0.0012, schedule=7,
                                  maintenance=0.025)
    alive = len(expected)
    assert result.liquidated_at == (None if ruin is None else panel.times[ruin])
    assert np.allclose(result.equity.iloc[:alive], [e for e, _ in expected],
                       rtol=1e-10, atol=0)
    assert np.allclose(result.turnover.iloc[:alive], [x for _, x in expected],
                       rtol=1e-9, atol=1e-12)


def test_the_random_ledgers_cover_both_outcomes():
    """Otherwise the comparison above never exercised the margin rule."""
    ruined = [naive_ledger(**random_case(seed), rate=0.0012, schedule=7,
                           maintenance=0.025)[1] is not None
              for seed in range(12)]
    assert 0 < sum(ruined) < 12


# ---------------------------------------------------------------------------
# Margin and liquidation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("path", ["single", "panel"])
def test_a_wick_liquidates_although_the_close_recovers(path):
    """The account does not get to see the close."""
    opens = [100.0] * 6
    if path == "single":
        high = np.array(opens)
        high[3] = 196.0                       # +96% inside the bar held by row 2
        bars = make_bars(opens, high=high)
        short = pd.Series(-1.0, index=bars.index)
        result = backtest(bars, short, FREE)
        spared = backtest(bars, short, FREE, NO_MARGIN)
        long = backtest(bars, -short, FREE)
    else:
        panel = make_panel({"A": opens}, up={(2, "A"): 0.96}, down={})
        short = pd.DataFrame({"A": -1.0}, index=panel.times)
        result = backtest_panel(short, panel, FREE)
        spared = backtest_panel(short, panel, FREE, margin=NO_MARGIN)
        long = backtest_panel(-short, panel, FREE)

    assert result.liquidated_at == result.returns.index[2]
    assert result.equity.iloc[-1] == pytest.approx(RUIN_EQUITY)
    assert spared.liquidated_at is None and spared.equity.iloc[-1] == 1.0
    assert long.liquidated_at is None, "a spike is not adverse for a long"


def test_the_maintenance_rate_decides_where():
    """A 1x short: equity 1 - x against notional 1 + x, so x = 0.95 / 1.025."""
    line = 0.975 / 1.025
    for move, dies in ((line - 1e-6, False), (line + 1e-6, True)):
        panel = make_panel({"A": [1.0] * 4}, up={(1, "A"): move}, down={})
        book = pd.DataFrame({"A": -1.0}, index=panel.times)
        assert (backtest_panel(book, panel, FREE).liquidated_at is not None) is dies


def test_legs_are_stressed_one_at_a_time():
    """Two shorts each spiking 60% kill the book only if they do it together.

    A bar's high does not say when in the bar it was, so the coincidence is not
    assumed. One spike twice the size needs no coincidence.
    """
    def run(spikes):
        panel = make_panel({s: [1.0] * 5 for s in "ABCD"}, up=spikes, down={})
        book = pd.DataFrame({"A": -0.5, "B": -0.5, "C": 0.5, "D": 0.5},
                            index=panel.times) * 2
        return backtest_panel(book, panel, FREE).liquidated_at

    assert run({(1, "A"): 0.6, (1, "B"): 0.6}) is None
    assert run({(1, "A"): 1.2}) is not None
    assert run({(1, "C"): 1.2}) is None, "a spike in a long leg hurts nobody"


def test_without_excursions_only_the_end_of_the_bar_is_checked():
    panel = make_panel({"A": [1, 1, 1, 3, 1, 1]})
    book = pd.DataFrame({"A": -1.0}, index=panel.times)
    assert panel.adverse_up is None
    assert backtest_panel(book, panel, FREE).liquidated_at == panel.times[1]


def test_nothing_happens_after_ruin():
    """No positions, no trades, no costs, no funding, and nothing non-finite."""
    n = 40
    opens = [100.0] * 10 + [300.0] * 5 + [1.0] * (n - 15)
    panel = make_panel({"A": opens, "B": [100.0] * n},
                       funding={(t, "A"): 0.01 for t in range(n)})
    book = pd.DataFrame({"A": -1.0, "B": 1.0}, index=panel.times)
    book.iloc[20:] = [0.5, -0.5]
    result = backtest_panel(book, panel, TWELVE, rebalance=5)

    ruin = result.returns.index.get_loc(result.liquidated_at)
    assert ruin == 8
    for series in (result.returns, result.gross, result.cost, result.turnover,
                   result.position, result.open_notional):
        assert np.isfinite(series).all()
        assert (series.iloc[ruin + 1:] == 0).all()
    assert (result.equity.iloc[ruin:] <= RUIN_EQUITY * (1 + 1e-9)).all()
    assert np.allclose(result.cost, result.gross - result.returns)


@pytest.mark.parametrize("cost", [FREE, TWELVE, CostConfig(100.0, 100.0)])
def test_an_unlevered_long_survives_any_crash(cost):
    """It owes nothing. Only a fee booked as a debt could liquidate it."""
    opens = [100.0, 100.0, 100.0, 100.0 * 1e-7, 100.0 * 1e-7]
    for result in through_both(opens, 1.0, cost):
        assert result.liquidated_at is None
        assert result.returns.iloc[1] == pytest.approx(np.log(1e-7))
    panel = make_panel({s: opens for s in "ABC"})
    book = pd.DataFrame(1 / 3, index=panel.times, columns=list("ABC"))
    assert backtest_panel(book, panel, cost, rebalance=2).liquidated_at is None


def test_margin_off_still_ends_at_zero():
    """There is no rule under which an account with nothing left trades on."""
    bars = make_bars([100, 100, 199, 199, 250, 250])
    short = pd.Series(-1.0, index=bars.index)
    assert backtest(bars, short, FREE).liquidated_at == bars.index[0]
    assert backtest(bars, short, FREE, NO_MARGIN).liquidated_at == bars.index[2]


def test_fees_alone_can_ruin_an_account():
    bars = make_bars([100.0] * 5)
    result = backtest(bars, pd.Series(1_000.0, index=bars.index), TWELVE, NO_MARGIN)
    assert result.liquidated_at == bars.index[0]
    assert result.gross.iloc[0] == 0.0
    assert result.equity.iloc[-1] == pytest.approx(RUIN_EQUITY)


@pytest.mark.parametrize("rate", [-0.01, 1.0, 2.5])
def test_a_meaningless_maintenance_rate_is_refused(rate):
    with pytest.raises(ConfigError, match="maintenance_rate"):
        MarginConfig(maintenance_rate=rate)


# ---------------------------------------------------------------------------
# Measuring a dead account
# ---------------------------------------------------------------------------

@pytest.fixture
def ruined():
    """Two years of daily bars; the short dies in the first one."""
    rng = np.random.default_rng(3)
    opens = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, 730)))
    opens[200:] *= 3.0
    bars = make_bars(opens)
    bars.index = pd.date_range("2022-01-01", periods=730, freq="D")
    return backtest(bars, pd.Series(-1.0, index=bars.index), TWELVE)


@pytest.mark.parametrize("window", [
    slice(None), slice(100, 300), slice(198, 199), slice(400, 700),
    slice(500, 501)])
def test_summarize_reports_a_total_loss(ruined, window):
    """Also when the account died before the window opened.

    Inside such a window the equity curve is a flat line, which read as a
    strategy that did nothing at all.
    """
    mask = pd.Series(False, index=ruined.returns.index)
    mask.iloc[window] = True
    metrics = summarize(ruined, 365, n_trials=100, mask=mask)

    assert metrics["total_return"] == metrics["max_dd"] == metrics["cagr"] == -1.0
    assert metrics["liquidated"] == ruined.returns.index[198]
    assert metrics["sharpe"] < 0
    numbers = [v for k, v in metrics.items()
               if k not in ("liquidated", "ann_vol")]   # one bar has no volatility
    assert np.isfinite(numbers).all()


def test_a_ruin_after_the_window_is_not_part_of_it(ruined):
    mask = pd.Series(False, index=ruined.returns.index)
    mask.iloc[:100] = True
    metrics = summarize(ruined, 365, mask=mask)
    assert metrics["liquidated"] is None
    assert metrics["total_return"] > -0.5


def test_a_dead_year_is_not_a_quiet_one(ruined):
    """Skipping it would score the strategy as having sat the year out."""
    years = by_period(ruined, 365).set_index("period")
    assert list(years.index) == ["2022", "2023"]
    assert (years["total_return"] == -1.0).all()
    assert (years["sharpe"] < 0).all()


def test_the_window_pays_for_closing_what_it_holds():
    """And only for that: not for the funding or the trades of the next bar."""
    panel = make_panel({"A": [1, 1, 1, 1.5, 1.5, 1.5, 1.5]},
                       funding={(3, "A"): 0.01})
    window = pd.Series([True] * 3 + [False] * 4, index=panel.times)
    exits = pd.DataFrame({"A": [0.5] * 3 + [0.0] * 4}, index=panel.times)
    flips = pd.DataFrame({"A": [0.5] * 3 + [-2.0] * 4}, index=panel.times)
    stays = pd.DataFrame({"A": 0.5}, index=panel.times)

    # 0.5 contracts at 1.5 against equity 1.25, before the entry fee.
    held = 0.75 / 1.25
    for book in (exits, flips, stays):
        result = restrict(backtest_panel(book, panel, TWELVE), window)
        assert result.turnover.iloc[-1] == pytest.approx(held)
        assert result.cost.iloc[-1] == pytest.approx(-np.log(1 - 0.0012 * held))
        assert result.returns.iloc[-1] == pytest.approx(-result.cost.iloc[-1])


# ---------------------------------------------------------------------------
# Funding
# ---------------------------------------------------------------------------

def rates(times, values):
    return pd.DataFrame({"funding_rate": values},
                        index=pd.DatetimeIndex(times, name="ts"))


def test_a_settlement_belongs_to_whoever_holds_through_it():
    """position[t] is held over (open[t+1], open[t+2]]."""
    times = pd.date_range("2022-01-01", periods=8, freq="4h")
    at = pd.Timestamp("2022-01-01 16:00")                      # open of bar 4
    for stamp, row in ((at, 2),                                # its exit
                       (at + pd.Timedelta("7ms"), 2),          # archive jitter
                       (at - pd.Timedelta("7ms"), 2),
                       (at + pd.Timedelta("1h"), 3),
                       (at - pd.Timedelta("1h"), 2)):
        charged = _settled_funding(rates([stamp], [0.01]), times)
        assert charged[charged != 0].to_dict() == {times[row]: 0.01}, stamp


def test_settlements_are_summed_whatever_their_interval():
    times = pd.date_range("2022-01-01", periods=20, freq="4h")
    hourly = pd.date_range("2022-01-01", times[-1], freq="1h")
    charged = _settled_funding(rates(hourly, 0.001), times)
    assert np.allclose(charged.iloc[:-2], 0.004)
    # Nobody can hold before the second open or be measured after the last one.
    assert charged.sum() == pytest.approx(0.001 * (len(hourly) - 5))
    assert (charged.iloc[-2:] == 0).all()

    eight = _settled_funding(rates(times[::2], 0.001), times)
    assert eight.iloc[:4].tolist() == [0.001, 0.0, 0.001, 0.0], "not smeared"
    assert (_settled_funding(None, times) == 0).all()


def test_funding_is_charged_on_the_notional_it_finds():
    """Long pays, short receives, and a position that grew pays for its size."""
    prices = {"A": [1, 1, 2, 2, 2]}
    for weight, equity in ((1.0, 2 - 2 * 0.01), (-0.5, 0.5 + 1.0 * 0.01)):
        panel = make_panel(prices, funding={(0, "A"): 0.01})
        book = pd.DataFrame({"A": weight}, index=panel.times)
        result = backtest_panel(book, panel, FREE)
        assert result.equity.iloc[0] == pytest.approx(equity)
        assert np.exp(result.gross.iloc[0]) == pytest.approx(1 + weight), (
            "gross is before funding")
        unfunded = backtest_panel(book, panel, FREE, charge_funding=False)
        assert unfunded.cost.abs().sum() == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# A liquidated book is unmistakable
# ---------------------------------------------------------------------------

def test_the_results_table_names_the_dead(ruined):
    alive = summarize(backtest(make_bars([100.0] * 9),
                               pd.Series(1.0, index=make_bars([100.0] * 9).index),
                               FREE), 365)
    dead = summarize(ruined, 365)
    text = format_table({"fine": alive, "gone": dead})
    assert "LIQUIDATED: gone on 2022-07-18" in text
    assert "LIQUIDATED: fine" not in text and "-100.0%" in text
    assert "LIQUIDATED" not in format_table({"fine": alive})


def test_the_grids_and_the_cost_table_say_so_too():
    cells = pd.DataFrame({"sharpe": [1.0, -1.0],
                          "liquidated": [None, pd.Timestamp("2022-05-12")]})
    assert "1 of 2 cells" in "".join(report._dead_cells(cells))
    assert report._dead_cells(cells.iloc[:1]) == []

    table = pd.DataFrame([
        {"slippage_bps": 3.0, "k=2": 1.0, "static": 0.5, "liquidated": ""},
        {"slippage_bps": 50.0, "k=2": -1.0, "static": 0.4, "liquidated": "k=2"}])
    text = report._cost_table(SimpleNamespace(cost_sensitivity=table, ks=(2,)))
    assert "LIQUIDATED at 50bps: k=2" in text and "at 3bps" not in text


def test_the_cost_table_uses_the_schedule_and_the_margin_config():
    from nullres.api import _cost_sensitivity

    rng = np.random.default_rng(4)
    panel = make_panel({s: 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 80)))
                        for s in ("BTCUSDT", "A", "B")})
    book = pd.DataFrame({"BTCUSDT": 1.0, "A": -0.5, "B": -0.5}, index=panel.times)
    everything = pd.Series(True, index=panel.times)
    cfg = load_config("configs/xsec_4h.toml")

    table = _cost_sensitivity(cfg, panel, {2: book}, (2,), everything,
                              panel.times, 10)
    for _, row in table.iterrows():
        expected = summarize(
            backtest_panel(book, panel, CostConfig(5.0, row["slippage_bps"]),
                           rebalance=10), 2_190)
        assert row["k=2"] == pytest.approx(expected["sharpe"])
    assert (table["liquidated"] == "").all()

    cfg.margin.maintenance_rate = 0.6           # 2x gross cannot carry that
    table = _cost_sensitivity(cfg, panel, {2: book}, (2,), everything,
                              panel.times, 10)
    assert (table["liquidated"] == "k=2, static").all()


def dies_on(day, end="2024-02-29"):
    """A 1x short on daily bars whose price triples on `day`."""
    index = pd.date_range("2022-01-01", end, freq="D")
    rng = np.random.default_rng(5)
    opens = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, len(index))))
    opens[index >= day] *= 3.0
    bars = make_bars(opens)
    bars.index = index
    return bars


@pytest.mark.parametrize("day,end", [
    ("2024-02-09", "2024-02-29"),       # two months of 2024, under min_coverage
    ("2024-01-03", "2024-01-03"),       # 2024 is short AND the death is at its edge
])
def test_a_death_in_a_short_final_year_is_still_reported(day, end):
    """`min_coverage` used to drop the year the account died in."""
    bars = dies_on(day, end)
    result = backtest(bars, pd.Series(-1.0, index=bars.index), TWELVE)
    years = by_period(result, 365).set_index("period")

    last = str(result.liquidated_at.year)
    assert years.loc[last, "total_return"] == -1.0
    assert np.isfinite(years.loc[last, "sharpe"]) and years.loc[last, "sharpe"] < 0


def test_a_one_bar_year_can_be_the_one_that_kills():
    # The decision bar is 2024-01-01 and the window ends there.
    bars = dies_on("2024-01-03", "2024-01-10")
    result = backtest(bars, pd.Series(-1.0, index=bars.index), TWELVE)
    assert result.liquidated_at == pd.Timestamp("2024-01-01")
    mask = pd.Series(bars.index <= "2024-01-01", index=bars.index)
    years = by_period(result, 365, mask=mask).set_index("period")
    assert years.loc["2024", "total_return"] == -1.0
    assert years.loc["2024", "sharpe"] == pytest.approx(-np.sqrt(365))


def test_a_short_quiet_year_is_still_left_out():
    bars = dies_on("2030-01-01")
    result = backtest(bars, pd.Series(-1.0, index=bars.index), TWELVE)
    assert result.liquidated_at is None
    assert list(by_period(result, 365)["period"]) == ["2022", "2023"]


def stability_of(position, bars, monkeypatch, window=slice(None)):
    import nullres.robustness as robustness
    from nullres.strategies.base import Context

    cfg = load_config("configs/btc_1d.toml")
    mask = pd.Series(False, index=bars.index)
    mask.loc[window] = True
    ctx = Context(bars=bars, features=pd.DataFrame(index=bars.index),
                  label=pd.DataFrame(index=bars.index), cfg=cfg,
                  oos_mask=mask, verbose=False)
    real = robustness.build_strategy
    fixed = SimpleNamespace(
        positions=lambda _: pd.Series(position, index=bars.index).where(mask, 0.0))
    monkeypatch.setattr(robustness, "build_strategy", lambda name, params=None:
                        fixed if name == "fixed" else real(name, params))
    return robustness.period_stability(cfg, "fixed", ctx=ctx)


@pytest.mark.parametrize("day,end,window,periods", [
    ("2024-02-09", "2024-02-29", slice(None), ["2022", "2023", "2024"]),
    # Holding has too few active bars here to be scored at all...
    ("2024-01-03", "2024-01-03", slice(None), ["2022", "2023", "2024"]),
    # ...a single bar of the year here...
    ("2024-01-03", "2024-01-10", slice(None, "2024-01-01"),
     ["2022", "2023", "2024"]),
    # ...and nothing to compare with in any period here.
    ("2024-01-03", "2024-01-03", slice("2024-01-01", None), ["2024"]),
])
def test_the_stability_table_keeps_the_year_the_account_died(
        day, end, window, periods, monkeypatch):
    """The join onto buy & hold's years would drop it a second time."""
    from nullres.robustness import verdict

    table = stability_of(-1.0, dies_on(day, end), monkeypatch, window)
    assert list(table["period"]) == periods
    numbers = table.drop(columns="period")
    assert np.isfinite(numbers.to_numpy(dtype=float)).all()
    last = table.iloc[-1]
    assert last["total_return"] == -1.0 and last["excess_sharpe"] < 0

    cells = pd.DataFrame({"sharpe": [0.1, 0.2, 0.3]})
    others = pd.DataFrame({"symbol": ["A", "B"], "sharpe": 0.1, "vs_hold": 0.1})
    outcome, notes = verdict(cells, table, others)
    assert outcome != "SURVIVED" and "nan" not in " ".join(notes)


@pytest.mark.parametrize("day,end", [
    ("2024-02-09", "2024-02-29"), ("2024-01-03", "2024-01-03")])
def test_the_stability_benchmark_covers_the_same_bars(day, end, monkeypatch):
    """Too short for a Sharpe is not too short for a return."""
    table = stability_of(-1.0, dies_on(day, end), monkeypatch)
    assert table.iloc[-1]["total_return_hold"] > 1.0, "hold rode the tripling"


def test_a_strategy_that_never_trades_still_gets_every_year(monkeypatch):
    table = stability_of(0.0, dies_on("2030-01-01"), monkeypatch)
    assert list(table["period"]) == ["2022", "2023"]
    assert (table["sharpe"] == 0.0).all() and (table["n_trades"] == 0).all()
    assert (table["excess_sharpe"] == -table["sharpe_hold"]).all()
    assert table["n_trades"].dtype == "int64", "printed as a count, not as 0.0"


def test_the_robust_report_names_dead_years_and_dead_symbols():
    result = SimpleNamespace(
        cfg=load_config("configs/btc_4h.toml"), strategy="donchian", params={},
        grid=pd.DataFrame({"entry": [1, 1, 2, 2], "exit": [1, 2, 1, 2],
                           "sharpe": [0.1, 0.2, 0.3, 0.4], "total_return": 0.1,
                           "n_trades": 3, "liquidated": None}),
        grid_keys=["entry", "exit"], grid_kind="params", flip_rate=0.0,
        flip_pairs=4, benchmark_sharpe=0.1, verdict="KILLED", notes=[],
        symbols=["ETHUSDT", "SOLUSDT", "XRPUSDT"], transfer_start=None, record=None,
        stability=pd.DataFrame([
            {"period": "2023", "total_return": 0.1, "sharpe": 1.0, "n_trades": 1,
             "total_return_hold": 0.1, "sharpe_hold": 0.5, "excess_sharpe": 0.5},
            {"period": "2024", "total_return": -1.0, "sharpe": -2.0, "n_trades": 0,
             "total_return_hold": 2.0, "sharpe_hold": 1.0, "excess_sharpe": -3.0}]),
        transfer=pd.DataFrame([
            {"symbol": "ETHUSDT", "sharpe": -3.0, "total_return": -1.0,
             "n_trades": 2, "vs_hold": -3.0, "note": "LIQUIDATED 2022-05-12"},
            {"symbol": "SOLUSDT", "sharpe": 0.5, "total_return": 0.2,
             "n_trades": 2, "vs_hold": 0.1, "note": ""},
            {"symbol": "XRPUSDT", "sharpe": np.nan, "total_return": np.nan,
             "n_trades": 0, "vs_hold": np.nan, "note": "no archive"}]))
    lines = report.robust_body(result).splitlines()

    def line(start):
        return next(text for text in lines if text.strip().startswith(start))

    assert line("ETHUSDT").endswith("LIQUIDATED 2022-05-12")
    assert line("2024").endswith("LIQUIDATED")
    assert "LIQUIDATED" not in line("SOLUSDT") + line("2023")
    assert line("XRPUSDT").endswith("no archive")
