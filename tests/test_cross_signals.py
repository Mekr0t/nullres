"""Cross-sectional rule signals: values by hand, timing and causality."""

import numpy as np
import pandas as pd
import pytest

from nullres.crosssec import Panel, panel_positions
from nullres.errors import ConfigError
from nullres.strategies.cross import CROSS_RULES, carry, cross_scores, momentum

DAY = pd.Timedelta(days=1)


def bars(n, symbols=("A", "B"), freq="1D", start="2022-01-01"):
    idx = pd.date_range(start, periods=n, freq=freq)
    return pd.DataFrame(100.0, index=idx, columns=list(symbols))


def settlements(times, rates):
    return pd.DataFrame({"funding_rate": rates},
                        index=pd.DatetimeIndex(times).as_unit("ns"))


def every(hours, rate, start="2022-01-01", days=40):
    times = pd.date_range(start, periods=days * 24 // hours + 1, freq=f"{hours}h")
    return settlements(times, rate)


def allow(closes):
    return closes.notna()


def test_registry_holds_the_preregistered_definitions():
    assert CROSS_RULES["momentum"].primary == {"lookback_days": 30, "skip_days": 1}
    assert [p["lookback_days"] for p in CROSS_RULES["momentum"].grid] == [14, 30, 60]
    assert CROSS_RULES["carry"].primary == {"window_days": 7}
    assert [p["window_days"] for p in CROSS_RULES["carry"].grid] == [3, 7, 21]


def test_momentum_by_hand_with_skip():
    closes = bars(6, symbols=["A"])
    closes["A"] = [10.0, 20.0, 25.0, 40.0, 50.0, 1000.0]
    s = momentum(closes, None, allow(closes), "1d", lookback_days=3, skip_days=1)
    t = closes.index
    assert s.index.names == ["ts", "symbol"]
    assert s[(t[4], "A")] == pytest.approx(np.log(40 / 10))
    # The last bar's close is inside the skipped day and must not matter.
    assert s[(t[5], "A")] == pytest.approx(np.log(50 / 20))
    assert s.loc[t[:4]].isna().all()                     # short history


def test_momentum_primary_on_4h_bars_counts_days():
    closes = bars(200, symbols=["A"], freq="4h")
    closes["A"] = np.arange(1.0, 201.0)
    s = cross_scores("momentum", closes, None, allow(closes), "4h")
    # 1 day = 6 bars, 30 days = 180 bars.
    assert s[(closes.index[190], "A")] == pytest.approx(np.log(185 / 5))
    assert np.isnan(s[(closes.index[185], "A")])


def test_momentum_ranks_the_highest_past_return_first():
    closes = bars(5, symbols=["DOWN", "FLAT", "UP"])
    closes["DOWN"] = [100, 90, 80, 70, 60]
    closes["UP"] = [100, 110, 120, 130, 140]
    s = momentum(closes, None, allow(closes), "1d", lookback_days=3, skip_days=1)
    assert list(s.loc[closes.index[-1]].sort_values().index) == ["DOWN", "FLAT", "UP"]


def test_momentum_endpoints_are_not_forward_filled():
    closes = bars(10, symbols=["A"])
    closes.iloc[3, 0] = np.nan
    s = momentum(closes, None, pd.DataFrame(True, closes.index, closes.columns),
                 "1d", lookback_days=3, skip_days=1).xs("A", level="symbol")
    assert np.isnan(s.iloc[4]) and np.isnan(s.iloc[7])   # bar 3 is an endpoint
    assert s.iloc[5] == 0.0


def test_a_bar_missing_for_everyone_does_not_stretch_the_window():
    closes = bars(10, symbols=["A"])
    closes["A"] = np.arange(1.0, 11.0)
    holed = closes.drop(closes.index[5])
    s = momentum(holed, None, allow(holed), "1d", lookback_days=3, skip_days=1)
    assert s[(closes.index[8], "A")] == pytest.approx(np.log(8 / 5))
    assert len(s) == 9


def test_carry_by_hand_and_sign():
    closes = bars(5)
    funding = {
        "A": settlements(["2022-01-02 08:00", "2022-01-03 16:00", "2022-01-04 00:00"],
                         [0.001, 0.002, 0.004]),
        "B": settlements(["2022-01-03 08:00"], [-0.003]),
    }
    s = carry(closes, funding, allow(closes), "1d", window_days=2)
    # Bar 01-03 closes at 01-04 00:00: the window is (01-02 00:00, 01-04 00:00].
    now = s.loc[pd.Timestamp("2022-01-03")]
    assert now["A"] == pytest.approx(-(0.001 + 0.002 + 0.004) / 2)
    assert now["B"] == pytest.approx(0.003 / 2)
    assert now["B"] > now["A"]                           # high funding is shorted


def test_carry_needs_full_bars_and_a_settlement():
    closes = bars(12)
    closes.iloc[4, 0] = np.nan                           # A misses one bar
    funding = {"A": every(8, 0.0001),
               "B": settlements(["2022-01-02 08:00"], [0.001])}
    s = carry(closes, funding, pd.DataFrame(True, closes.index, closes.columns),
              "1d", window_days=3)
    a, b = s.xs("A", level="symbol"), s.xs("B", level="symbol")
    assert a.iloc[:2].isna().all() and not np.isnan(a.iloc[2])
    assert a.iloc[4:7].isna().all() and not np.isnan(a.iloc[7])
    assert b.iloc[2] == pytest.approx(-0.001 / 3)
    assert b.iloc[5:].isna().all()                       # nothing settled in window
    # No funding history at all is not the same as free.
    assert carry(closes, {}, allow(closes), "1d", window_days=3).isna().all()


def test_same_daily_cost_scores_equally_across_funding_intervals():
    closes = bars(120, symbols=["EIGHT", "ONE", "FOUR"], freq="4h")
    funding = {"EIGHT": every(8, 0.0008), "ONE": every(1, 0.0001),
               "FOUR": every(4, 0.0004)}
    s = carry(closes, funding, allow(closes), "4h", window_days=7)
    last = s.loc[closes.index[-1]]
    assert last["EIGHT"] == last["ONE"] == last["FOUR"]  # exact ties, no noise
    assert last["ONE"] == pytest.approx(-0.0024)


@pytest.mark.parametrize("jitter_ms", [-47, 0, 47])
def test_settlement_on_the_bar_close_is_known_at_that_close(jitter_ms):
    closes = bars(30, symbols=["A"], freq="4h")
    event = pd.Timestamp("2022-01-03 00:00")             # close of the 01-02 20:00 bar
    funding = {"A": settlements(
        ["2022-01-02 08:00", event + pd.Timedelta(milliseconds=jitter_ms)],
        [0.0, 0.007])}
    s = carry(closes, funding, allow(closes), "4h", window_days=1).xs("A", level="symbol")
    assert s[pd.Timestamp("2022-01-02 16:00")] == 0.0
    assert s[pd.Timestamp("2022-01-02 20:00")] == pytest.approx(-0.007)
    # One window later it has dropped out, jitter or not.
    assert s[pd.Timestamp("2022-01-03 16:00")] == pytest.approx(-0.007)
    assert np.isnan(s[pd.Timestamp("2022-01-03 20:00")])


def random_world(seed=0, n=600, symbols=("A", "B", "C", "D", "E", "F")):
    rng = np.random.default_rng(seed)
    closes = bars(n, symbols=symbols, freq="4h")
    closes *= np.exp(np.cumsum(rng.normal(0, 0.01, closes.shape), axis=0))
    funding = {}
    for s in symbols:
        events = every(8, 0.0, days=n // 6)
        events["funding_rate"] = rng.normal(0, 1e-4, len(events)).round(8)
        funding[s] = events
    return closes, funding, allow(closes)


@pytest.mark.parametrize("name", ["momentum", "carry"])
def test_rewriting_the_future_changes_nothing_at_or_before_t(name):
    closes, funding, tradable = random_world()
    base = cross_scores(name, closes, funding, tradable, "4h")

    cut = closes.index[400]
    closes2, tradable2 = closes.copy(), tradable.copy()
    closes2.loc[closes2.index > cut] *= 7.0
    closes2.loc[closes2.index > cut, "B"] = np.nan
    tradable2.loc[tradable2.index > cut] = False
    funding2 = {}
    for s, events in funding.items():
        events = events.copy()
        events.loc[events.index > cut + pd.Timedelta("4h"), "funding_rate"] = 0.5
        funding2[s] = events
    other = cross_scores(name, closes2, funding2, tradable2, "4h")

    past = base.index.get_level_values("ts") <= cut
    assert base[past].notna().any()
    pd.testing.assert_series_equal(base[past], other[past], check_exact=True)
    assert not base[~past].equals(other[~past])          # the rewrite did bite


@pytest.mark.parametrize("name", ["momentum", "carry"])
def test_not_tradable_is_nan(name):
    closes, funding, tradable = random_world()
    tradable.iloc[500, 2] = False
    s = cross_scores(name, closes, funding, tradable, "4h")
    assert np.isnan(s[(closes.index[500], "C")])
    assert not np.isnan(s[(closes.index[501], "C")])


@pytest.mark.parametrize("name", ["momentum", "carry"])
def test_scores_drive_a_dollar_neutral_book_through_a_delisting(name):
    closes, funding, _ = random_world()
    closes.loc[closes.index[450]:, "F"] = np.nan         # delisted
    tradable = allow(closes)
    s = cross_scores(name, closes, funding, tradable, "4h")
    assert s.xs("F", level="symbol").iloc[450:].isna().all()

    zeros = pd.DataFrame(0.0, closes.index, closes.columns)
    panel = Panel(features=pd.DataFrame(), y=pd.Series(dtype=float), ret_next=zeros,
                  tradable=tradable, funding=zeros, times=closes.index, horizon=12,
                  symbols=list(closes.columns))
    pos = panel_positions(s, panel, top_k=2, rebalance=42)

    assert np.allclose(pos.sum(axis=1), 0.0, atol=1e-12)
    assert np.allclose(pos.abs().sum(axis=1).iloc[420:], 2.0)
    assert (pos["F"].iloc[450:] == 0.0).all()
    first = s.loc[closes.index[420]].dropna().sort_values()
    assert (pos.loc[closes.index[420], first.index[-2:]] > 0).all()
    assert (pos.loc[closes.index[420], first.index[:2]] < 0).all()


@pytest.mark.parametrize("name, params, interval", [
    ("momentum", {"lookback_days": 14, "skip_days": 1}, "3d"),
    ("momentum", {"lookback_days": 1.1, "skip_days": 1}, "4h"),
    ("carry", {"window_days": 7}, "2d"),
    ("carry", {"window_days": 0}, "4h"),
])
def test_window_that_is_not_whole_bars_raises(name, params, interval):
    closes = bars(10, freq=interval.replace("d", "D"))
    with pytest.raises(ConfigError, match="whole number"):
        cross_scores(name, closes, {}, allow(closes), interval, params)


def test_unknown_rule_raises():
    closes = bars(3)
    with pytest.raises(ConfigError, match="unknown rule"):
        cross_scores("reversal", closes, {}, allow(closes), "1d")
