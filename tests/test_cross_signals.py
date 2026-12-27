"""Cross-sectional rule signals: values by hand, timing and causality.

Synthetic data only: the definitions are pre-registered.
"""

import numpy as np
import pandas as pd
import pytest

from nullres import rulebattery
from nullres.crosssec import Panel, panel_positions
from nullres.errors import ConfigError
from nullres.strategies.cross import (
    CROSS_RULES, carry, cross_scores, momentum, relative_strength, reversal,
)
from tests import test_xrule as synthetic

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
    strength, bounce = CROSS_RULES["relative_strength"], CROSS_RULES["reversal"]
    assert strength.primary == {"lookback_days": 30, "skip_days": 1, "beta_days": 60}
    assert strength.grid == tuple({**strength.primary, "lookback_days": d}
                                  for d in (14, 30, 60))
    assert bounce.primary == {"lookback_days": 3, "vol_days": 30}
    assert bounce.grid == tuple({**bounce.primary, "lookback_days": d}
                                for d in (1, 3, 7))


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


def random_world(seed=0, n=600,
                 symbols=("A", "B", "C", "D", "E", "F", "BTCUSDT")):
    rng = np.random.default_rng(seed)
    closes = bars(n, symbols=symbols, freq="4h")
    closes *= np.exp(np.cumsum(rng.normal(0, 0.01, closes.shape), axis=0))
    funding = {}
    for s in symbols:
        events = every(8, 0.0, days=n // 6)
        events["funding_rate"] = rng.normal(0, 1e-4, len(events)).round(8)
        funding[s] = events
    return closes, funding, allow(closes)


@pytest.mark.parametrize("name", sorted(CROSS_RULES))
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


@pytest.mark.parametrize("name", sorted(CROSS_RULES))
def test_not_tradable_is_nan(name):
    closes, funding, tradable = random_world()
    tradable.iloc[500, 2] = False
    s = cross_scores(name, closes, funding, tradable, "4h")
    assert np.isnan(s[(closes.index[500], "C")])
    assert not np.isnan(s[(closes.index[501], "C")])


@pytest.mark.parametrize("name", sorted(CROSS_RULES))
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
        cross_scores("value", closes, {}, allow(closes), "1d")


# ---------------------------------------------------------------------------
# Relative strength and reversal
# ---------------------------------------------------------------------------

def small_panel(n=120, seed=4):
    rng = np.random.default_rng(seed)
    closes = bars(n, symbols=["BTCUSDT", "A", "B"])
    market = rng.normal(0.002, 0.02, n)
    closes["BTCUSDT"] = 100 * np.exp(np.cumsum(market))
    for coin, beta in (("A", 1.5), ("B", -0.5)):
        closes[coin] = 100 * np.exp(np.cumsum(beta * market + rng.normal(0, 0.03, n)))
    return closes


@pytest.mark.parametrize("lookback, skip", [(14, 1), (30, 1), (60, 1), (10, 0),
                                            (10, 5)])
def test_relative_strength_matches_a_loop(lookback, skip):
    closes = small_panel()
    got = relative_strength(closes, None, allow(closes), "1d",
                            lookback_days=lookback, skip_days=skip).unstack()
    ret = np.log(closes).diff().to_numpy()
    for j, coin in ((1, "A"), (2, "B")):
        want = np.full(len(closes), np.nan)
        for t in range(len(closes)):
            fit = slice(t - 59, t + 1)                   # 60 returns ending at t
            score = slice(t - skip - lookback + 1, t - skip + 1)
            if fit.start < 1 or score.start < 1:         # return 0 does not exist
                continue
            beta = np.polyfit(ret[fit, 0], ret[fit, j], 1)[0]
            residual = ret[score, j] - beta * ret[score, 0]
            want[t] = residual.sum() / (residual.std(ddof=1) * np.sqrt(lookback))
        assert np.isfinite(want).sum() > 40
        np.testing.assert_allclose(got[coin], want, rtol=1e-8, equal_nan=True)
        first = max(60, lookback + skip)                 # both windows must exist
        assert got[coin].iloc[:first].isna().all()
        assert got[coin].iloc[first:].notna().all()
    assert got["BTCUSDT"].isna().all()


@pytest.mark.parametrize("lookback", [1, 3, 7])
def test_reversal_matches_a_loop(lookback):
    closes = small_panel()
    got = reversal(closes, None, allow(closes), "1d", lookback_days=lookback).unstack()
    price = closes.to_numpy()
    for j, coin in enumerate(closes.columns):
        want = np.full(len(closes), np.nan)
        for t in range(30, len(closes)):
            noise = np.diff(np.log(price[t - 30:t + 1, j])).std(ddof=1)
            want[t] = -np.log(price[t, j] / price[t - lookback, j]) / (
                noise * np.sqrt(lookback))
        np.testing.assert_allclose(got[coin], want, rtol=1e-8, equal_nan=True)


def test_reversal_buys_the_loser_and_counts_days_on_4h_bars():
    closes = bars(200, symbols=["DOWN", "UP"], freq="4h")
    wiggle = np.tile([0.001, -0.001], 100)
    closes["DOWN"] = 100 * np.exp(wiggle - 0.002 * np.arange(200))
    closes["UP"] = 100 * np.exp(wiggle + 0.002 * np.arange(200))
    s = cross_scores("reversal", closes, None, allow(closes), "4h").unstack()
    assert (s["DOWN"].iloc[180:] > 0).all() and (s["UP"].iloc[180:] < 0).all()
    assert s.iloc[:180].isna().all().all()               # 30 days = 180 returns
    r = np.diff(np.log(closes["UP"].to_numpy()))
    assert s["UP"].iloc[-1] == pytest.approx(
        -r[-18:].sum() / (r[-180:].std(ddof=1) * np.sqrt(18)))


def test_an_exact_multiple_of_btc_is_nan_not_huge():
    closes = small_panel(200)
    closes.iloc[20:, 0] *= 20.0                          # a huge bar in BTC
    log_btc = np.log(closes["BTCUSDT"])
    closes["A"] = np.exp(2.0 * log_btc - 3.0)
    closes["B"] = closes["BTCUSDT"] * 0.01
    for lookback in (14, 30, 60):
        s = relative_strength(closes, None, allow(closes), "1d",
                              lookback_days=lookback)
        assert s.isna().all()


def test_flat_prices_have_no_score():
    closes = small_panel(150)
    closes["A"] = 7.0
    closes["B"] = 100 * np.exp(0.01 * np.arange(150))    # drift without noise
    assert reversal(closes, None, allow(closes), "1d").unstack()[["A", "B"]] \
        .isna().all().all()
    s = relative_strength(closes, None, allow(closes), "1d").unstack()
    assert s["A"].isna().all()
    flat_market = small_panel(150)
    flat_market["BTCUSDT"] = 50.0                        # beta is undefined
    assert relative_strength(flat_market, None, allow(flat_market), "1d").isna().all()


@pytest.mark.parametrize("name", ["relative_strength", "reversal"])
def test_a_coin_gone_flat_after_wild_moves_has_no_score(name):
    """Rounding residue from the wild part must not pass for noise."""
    for seed in range(5):
        r = np.random.default_rng(seed).normal(0, 0.05, (1_000, 2))
        r[100], r[200] = 3.0, -4.0
        r[400:, 1] = 0.0
        closes = bars(1_000, symbols=["BTCUSDT", "A"], freq="4h")
        closes[:] = 100 * np.exp(np.cumsum(r, axis=0))
        s = cross_scores(name, closes, None, allow(closes), "4h").unstack()["A"]
        assert s.iloc[360:400].notna().all()
        assert s.iloc[400 + 360:].isna().all()


def test_a_rally_in_btc_is_momentum_but_not_relative_strength():
    rng = np.random.default_rng(1)
    n = 100
    market = rng.normal(0, 0.02, n)
    market[-35:] += 0.03                                 # BTC rallies
    closes = bars(n, symbols=["BTCUSDT", "BETA", "OWN"])
    closes["BTCUSDT"] = 100 * np.exp(np.cumsum(market))
    closes["BETA"] = 100 * np.exp(np.cumsum(2 * market + rng.normal(0, 0.005, n)))
    own = rng.normal(0, 0.01, n)
    own[-35:] += 0.02                                    # a trend of its own
    closes["OWN"] = 100 * np.exp(np.cumsum(own))
    last = closes.index[-1]
    m = momentum(closes, None, allow(closes), "1d").loc[last]
    s = relative_strength(closes, None, allow(closes), "1d").loc[last]
    assert m["BETA"] > 1.0 and m["BETA"] > m["OWN"] > 0
    assert abs(s["BETA"]) < 2 and s["OWN"] > 3 and s["OWN"] > s["BETA"]


@pytest.mark.parametrize("name", ["relative_strength", "reversal"])
def test_new_rules_are_point_in_time(name):
    closes, _, tradable = random_world()
    cut = 450
    rng = np.random.default_rng(9)
    other = closes.copy()
    other.iloc[cut + 1:] *= np.exp(rng.normal(0, 0.2, other.iloc[cut + 1:].shape))
    a = cross_scores(name, closes, None, tradable, "4h").unstack()
    b = cross_scores(name, other, None, tradable, "4h").unstack()
    pd.testing.assert_frame_equal(a.iloc[:cut + 1], b.iloc[:cut + 1],
                                  check_exact=True)
    moved = (a.iloc[cut + 1] - b.iloc[cut + 1]).drop(
        "BTCUSDT" if name == "relative_strength" else [])
    assert (moved.abs() > 0).all()


@pytest.mark.parametrize("name, needed", [("relative_strength", 60),
                                          ("reversal", 30)])
def test_a_missing_bar_blanks_every_window_that_holds_it(name, needed):
    closes = small_panel(160)
    closes.iloc[80, 1] = np.nan
    s = cross_scores(name, closes, None, allow(closes.ffill()), "1d").unstack()
    assert not np.isnan(s["A"].iloc[79])
    # Two returns are lost, those of bars 80 and 81.
    assert s["A"].iloc[80:81 + needed].isna().all()
    assert s["A"].iloc[81 + needed:].notna().all()
    assert s["B"].iloc[needed:].notna().all()
    short = small_panel(needed)
    assert cross_scores(name, short, None, allow(short), "1d").isna().all()


def test_a_missing_btc_bar_blanks_relative_strength_for_everyone():
    closes = small_panel(160)
    closes.iloc[80, 0] = np.nan
    s = relative_strength(closes, None, allow(closes.ffill()), "1d").unstack()
    assert s[["A", "B"]].iloc[80:141].isna().all().all()
    assert s[["A", "B"]].iloc[141:].notna().all().all()


def test_relative_strength_needs_btc():
    closes, _, tradable = random_world(symbols=("A", "B"))
    with pytest.raises(ConfigError, match="BTCUSDT"):
        cross_scores("relative_strength", closes, None, tradable, "4h")


@pytest.mark.parametrize("name, params, interval", [
    ("relative_strength", {"lookback_days": 14, "beta_days": 60}, "3d"),
    ("relative_strength", {"skip_days": 0.1}, "4h"),
    ("relative_strength", {"beta_days": 60.1}, "4h"),
    ("reversal", {"lookback_days": 1}, "3d"),
    ("reversal", {"vol_days": 30.1}, "4h"),
])
def test_new_windows_must_be_whole_bars(name, params, interval):
    closes = bars(10, symbols=["BTCUSDT", "A"], freq=interval.replace("d", "D"))
    with pytest.raises(ConfigError, match="whole number"):
        cross_scores(name, closes, None, allow(closes), interval, params)


@pytest.mark.parametrize("name", ["relative_strength", "reversal"])
def test_new_rules_run_through_the_battery(name):
    bars_, funding = synthetic.world(seed=3)
    with pytest.MonkeyPatch.context() as patch:
        panel = synthetic.load(patch, bars_, funding)
    out = rulebattery.run_battery(panel, synthetic.make_cfg(), name, n_trials=9,
                                  verbose=False)
    assert out["verdict"] in ("KILLED", "INCONCLUSIVE", "SURVIVED")
    assert out["params"] == CROSS_RULES[name].primary
    assert len(out["grid"]) == rulebattery.VARIANTS and out["n_rebalances"] > 0
    assert out["positions"].to_numpy().any()
    if name == "relative_strength":
        assert not out["positions"]["BTCUSDT"].to_numpy().any()
