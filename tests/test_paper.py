"""Paper trading of carry_staggered, on a synthetic exchange. No network.

The start and the warm-up are moved inside the sample, which only tests may do.
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
import pytest
import requests

from nullres import paper as P
from nullres import report
from nullres.cli import main
from nullres.config import load_config
from nullres.crosssec import backtest_panel, load_rule_panel
from nullres.data.rest import BinanceRest, to_ms
from nullres.errors import DataUnavailableError, NullresError
from tests import test_xrule as tx

TIMES = pd.date_range("2022-01-01", periods=800, freq="4h", name="ts")
WARMUP = TIMES[0] + pd.Timedelta(weeks=8)       # in phase with TIMES[0]
START = WARMUP + pd.Timedelta(days=50)
FIRST = TIMES.get_loc(START)
TOP_N = 30                                      # of 36, so that coins can drop out
STEPS = 24                                      # bars walked one run at a time
DIES, DROPS = "C03USDT", "C05USDT"
REAL = P.WARMUP_START, P.PAPER_START           # read before any test moves them


def make_world(collapse=True):
    bars, funding = tx.world(times=TIMES)
    funding[DIES]["funding_rate"] = -0.003      # surely held long
    funding[DROPS]["funding_rate"] = 0.003      # surely held short
    bars[DIES] = bars[DIES].iloc[:FIRST + 12]
    if collapse:
        bars[DROPS].iloc[FIRST - 120:, bars[DROPS].columns.get_loc("volume")] *= 1e-6
    return bars, funding


class Exchange:
    """The five methods of `BinanceRest`, from frames, as of `self.now`."""

    def __init__(self, bars, funding):
        self.bars, self.rates = bars, funding
        self.now = TIMES[0]
        self.calls = 0
        self.broken = None                      # a symbol whose funding fails
        self.stale = None                       # a symbol short of its newest bar
        self.forming = False                    # also serve the unfinished bar

    def server_time(self):
        return self.now

    def _last(self):
        return (self.now - P.SETTLE).floor("4h") - P.BAR

    def symbols(self):
        self.calls += 1
        last = self._last()
        return {s: "TRADING" if last in b.index and b.at[last, "volume"] > 0
                else "SETTLING" for s, b in self.bars.items()}

    def klines(self, symbol, start_ms, end_ms):
        self.calls += 1
        if self.forming:
            end_ms += to_ms(pd.Timestamp(0) + P.BAR)
        b = self.bars[symbol]
        b = b[(b.index >= pd.Timestamp(start_ms, unit="ms"))
              & (b.index <= pd.Timestamp(end_ms, unit="ms"))]
        if symbol == self.stale:
            b = b.iloc[:-1]
        return [[to_ms(t), *row] for t, row in zip(b.index, b.to_numpy().tolist())]

    def funding(self, symbol, start_ms, end_ms):
        self.calls += 1
        if symbol == self.broken:
            raise DataUnavailableError("boom")
        rates = self.rates[symbol]["funding_rate"]
        return [[to_ms(t), float(r)] for t, r in rates.items()
                if start_ms <= to_ms(t) <= min(end_ms, to_ms(self.now))]

    def book(self):
        self.calls += 1
        last = self._last()
        return {s: [b.at[last, "close"] * 0.999, b.at[last, "close"] * 1.001]
                for s, b in self.bars.items() if last in b.index}


@pytest.fixture(autouse=True)
def moved(monkeypatch):
    monkeypatch.setattr(P, "PAPER_START", START)
    monkeypatch.setattr(P, "WARMUP_START", WARMUP)
    monkeypatch.setattr(P, "TOP_N", TOP_N)


def make_root(path):
    (path / "configs").mkdir(parents=True)
    (path / "data").mkdir()
    shutil.copy(tx.CONFIG, path / "configs" / "xrule_4h.toml")
    (path / "data" / "universe-um-4h-2021-12.txt").write_text("\n".join(tx.COINS))
    return path


@pytest.fixture
def root(tmp_path):
    return make_root(tmp_path / "root")


def go(root, exchange, bar, late=pd.Timedelta("3min")):
    """Run `late` after the close of the bar at position `bar` of TIMES."""
    exchange.now = TIMES[bar] + P.BAR + late
    return P.run(root, feed=exchange, clock=lambda: exchange.now)


def targets_of(root):
    journal, _ = P.read_journal(root)
    return {bar: line["weights"] for bar, line in journal.items()}


def backtest_pass(root, bars, funding):
    """The research path: the archive loaders, the whole sample, one pass."""
    cfg = load_config(root / P.CONFIG)
    with pytest.MonkeyPatch.context() as patch:
        tx.stub(patch, bars, funding)
        panel = load_rule_panel(cfg, tx.COINS, verbose=False, top_n=TOP_N)
    return cfg, panel, P.decisions(cfg, panel)


def assert_same_targets(root, book, bars):
    journal = targets_of(root)
    assert list(journal) == list(TIMES[bars])
    for bar, weights in journal.items():
        row = book.loc[bar]
        assert weights.keys() == set(row.index[row.abs() > P.SAME_WEIGHT]), bar
        np.testing.assert_allclose([weights[s] for s in weights],
                                   row[list(weights)], rtol=0, atol=P.SAME_WEIGHT)


@pytest.fixture(scope="module")
def walked(tmp_path_factory):
    """One run per bar over four days, each seeing only what had closed."""
    root = make_root(tmp_path_factory.mktemp("walk") / "root")
    bars, funding = make_world()
    exchange = Exchange(bars, funding)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(P, "PAPER_START", START)
        patch.setattr(P, "WARMUP_START", WARMUP)
        patch.setattr(P, "TOP_N", TOP_N)
        results = [go(root, exchange, i) for i in range(FIRST, FIRST + STEPS)]
    return root, bars, funding, results


def test_bar_by_bar_is_the_backtest(walked):
    root, bars, funding, results = walked
    assert all(len(r.written) == 1 and r.written[0]["on_time"] for r in results)
    assert not any(r.mismatches or r.revisions for r in results)
    cfg, panel, book = backtest_pass(root, bars, funding)
    assert_same_targets(root, book, range(FIRST, FIRST + STEPS))

    # The hard cases happen inside the window.
    held = book.loc[TIMES[FIRST]:TIMES[FIRST + STEPS - 1]]
    assert held[DIES].iloc[0] > 0 and held[DIES].iloc[-1] == 0
    assert held[DROPS].iloc[0] < 0 and held[DROPS].iloc[-1] == 0
    assert panel.tradable[DROPS].iloc[FIRST] and not panel.tradable[DROPS].iloc[FIRST + STEPS - 1]

    # The account is the engine's, on the same bars.
    whole = backtest_panel(book, panel, cfg.cost, rebalance=6, margin=cfg.margin)
    paper_panel = P.build_panel(cfg, tx.COINS, P.Store(root / P.DATA_DIR), TIMES[FIRST + STEPS - 1])
    result, positions = P.account(cfg, paper_panel, P.read_journal(root)[0])
    assert positions.index.equals(pd.DatetimeIndex(TIMES[FIRST:FIRST + STEPS - 2]))
    np.testing.assert_allclose(result.returns, whole.returns.loc[positions.index],
                               rtol=1e-9, atol=1e-13)


def test_a_start_out_of_phase_would_not_match(root, monkeypatch):
    """Why the warm-up is whole weeks after the first bar of the backtest."""
    bars, funding = make_world()
    _, _, book = backtest_pass(root, bars, funding)
    monkeypatch.setattr(P, "WARMUP_START", WARMUP + pd.Timedelta("4h"))
    go(root, Exchange(bars, funding), FIRST + 30)
    with pytest.raises(AssertionError):
        assert_same_targets(root, book, range(FIRST, FIRST + 31))


def test_the_constants_that_fix_the_experiment():
    warmup, start = REAL
    cfg = load_config(tx.CONFIG)
    assert start == pd.Timestamp("2027-01-01") and warmup == pd.Timestamp("2026-09-30")
    assert (warmup - pd.Timestamp(cfg.data.start)) % pd.Timedelta(weeks=1) == pd.Timedelta(0)
    assert start - warmup >= pd.Timedelta(days=30 + 7 + 7)


def test_late_runs_give_the_same_targets_and_say_they_were_late(root, walked):
    _, bars, funding, _ = walked
    exchange = Exchange(bars, funding)
    go(root, exchange, FIRST + 3)
    result = go(root, exchange, FIRST + 12, late=pd.Timedelta("31min"))
    assert not any(line["on_time"] for line in result.written)
    result = go(root, exchange, FIRST + STEPS - 1)
    assert [line["on_time"] for line in result.written] == [False] * (STEPS - 14) + [True]
    assert not result.mismatches
    walked_targets = targets_of(walked[0])
    mine = targets_of(root)
    assert mine.keys() == walked_targets.keys()
    for bar, weights in mine.items():
        assert weights == pytest.approx(walked_targets[bar], abs=P.SAME_WEIGHT)
    # Quotes belong to on-time decisions only.
    lines = P.read_journal(root)[0].values()
    assert all((line["quotes"] is not None) == line["on_time"] for line in lines)


def test_a_second_run_changes_nothing_and_a_torn_line_is_survived(root):
    bars, funding = make_world()
    exchange = Exchange(bars, funding)
    go(root, exchange, FIRST + 5)
    journal = (root / P.JOURNAL).read_bytes()
    stored = (P.Store(root / P.DATA_DIR).path("bars", "BTCUSDT")).read_bytes()
    assert go(root, exchange, FIRST + 5).written == []
    assert (root / P.JOURNAL).read_bytes() == journal
    assert P.Store(root / P.DATA_DIR).path("bars", "BTCUSDT").read_bytes() == stored

    torn = journal[:-40]                        # the last write was cut short
    (root / P.JOURNAL).write_bytes(torn)
    result = go(root, exchange, FIRST + 5)
    assert result.damaged_lines == 1 and len(result.written) == 1
    after = (root / P.JOURNAL).read_bytes()
    assert after.startswith(torn + b"\n")
    assert list(P.read_journal(root)[0]) == list(TIMES[FIRST:FIRST + 6])
    assert P.read_journal(root)[1] == 1
    assert "damaged lines     1" in report.format_paper(
        P.report(root, clock=lambda: exchange.now))


def test_two_runs_at_once_are_refused(root):
    exchange = Exchange(*make_world())
    with P.single_run(root / P.DATA_DIR / "run.lock"):
        with pytest.raises(NullresError, match="another paper run"):
            go(root, exchange, FIRST)
    assert not (root / P.JOURNAL).exists()
    assert len(go(root, exchange, FIRST).written) == 1


@pytest.mark.parametrize("fault", ["broken", "stale"])
def test_an_incomplete_answer_journals_and_stores_nothing(root, fault):
    exchange = Exchange(*make_world())
    setattr(exchange, fault, "C20USDT")
    with pytest.raises(DataUnavailableError, match="boom|C20USDT has no bar"):
        go(root, exchange, FIRST + 2)
    assert not (root / P.JOURNAL).exists()
    assert not (root / P.DATA_DIR / "bars").exists()


def test_a_trading_coin_without_its_due_funding_aborts(root):
    bars, funding = make_world()
    funding["C20USDT"] = funding["C20USDT"].loc[:TIMES[FIRST - 6]]
    with pytest.raises(DataUnavailableError, match="C20USDT has no funding since"):
        go(root, Exchange(bars, funding), FIRST + 2)


def test_a_forming_bar_is_ignored(root):
    exchange = Exchange(*make_world())
    exchange.forming = True
    result = go(root, exchange, FIRST + 2)
    assert result.newest_bar == TIMES[FIRST + 2]
    assert max(P.Store(root / P.DATA_DIR).read("bars", "BTCUSDT")) == to_ms(TIMES[FIRST + 2])


def test_a_revised_value_is_reported_and_the_first_one_kept(root):
    bars, funding = make_world()
    exchange = Exchange(bars, funding)
    go(root, exchange, FIRST + 2)
    old = float(bars["C10USDT"]["close"].iloc[FIRST + 2])
    bars["C10USDT"].iloc[FIRST + 2, 3] = old * 1.0001
    result = go(root, exchange, FIRST + 3)
    assert [(r["symbol"], r["kind"]) for r in result.revisions] == [("C10USDT", "bars")]
    store = P.Store(root / P.DATA_DIR)
    assert store.read("bars", "C10USDT")[to_ms(TIMES[FIRST + 2])][4] == old
    assert go(root, exchange, FIRST + 3).revisions == []      # recorded once
    assert len(store.revisions()) == 1
    assert "DATA REVISED" in report.format_paper(result)


def test_a_journal_that_no_longer_follows_from_the_data_is_reported(root):
    exchange = Exchange(*make_world())
    go(root, exchange, FIRST + 2)
    path = root / P.JOURNAL
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    lines[0]["weights"][DIES] -= 0.01
    text = "".join(json.dumps(line) + "\n" for line in lines)
    path.write_text(text)
    result = go(root, exchange, FIRST + 2)
    assert [m["coins"] for m in result.mismatches] == [["C03USDT"]]
    assert path.read_text() == text
    assert "MISMATCH: 1" in report.format_paper(result)


def test_before_the_first_bar_has_closed_nothing_is_asked(root):
    class Silent:
        def __getattr__(self, name):
            raise AssertionError(f"asked for {name}")

    now = START + P.BAR - pd.Timedelta("1s")
    result = P.run(root, feed=Silent(), clock=lambda: now)
    assert not result.started and not (root / P.DATA_DIR).exists()
    assert "has not started" in report.format_paper(result)
    assert "has not started" in report.format_paper(P.report(root, clock=lambda: now))


def test_check_compares_the_feed_with_the_archive(root, monkeypatch):
    bars, funding = make_world()
    exchange = Exchange(bars, funding)
    exchange.now = TIMES[-1] + P.BAR
    monkeypatch.setattr(P, "CHECK_SYMBOLS", ("BTCUSDT", "C01USDT"))
    monkeypatch.setattr(P, "CHECK_MONTH", "2022-02")
    monkeypatch.setattr(P, "load_binance",
                        lambda symbol, *a, **k: bars[symbol].loc["2022-02"])
    monkeypatch.setattr(P, "load_funding",
                        lambda symbol, *a, **k: funding[symbol].loc["2022-02"])
    rows = P.check(root, feed=exchange, clock=lambda: exchange.now).rows
    assert len(rows) == 4 and all(r["match"] for r in rows)

    served = {s: b.copy() for s, b in bars.items()}
    served["C01USDT"].loc["2022-02-03 04:00", "close"] *= 1.0001
    exchange.bars = served
    rows = P.check(root, feed=exchange, clock=lambda: exchange.now).rows
    assert [(r["symbol"], r["kind"], r["differ"]) for r in rows if not r["match"]] == [
        ("C01USDT", "bars", 1)]


def test_the_command_line(monkeypatch, capsys):
    monkeypatch.setattr(P, "PAPER_START", pd.Timestamp("2200-01-01"))
    monkeypatch.setattr(requests.Session, "get", lambda *a, **k: pytest.fail("asked"))
    assert main(["paper", "run"]) == 0
    assert "2200-01-01 04:00 UTC" in capsys.readouterr().out


def test_report_and_a_snapshot_that_fails(root):
    exchange = Exchange(*make_world())
    go(root, exchange, FIRST)
    good = exchange.book

    def no_book():
        raise DataUnavailableError("no book")

    exchange.book = no_book
    line, = go(root, exchange, FIRST + 1).written
    assert line["on_time"] and line["quotes"] is None
    exchange.book = good
    for i in range(FIRST + 2, FIRST + 8):
        go(root, exchange, i)
    out = P.report(root, clock=lambda: exchange.now)
    assert (out.decisions, out.on_time, out.days) == (8, 8, 1.0)
    assert out.execution["snapshots_missing"] == 1
    assert out.execution["half_spread_bps"] == pytest.approx(10.0)
    assert out.execution["drift_bps"] is not None
    assert out.equity - 1 == pytest.approx(sum(out.sources.values()))
    assert out.sharpe is None and not out.mismatches
    text = report.format_paper(out)
    assert "not shown before 90 days" in text and "Paper only" in text


def test_a_liquidation_ends_the_account(root):
    bars, funding = make_world(collapse=False)
    for column, factor in (("high", 60), ("close", 60)):
        bars[DROPS].iloc[FIRST + 3, bars[DROPS].columns.get_loc(column)] *= factor
    bars[DROPS].iloc[FIRST + 4:, :4] *= 60
    exchange = Exchange(bars, funding)
    go(root, exchange, FIRST + 12)
    out = P.report(root, clock=lambda: exchange.now)
    assert out.liquidated_at == TIMES[FIRST + 2]
    assert out.equity < 1e-5
    assert "LIQUIDATED" in report.format_paper(out)


# ---------------------------------------------------------------------------
# The REST client
# ---------------------------------------------------------------------------

class Response:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self.body, self.headers = status, body, headers or {}
        self.text = str(body)

    def json(self):
        return self.body


def client(*answers):
    queue, slept, asked = list(answers), [], []

    class Session:
        def get(self, url, params=None, headers=None, timeout=None):
            asked.append((url, params, headers))
            answer = queue.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

    return BinanceRest(Session(), sleep=slept.append), slept, asked


def test_the_client_backs_off_and_honours_the_limits():
    ok = Response(200, {"serverTime": 0})
    rest, slept, asked = client(
        requests.ConnectionError("down"), Response(503),
        Response(429, headers={"Retry-After": "7"}), ok)
    assert rest.server_time() == pd.Timestamp(0)
    assert slept == [2.0, 4.0, 7.0]
    assert asked[0][2] == {"User-Agent": "nullres-paper/1"}

    for refusal in (Response(418, headers={"Retry-After": "5"}), Response(400, "bad")):
        rest, slept, asked = client(refusal, ok)
        with pytest.raises(DataUnavailableError):
            rest.server_time()
        assert len(asked) == 1 and not slept

    rest, _, _ = client(*[Response(500)] * 4)
    with pytest.raises(DataUnavailableError, match="4 times"):
        rest.server_time()


def test_the_client_pages_and_never_asks_past_the_end():
    step = 14_400_000

    def bar(t):
        return [t, "1", "2", "0.5", "1.5", "10", t + step - 1, "0", 3, "0", "0", "0"]

    first = [bar(i * step) for i in range(1500)]
    rest, _, asked = client(Response(200, first), Response(200, [bar(1500 * step)]))
    rows = rest.klines("BTCUSDT", 0, 1500 * step)
    assert len(rows) == 1501 and rows[-1] == [1500 * step, 1.0, 2.0, 0.5, 1.5, 10.0, 3.0]
    assert [(p["startTime"], p["limit"]) for _, p, _ in asked] == [(0, 1500), (1500 * step, 1)]
    assert all(p["endTime"] == 1500 * step for _, p, _ in asked)


def test_a_reused_ticker_is_not_the_coin_it_was(root, monkeypatch):
    """Its later bars reach neither the panel nor the paper coin list."""
    from nullres.data import universe

    bars, funding = make_world()
    reused, day = "C01USDT", TIMES[FIRST - 60].normalize()
    before = backtest_pass(root, bars, funding)[1]
    assert before.tradable.loc[day:, reused].any()
    for tickers in (universe.REUSED_TICKERS, P.REUSED_TICKERS):
        monkeypatch.setitem(tickers, reused, day)
    after = backtest_pass(root, bars, funding)[1]
    assert not after.tradable.loc[day:, reused].any()
    assert after.closes.loc[day:, reused].isna().all()
    earlier = TIMES[TIMES < day]
    assert after.tradable.loc[earlier, reused].equals(
        before.tradable.loc[earlier, reused])
    assert reused not in P._setup(root)[1]
