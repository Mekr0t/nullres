"""Confirmed 404 months are remembered on disk; anything else is retried.

Delisted or not-yet-listed months used to be re-requested on every run. These
tests pin the rule: only a real HTTP 404 for a month that ended at least 60
days ago leaves a `.missing` marker, and a marker returns exactly what a 404
returns, with no request.
"""

from __future__ import annotations

import io
import zipfile
from datetime import datetime, timezone

import pandas as pd
import pytest
import requests

from nullres.data import binance, cache, futures
from nullres.errors import DataUnavailableError


class FakeResp:
    def __init__(self, status: int, content: bytes = b""):
        self.status_code = status
        self.content = content


def _zip(name: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name, text)
    return buf.getvalue()


def _kline_zip(start: str, days: int = 3) -> bytes:
    """Header-less daily klines for `days` days starting at `start`."""
    lines = []
    for i in range(days):
        t = int((pd.Timestamp(start) + pd.Timedelta(days=i)).value // 10**6)
        lines.append(f"{t},10,11,9,10.5,100,{t + 86_399_999},1000,5,50,500,0")
    return _zip("k.csv", "\n".join(lines))


FUNDING_CSV = "calc_time,funding_interval_hours,last_funding_rate\n1577836800000,8,0.0001\n"


def _route(monkeypatch, handler):
    """Replace requests.get with `handler(url)`; record every URL requested."""
    calls: list[str] = []

    def fake_get(url, timeout=None, **_):
        calls.append(url)
        return handler(url)

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(binance.time, "sleep", lambda _s: None)
    return calls


def _outcome(value):
    """Build a handler that returns `value` (an int status, or an exception)."""
    def handler(_url):
        if isinstance(value, Exception):
            raise value
        return FakeResp(value)
    return handler


def _pin_clock(monkeypatch, year: int, month: int, day: int) -> None:
    now = datetime(year, month, day, tzinfo=timezone.utc)
    monkeypatch.setattr(cache, "utc_now", lambda: now)


# --------------------------------------------------------------------------
# Klines
# --------------------------------------------------------------------------

def test_kline_404_is_remembered_and_not_requested_again(tmp_path, monkeypatch):
    calls = _route(monkeypatch, _outcome(404))

    assert binance.fetch_month("BTCUSDT", "1d", "2020-02", str(tmp_path)) is None
    assert len(calls) == 1
    assert (tmp_path / "BTCUSDT-1d-2020-02.missing").exists()

    assert binance.fetch_month("BTCUSDT", "1d", "2020-02", str(tmp_path)) is None
    assert len(calls) == 1, "a remembered 404 must not trigger another request"


@pytest.mark.parametrize("outcome", [500, 429, requests.ConnectionError("reset")])
def test_kline_transient_failures_are_not_remembered(tmp_path, monkeypatch, outcome):
    calls = _route(monkeypatch, _outcome(outcome))

    assert binance.fetch_month("BTCUSDT", "1d", "2020-02", str(tmp_path), retries=2) is None
    assert not list(tmp_path.glob("*.missing"))

    before = len(calls)
    binance.fetch_month("BTCUSDT", "1d", "2020-02", str(tmp_path), retries=2)
    assert len(calls) > before, "a transient failure must be retried on the next call"


def test_recent_kline_404_is_not_remembered(tmp_path, monkeypatch):
    _pin_clock(monkeypatch, 2026, 12, 27)
    calls = _route(monkeypatch, _outcome(404))

    # 2026-10 ended 2026-11-01, only 56 days ago: the archive may still publish it.
    assert binance.fetch_month("BTCUSDT", "1d", "2026-10", str(tmp_path)) is None
    assert not list(tmp_path.glob("*.missing"))
    binance.fetch_month("BTCUSDT", "1d", "2026-10", str(tmp_path))
    assert len(calls) == 2

    # 2026-09 ended 2026-10-01, 87 days ago: settled, so it is remembered.
    binance.fetch_month("BTCUSDT", "1d", "2026-09", str(tmp_path))
    assert (tmp_path / "BTCUSDT-1d-2026-09.missing").exists()


def test_parquet_beats_marker(tmp_path, monkeypatch):
    calls = _route(monkeypatch, _outcome(404))
    month_file = tmp_path / "BTCUSDT-1d-2020-02.parquet"
    expected = pd.DataFrame({"open": [1.0, 2.0]})
    cache.write_parquet_atomic(expected, month_file)
    cache.remember_absence(month_file, "2020-02")
    assert month_file.with_suffix(".missing").exists()

    got = binance.fetch_month("BTCUSDT", "1d", "2020-02", str(tmp_path))

    pd.testing.assert_frame_equal(got, expected)
    assert calls == []


def test_remember_absence_twice_is_harmless(tmp_path):
    month_file = tmp_path / "BTCUSDT-1d-2020-02.parquet"
    cache.remember_absence(month_file, "2020-02")
    cache.remember_absence(month_file, "2020-02")
    assert len(list(tmp_path.glob("*.missing"))) == 1


def test_load_binance_same_frame_with_and_without_markers(tmp_path, monkeypatch):
    def serve(url):
        if "2020-02" in url:
            return FakeResp(404)
        month = "2020-01" if "2020-01" in url else "2020-03"
        return FakeResp(200, _kline_zip(f"{month}-01"))

    calls = _route(monkeypatch, serve)
    kwargs = dict(symbol="BTCUSDT", interval="1d", start="2020-01", end="2020-03",
                  cache_dir=str(tmp_path), verbose=False)

    first = binance.load_binance(**kwargs)
    assert (tmp_path / "BTCUSDT-1d-2020-02.missing").exists()

    calls.clear()
    with_markers = binance.load_binance(**kwargs)
    assert calls == [], "the cached and remembered months must cost no requests"

    for marker in tmp_path.glob("*.missing"):
        marker.unlink()
    calls.clear()
    without_markers = binance.load_binance(**kwargs)
    assert any("2020-02" in url for url in calls)

    pd.testing.assert_frame_equal(first, with_markers)
    pd.testing.assert_frame_equal(first, without_markers)


# --------------------------------------------------------------------------
# Funding
# --------------------------------------------------------------------------

def test_funding_404_is_remembered_and_not_requested_again(tmp_path, monkeypatch):
    def serve(url):
        if "2020-01" in url:
            return FakeResp(200, _zip("f.csv", FUNDING_CSV))
        return FakeResp(404)

    calls = _route(monkeypatch, serve)
    futures.load_funding("BTCUSDT", "2020-01", "2020-02", str(tmp_path), verbose=False)
    assert (tmp_path / "BTCUSDT-funding-2020-02.missing").exists()

    calls.clear()
    futures.load_funding("BTCUSDT", "2020-01", "2020-02", str(tmp_path), verbose=False)
    assert calls == [], "a remembered funding 404 must not trigger a request"


@pytest.mark.parametrize("outcome", [500, 429, requests.ConnectionError("reset")])
def test_funding_transient_failures_are_not_remembered(tmp_path, monkeypatch, outcome):
    calls = _route(monkeypatch, _outcome(outcome))

    with pytest.raises(DataUnavailableError):
        futures.load_funding("BTCUSDT", "2020-02", "2020-02", str(tmp_path), verbose=False)
    assert not list(tmp_path.glob("*.missing"))

    before = len(calls)
    with pytest.raises(DataUnavailableError):
        futures.load_funding("BTCUSDT", "2020-02", "2020-02", str(tmp_path), verbose=False)
    assert len(calls) > before


def test_metrics_never_create_markers(tmp_path, monkeypatch):
    calls: list[str] = []

    def fake_session_get(self, url, timeout=None, **_):
        calls.append(url)
        return FakeResp(404)

    monkeypatch.setattr(requests.Session, "get", fake_session_get)

    with pytest.raises(DataUnavailableError):
        futures.load_metrics("BTCUSDT", "2020-01", "2020-01", str(tmp_path), verbose=False)
    assert not list(tmp_path.glob("*.missing"))

    before = len(calls)
    with pytest.raises(DataUnavailableError):
        futures.load_metrics("BTCUSDT", "2020-01", "2020-01", str(tmp_path), verbose=False)
    assert len(calls) > before, "open-interest 404s are still re-requested, as before"
