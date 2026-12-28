"""Binance USD-M public REST: what paper trading is fed from.

The monthly archives appear weeks late, so live decisions need the API. Only
public market data: no key, no account, no order endpoint.

Every request either succeeds or raises `DataUnavailableError`. Nothing here
returns a partial or empty answer for a request that failed, because a coin
without data looks exactly like a coin that died.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Callable

import pandas as pd
import requests

from nullres.errors import DataUnavailableError

log = logging.getLogger(__name__)

BASE_URL = "https://fapi.binance.com/fapi/v1/"
# Generic on purpose: nothing about who is running this.
HEADERS = {"User-Agent": "nullres-paper/1"}

KLINE_LIMIT = 1500
FUNDING_LIMIT = 1000
ATTEMPTS = 4
#: A longer wait than this is not slept through: the run aborts instead.
MAX_WAIT = 300.0
#: The limit is 2400 weight a minute; pause well before it.
WEIGHT_CEILING = 1800
#: fundingRate allows 500 requests in 5 minutes per IP.
FUNDING_WINDOW, FUNDING_BUDGET = 300.0, 400


def to_ms(ts: pd.Timestamp) -> int:
    """Naive UTC timestamp to epoch milliseconds."""
    return int(ts.value // 1_000_000)


class BinanceRest:
    """The five questions paper trading asks the exchange.

    Args:
        session: anything with `requests.Session.get`.
        sleep: for tests, so that backoff costs no time.
    """

    def __init__(self, session: requests.Session | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.session = session or requests.Session()
        self.sleep = sleep
        self._funding_calls: deque[float] = deque()

    def get(self, path: str, params: dict | None = None):
        """The decoded JSON of one request, with backoff and rate limits."""
        for attempt in range(ATTEMPTS):
            wait = 2.0 ** (attempt + 1)
            try:
                resp = self.session.get(BASE_URL + path, params=params,
                                        headers=HEADERS, timeout=30)
                status = resp.status_code
                if status == 200:
                    used = int(resp.headers.get("x-mbx-used-weight-1m", 0))
                    body = resp.json()
                    if used > WEIGHT_CEILING:
                        self.sleep(60.0)
                    return body
                problem = f"HTTP {status}"
                if status in (418, 429):
                    wait = float(resp.headers.get("Retry-After", 60))
                    # 418 is a ban: asking again only makes it longer.
                    if status == 418 or wait > MAX_WAIT:
                        raise DataUnavailableError(
                            f"the exchange refused {path} with HTTP {status}; "
                            f"wait {wait:.0f} s before asking again")
                elif status < 500:
                    raise DataUnavailableError(
                        f"{path} {params} failed: HTTP {status} {resp.text[:200]}")
            except (requests.RequestException, ValueError) as exc:
                problem = f"{type(exc).__name__}: {exc}"
            if attempt < ATTEMPTS - 1:
                log.warning("  retry %s in %.0f s (%s)", path, wait, problem)
                self.sleep(wait)
        raise DataUnavailableError(
            f"{path} {params} failed {ATTEMPTS} times, last: {problem}")

    def server_time(self) -> pd.Timestamp:
        """The exchange's clock, naive UTC."""
        return pd.Timestamp(self.get("time")["serverTime"], unit="ms")

    def symbols(self) -> dict[str, str]:
        """Symbol -> status, for every contract the exchange still lists."""
        return {s["symbol"]: s["status"]
                for s in self.get("exchangeInfo")["symbols"]}

    def klines(self, symbol: str, start_ms: int, end_ms: int,
               interval: str = "4h") -> list[list]:
        """[open_ms, open, high, low, close, volume, trades] of every bar that
        OPENS in [start_ms, end_ms]. The caller must not ask for a forming one.
        """
        step = int(pd.Timedelta(interval).total_seconds() * 1000)
        out: list[list] = []
        while start_ms <= end_ms:
            # A short request weighs less.
            limit = min(KLINE_LIMIT, (end_ms - start_ms) // step + 1)
            page = self.get("klines", {
                "symbol": symbol, "interval": interval, "startTime": start_ms,
                "endTime": end_ms, "limit": limit})
            out += [[int(r[0]), float(r[1]), float(r[2]), float(r[3]),
                     float(r[4]), float(r[5]), float(r[8])] for r in page]
            if len(page) < limit:
                break
            start_ms = out[-1][0] + step
        return out

    def funding(self, symbol: str, start_ms: int, end_ms: int) -> list[list]:
        """[settlement_ms, rate] of every settlement in [start_ms, end_ms]."""
        out: list[list] = []
        while start_ms <= end_ms:
            self._pace_funding()
            page = self.get("fundingRate", {
                "symbol": symbol, "startTime": start_ms, "endTime": end_ms,
                "limit": FUNDING_LIMIT})
            out += [[int(r["fundingTime"]), float(r["fundingRate"])] for r in page]
            if len(page) < FUNDING_LIMIT:
                break
            start_ms = out[-1][0] + 1
        return out

    def book(self) -> dict[str, list[float]]:
        """Symbol -> [best bid, best ask], right now, for every contract."""
        return {r["symbol"]: [float(r["bidPrice"]), float(r["askPrice"])]
                for r in self.get("ticker/bookTicker")}

    def _pace_funding(self) -> None:
        calls = self._funding_calls
        now = time.monotonic()
        while calls and now - calls[0] > FUNDING_WINDOW:
            calls.popleft()
        if len(calls) >= FUNDING_BUDGET:
            self.sleep(FUNDING_WINDOW - (now - calls.popleft()))
        calls.append(time.monotonic())
