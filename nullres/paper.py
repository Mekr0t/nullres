"""Paper trading of ONE pre-registered rule, `carry_staggered`. No orders.

Each 4h bar after `PAPER_START` gets the rule's target weights, written down in
an append-only journal as soon as the bar has closed. The account is then
computed from what the journal says, by the same engine as the backtest.

Everything that defines the experiment is a constant here and not an option: a
start that can be moved, or a coin list that can be edited, is tuning.

The decisions come from the code the backtest runs: `load_rule_panel` (fed from
a local store instead of the archive), `cross_scores` and `rule_book`. Both the
weekly and the daily schedule count bars from the start of the panel, so
`WARMUP_START` lies a whole number of weeks after the backtest's first bar and
every ranking falls on the bar it would fall on there.

Files, relative to the working directory:

    paper/journal.jsonl        one line per decision bar; tracked by git
    data/paper/bars/           closed bars as fetched, one file per coin
    data/paper/funding/        settled funding rates
    data/paper/revisions.jsonl values the exchange later served differently

Nothing in any of them is ever rewritten.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import subprocess
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from nullres.api import INDEX_PRODUCTS
from nullres.backtest.metrics import summarize
from nullres.config import RunConfig, load_config
from nullres.crosssec import Panel, backtest_panel, load_rule_panel
from nullres.data.binance import KEEP, _validate, load_binance
from nullres.data.futures import load_funding
from nullres.data.rest import BinanceRest, to_ms
from nullres.data.universe import REUSED_TICKERS, universe_as_of
from nullres.errors import DataUnavailableError, NullresError
from nullres.results import PaperCheck, PaperReport, PaperRun
from nullres.rulebattery import REBALANCE, TOP_K, attribute, rule_book
from nullres.runlog import config_hash
from nullres.strategies.cross import CROSS_RULES, cross_scores

log = logging.getLogger(__name__)

#: The only rule allowed on the holdout without having survived: it is the one
#: that only later data can test (docs/04-labels-and-strategies.md).
RULE = "carry_staggered"
#: The coins and the screen the rule was measured on. Other ones, other rule.
UNIVERSE_MONTH = "2021-12"
TOP_N = 40
#: The costs, the impact and the margin of every published figure of the rule.
CONFIG = "configs/xrule_4h.toml"
#: The first decision bar: the first one after the 2026 holdout year.
PAPER_START = pd.Timestamp("2027-01-01 00:00")
#: First bar of the panel. 252 weeks after the backtest's 2021-12-01, so both
#: schedules (42 and 6 bars) are in phase with it. 93 days before PAPER_START,
#: where 44 are needed: the screen and the liquidity estimate look back 180
#: bars (30 days), funding 7 days, and the last of the seven tranches first
#: ranks up to 7 days after the first.
WARMUP_START = pd.Timestamp("2026-09-30 00:00")

BAR = pd.Timedelta("4h")
#: A decision written later than this after its fill time was not made in time.
ON_TIME = pd.Timedelta("30min")
#: A bar counts as closed only this long after its close, on the exchange clock,
#: so that its last trades are in.
SETTLE = pd.Timedelta("10s")
#: How far back each run fetches again, to notice values that changed.
OVERLAP = pd.Timedelta("1D")
#: A Sharpe ratio is not shown before this many days are marked: its standard
#: error is about 1 / sqrt(years), which is 2 after 90 days.
MIN_SHARPE_DAYS = 90
#: Weights closer than this are the same decision.
SAME_WEIGHT = 1e-12

DATA_DIR = Path("data/paper")
JOURNAL = Path("paper/journal.jsonl")

#: `check` compares these with the cached archive over this month.
CHECK_SYMBOLS = ("BTCUSDT", "ETHUSDT", "TRBUSDT")
CHECK_MONTH = "2025-12"


def utc_now() -> pd.Timestamp:
    """This machine's clock, naive UTC."""
    return pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))


def _iso(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def _time(text: str) -> pd.Timestamp:
    return pd.Timestamp(text.rstrip("Z"))


# ---------------------------------------------------------------------------
# Append-only files
# ---------------------------------------------------------------------------

def read_jsonl(path: Path) -> tuple[list, int]:
    """Every readable line, and how many are not (an interrupted write)."""
    if not path.exists():
        return [], 0
    out, damaged = [], 0
    for line in path.read_bytes().split(b"\n"):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            damaged += 1
    return out, damaged


def append_jsonl(path: Path, records: list) -> None:
    """Add lines at the end. What is already there is never touched."""
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as fh:
        text = b"".join(json.dumps(r, separators=(",", ":")).encode() + b"\n"
                        for r in records)
        if fh.tell():
            fh.seek(-1, 2)
            if fh.read(1) != b"\n":      # a torn line stays a line of its own
                text = b"\n" + text
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())


@contextlib.contextmanager
def single_run(path: Path):
    """Refuse a second run while one is writing.

    An operating system lock, not the mere existence of a file: it is released
    when the process dies, however it dies.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as fh:
        try:
            try:
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            except ImportError:
                import fcntl

                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise NullresError(f"another paper run holds {path}") from None
        yield                                   # closing the file releases it


class Store:
    """Fetched bars [open_ms, o, h, l, c, volume, trades] and funding
    [settlement_ms, rate]. The first value stored for a time is the one kept:
    the API can drop a delisted coin, and may restate a figure.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self._rows: dict[tuple[str, str], dict[int, list]] = {}    # read once

    def path(self, kind: str, symbol: str) -> Path:
        return self.root / kind / f"{symbol}.jsonl"

    def read(self, kind: str, symbol: str) -> dict[int, list]:
        if (kind, symbol) not in self._rows:
            rows: dict[int, list] = {}
            for row in read_jsonl(self.path(kind, symbol))[0]:
                rows.setdefault(row[0], row)
            self._rows[kind, symbol] = dict(sorted(rows.items()))
        return dict(self._rows[kind, symbol])

    def append(self, kind: str, symbol: str, rows: list) -> None:
        append_jsonl(self.path(kind, symbol), rows)
        have = self._rows.get((kind, symbol))
        if have is not None:
            for row in rows:
                have.setdefault(row[0], row)
            self._rows[kind, symbol] = dict(sorted(have.items()))

    def revisions(self) -> list[dict]:
        return read_jsonl(self.root / "revisions.jsonl")[0]

    def revise(self, found: list[dict]) -> list[dict]:
        """Record what was not recorded before, and return it."""
        known = self.revisions()
        new = [r for r in found if r not in known]
        append_jsonl(self.root / "revisions.jsonl", new)
        return new


class _Source:
    """The store as `load_rule_panel` reads it, up to the bar at `last`."""

    def __init__(self, store: Store, last: pd.Timestamp) -> None:
        self.store, self.last = store, last

    def bars(self, symbol: str) -> pd.DataFrame | None:
        rows = [r for t, r in self.store.read("bars", symbol).items()
                if to_ms(WARMUP_START) <= t <= to_ms(self.last)]
        return _bars_frame(rows) if rows else None

    def funding(self, symbol: str) -> pd.DataFrame | None:
        rows = list(self.store.read("funding", symbol).values())
        if not rows:
            return None
        times, rates = zip(*rows)
        index = pd.to_datetime(list(times), unit="ms").as_unit("ns").rename("ts")
        return pd.DataFrame({"funding_rate": np.asarray(rates, "float64")}, index=index)


def _bars_frame(rows: list) -> pd.DataFrame:
    values = np.asarray(rows, dtype="float64")
    index = pd.to_datetime(values[:, 0].astype("int64"), unit="ms")
    return pd.DataFrame(values[:, 1:], columns=KEEP,
                        index=index.as_unit("ns").rename("ts"))


# ---------------------------------------------------------------------------
# The experiment
# ---------------------------------------------------------------------------

def _setup(root: Path) -> tuple[RunConfig, list[str], str]:
    """Config, coins and the fingerprint of both."""
    cfg = load_config(root / CONFIG)
    cfg.data.cache_dir = str(root / cfg.data.cache_dir)
    listed = Path(cfg.data.cache_dir) / f"universe-um-4h-{UNIVERSE_MONTH}.txt"
    if not listed.exists():
        # Enumerating it now could silently lose coins to failed requests.
        raise DataUnavailableError(
            f"{listed} is missing. It is written by the research run of the rule "
            f"(nullres xrule); paper trading uses that list and no other.")
    symbols = [s for s in universe_as_of(UNIVERSE_MONTH, cfg.data.interval,
                                         cache_dir=cfg.data.cache_dir)
               # The coins behind the reused tickers were gone before the warm-up.
               if s not in INDEX_PRODUCTS and s not in REUSED_TICKERS]
    fingerprint = load_config(root / CONFIG)
    return cfg, symbols, config_hash(fingerprint, {"universe": symbols, "top_n": TOP_N})


def _commit(root: Path) -> tuple[str, bool]:
    """The commit, and whether the code or a config differs from it."""
    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=root, capture_output=True,
                                  text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    return (git("rev-parse", "--short", "HEAD") or "unknown",
            bool(git("status", "--porcelain", "--", "nullres", "configs")))


def read_journal(root: Path) -> tuple[dict[pd.Timestamp, dict], int]:
    """Decision bar -> its line, in bar order, and the number of damaged lines."""
    lines, damaged = read_jsonl(root / JOURNAL)
    out: dict[pd.Timestamp, dict] = {}
    for line in lines:
        out.setdefault(_time(line["bar"]), line)
    return dict(sorted(out.items())), damaged


def build_panel(cfg: RunConfig, symbols: list[str], store: Store,
                last: pd.Timestamp) -> Panel:
    """The backtest's panel, from the store, `WARMUP_START` to the bar at `last`."""
    cfg.data.start = f"{WARMUP_START:%Y-%m}"
    cfg.data.end = f"{last:%Y-%m}"
    panel = load_rule_panel(cfg, symbols, verbose=False, top_n=TOP_N,
                            source=_Source(store, last))
    if panel.times[0] != WARMUP_START or panel.times[-1] != last:
        raise DataUnavailableError(
            f"the stored bars run {panel.times[0]} .. {panel.times[-1]}, needed "
            f"{WARMUP_START} .. {last}")
    return panel


def decisions(cfg: RunConfig, panel: Panel) -> pd.DataFrame:
    """The rule's target weights on every bar, zero before `PAPER_START`."""
    spec = CROSS_RULES[RULE]
    scores = cross_scores(RULE, panel.closes, panel.settlements, panel.tradable,
                          cfg.data.interval, spec.primary)
    window = pd.Series(panel.times >= PAPER_START, index=panel.times)
    return rule_book(scores, panel, window, top_k=TOP_K, tranches=spec.tranches,
                     max_weight=spec.max_weight)


def _weights(row: pd.Series) -> dict[str, float]:
    # Tranches that cancel can leave 1e-17 instead of zero, and which coins do
    # depends on how many columns the panel has. That is not a position.
    return {s: float(w) for s, w in row.items() if abs(w) > SAME_WEIGHT}


def mismatches(journal: dict, targets: pd.DataFrame) -> list[dict]:
    """Journaled decisions that today's data and code no longer give.

    Look-ahead, or data that was revised or lost. The journal stays as it is.
    """
    out = []
    for bar, line in journal.items():
        if bar not in targets.index:
            out.append({"bar": _iso(bar), "coins": [], "largest": float("nan")})
            continue
        then, now = line["weights"], _weights(targets.loc[bar])
        gaps = {s: abs(then.get(s, 0.0) - now.get(s, 0.0))
                for s in sorted({*then, *now})}
        coins = [s for s, gap in gaps.items() if gap > SAME_WEIGHT]
        if coins:
            out.append({"bar": _iso(bar), "coins": coins,
                        "largest": max(gaps.values())})
    return out


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

def _fetch(feed, store: Store, symbols: list[str], last: pd.Timestamp,
           server: pd.Timestamp) -> tuple[list[tuple], list[dict]]:
    """Ask for everything new. Nothing is stored until every answer is in."""
    statuses = feed.symbols()
    if statuses.get("BTCUSDT") != "TRADING":
        raise DataUnavailableError(
            "the exchange does not list BTCUSDT as TRADING; not trusting it")
    new, revised, problems = [], [], []
    for symbol in symbols:
        if symbol not in statuses:              # gone from the exchange
            continue
        for kind in ("bars", "funding"):
            have = store.read(kind, symbol)
            start = to_ms(WARMUP_START)
            if have:
                start = max(start, max(have) - int(OVERLAP.total_seconds() * 1000))
            if kind == "bars":
                rows = feed.klines(symbol, start, to_ms(last))
                rows = [r for r in rows if r[0] <= to_ms(last)]     # closed only
                if rows:
                    try:
                        _validate(_bars_frame(rows), "4h", verbose=False)
                    except ValueError as exc:
                        raise DataUnavailableError(f"{symbol}: {exc}") from None
            else:
                rows = [r for r in feed.funding(symbol, start, to_ms(server))
                        if r[0] <= to_ms(server)]
            fresh = []
            for row in rows:
                if row[0] not in have:
                    fresh.append(row)
                    have[row[0]] = row
                elif have[row[0]] != row:
                    revised.append({"symbol": symbol, "kind": kind, "time": row[0],
                                    "stored": have[row[0]], "served": row})
            new.append((kind, symbol, fresh))
            if statuses[symbol] == "TRADING":
                problem = (_stale_bar if kind == "bars" else _stale_funding)(have, last)
                if problem:
                    problems.append(f"{symbol} {problem}")
    if problems:
        raise DataUnavailableError(
            f"{len(problems)} answers for TRADING coins are incomplete, nothing "
            f"journaled: {'; '.join(problems[:5])}")
    return new, revised


def _stale_bar(have: dict, last: pd.Timestamp) -> str | None:
    return None if to_ms(last) in have else f"has no bar at {last}"


def _stale_funding(have: dict, last: pd.Timestamp) -> str | None:
    """A settlement due by the newest close must be in.

    The interval is 1h to 8h and changes, so the longest recent one is taken.
    """
    if not have:
        return "has no funding"
    times = pd.to_datetime(sorted(have)[-7:], unit="ms").round("s")
    if len(times) < 2:
        return None
    interval = min(times.to_series().diff().max(), pd.Timedelta("8h"))
    if last + BAR - times[-1] >= interval:
        return f"has no funding since {times[-1]}"
    return None


def run(root: str | Path = ".", feed: BinanceRest | None = None,
        clock: Callable[[], pd.Timestamp] = utc_now) -> PaperRun:
    """Journal the target weights of every closed bar that has none yet.

    Args:
        feed: a `data.rest.BinanceRest`, or anything with its five methods.
        clock: this machine's time; the exchange's is what decides.
    """
    root = Path(root)
    first_close = PAPER_START + BAR
    waiting = PaperRun(started=False, first_close=first_close)
    if clock() < first_close:
        return waiting                          # before any request at all
    cfg, symbols, fingerprint = _setup(root)
    feed = feed or BinanceRest()
    server = feed.server_time()
    if server < first_close + SETTLE:
        return waiting
    skew = server - clock()
    store = Store(root / DATA_DIR)

    with single_run(root / DATA_DIR / "run.lock"):
        journal, damaged = read_journal(root)
        last = (server - SETTLE).floor(BAR) - BAR      # newest closed bar
        new, revised = _fetch(feed, store, symbols, last, server)
        for kind, symbol, rows in new:
            store.append(kind, symbol, rows)
        revised = store.revise(revised)

        panel = build_panel(cfg, symbols, store, last)
        targets = decisions(cfg, panel)
        changed = mismatches(journal, targets)
        commit, dirty = _commit(root)

        previous: dict = {}
        written = []
        for bar in panel.times[panel.times >= PAPER_START]:
            if bar in journal:
                previous = journal[bar]["weights"]
                continue
            fill = bar + BAR
            weights = _weights(targets.loc[bar])
            quotes = quoted = None
            if clock() + skew - fill <= ON_TIME:
                try:
                    book = feed.book()
                    quotes = {s: book[s] for s in sorted({*previous, *weights})
                              if s in book}
                    quoted = _iso(clock() + skew)
                except Exception as exc:          # noqa: BLE001, never fatal
                    log.warning("  no quotes: %s", exc)
            now = clock() + skew
            line = {"bar": _iso(bar), "fill": _iso(fill), "written": _iso(now),
                    "on_time": bool(now - fill <= ON_TIME), "rule": RULE,
                    "commit": commit, "dirty": dirty, "config": fingerprint,
                    "weights": weights, "quoted": quoted, "quotes": quotes}
            append_jsonl(root / JOURNAL, [line])
            written.append(line)
            previous = weights

    return PaperRun(started=True, first_close=first_close, newest_bar=last,
                    written=written, mismatches=changed, revisions=revised,
                    damaged_lines=damaged, skew=skew)


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def account(cfg: RunConfig, panel: Panel, journal: dict):
    """The journaled targets through the backtest engine: (result, positions).

    Only finished holding periods: a decision at t needs open[t+2]. It stops at
    the first bar without a journal line. None if nothing can be marked yet.
    """
    marked = []
    for bar in panel.times[:-2]:
        if bar < PAPER_START:
            continue
        if bar not in journal:
            break
        marked.append(bar)
    if not marked:
        return None
    positions = pd.DataFrame(0.0, index=pd.DatetimeIndex(marked, name="ts"),
                             columns=panel.symbols)
    for bar in marked:
        for symbol, weight in journal[bar]["weights"].items():
            if symbol not in positions.columns:
                raise DataUnavailableError(
                    f"the journal holds {symbol} on {bar}, the stored bars do not")
            positions.loc[bar, symbol] = weight
    result = backtest_panel(positions, panel, cfg.cost,
                            rebalance=REBALANCE // CROSS_RULES[RULE].tranches,
                            margin=cfg.margin, detail=True)
    return result, positions


def execution(journal: dict, store: Store) -> dict:
    """Quoted half-spread and drift from the assumed fill, on the traded coins.

    Over the on-time lines with quotes, weighted by the size of the change in
    target. Drift is the quoted mid against the open of the next bar, positive
    when it would have cost; known once that bar has closed.
    """
    spreads, drifts, delays, previous = [], [], [], {}
    opens: dict[str, dict] = {}
    missing = 0
    for bar, line in journal.items():
        weights = line["weights"]
        if line["on_time"] and line["quotes"] is None:
            missing += 1
        # A slow answer can arrive after the line stopped being on time.
        if line["on_time"] and line["quotes"]:
            fill = _time(line["fill"])
            delays.append((_time(line["quoted"]) - fill).total_seconds() / 60)
            for symbol, (bid, ask) in line["quotes"].items():
                change = weights.get(symbol, 0.0) - previous.get(symbol, 0.0)
                if abs(change) <= SAME_WEIGHT or bid <= 0 or ask <= 0:
                    continue
                mid = (bid + ask) / 2
                spreads.append(((ask - bid) / 2 / mid, abs(change)))
                if symbol not in opens:
                    opens[symbol] = store.read("bars", symbol)
                following = opens[symbol].get(to_ms(fill))
                if following is not None:
                    drifts.append((np.sign(change) * (mid / following[1] - 1.0),
                                   abs(change)))
        previous = weights

    def average(pairs: list) -> float | None:
        if not pairs:
            return None
        values, sizes = zip(*pairs)
        return float(1e4 * np.average(values, weights=sizes))

    return {"half_spread_bps": average(spreads), "drift_bps": average(drifts),
            "trades_quoted": len(spreads), "trades_with_drift": len(drifts),
            "minutes_after_fill": float(np.median(delays)) if delays else None,
            "snapshots_missing": missing}


def report(root: str | Path = ".", clock=utc_now) -> PaperReport:
    """What the journal and the store say. Asks the exchange nothing."""
    root = Path(root)
    journal, damaged = read_journal(root)
    out = PaperReport(start=PAPER_START, first_close=PAPER_START + BAR,
                      started=clock() >= PAPER_START + BAR, damaged_lines=damaged)
    if not journal:
        return out
    cfg, symbols, fingerprint = _setup(root)
    store = Store(root / DATA_DIR)
    newest = store.read("bars", "BTCUSDT")
    if not newest:
        raise DataUnavailableError(f"the journal has lines but {store.root} has no "
                                   f"bars; `nullres paper run` fetches them again")
    panel = build_panel(cfg, symbols, store,
                        pd.Timestamp(max(newest), unit="ms"))
    lines = list(journal.values())
    out.decisions = len(lines)
    out.on_time = sum(line["on_time"] for line in lines)
    out.last_bar = max(journal)
    out.weights = lines[-1]["weights"]
    out.commits = sorted({line["commit"] + ("+changes" if line["dirty"] else "")
                          for line in lines})
    out.other_configs = sum(line["config"] != fingerprint for line in lines)
    out.mismatches = mismatches(journal, decisions(cfg, panel))
    out.revisions = store.revisions()
    out.execution = execution(journal, store)
    out.assumed_slippage_bps = cfg.cost.slippage_bps

    held = account(cfg, panel, journal)
    if held is None:
        return out
    result, positions = held
    bpy = cfg.data.bars_per_year
    metrics = summarize(result, bpy)
    equity = np.r_[1.0, result.equity.to_numpy()]
    out.days = len(positions) / (pd.Timedelta("1D") / BAR)
    out.equity = float(equity[-1])
    out.max_drawdown = float((equity / np.maximum.accumulate(equity) - 1.0).min())
    out.sources = attribute(result, positions)[0]
    out.paid_slippage_bps = result.paid_slippage_bps
    out.liquidated_at = result.liquidated_at
    out.sharpe = metrics["sharpe"] if out.days >= MIN_SHARPE_DAYS else None
    return out


# ---------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------

def check(root: str | Path = ".", feed=None, clock=utc_now) -> PaperCheck:
    """Does the API say what the cached archive says? Over 2025 data only."""
    cfg = load_config(Path(root) / CONFIG)
    cache = str(Path(root) / cfg.data.cache_dir)
    feed = feed or BinanceRest()
    before = clock()
    server = feed.server_time()
    skew = server - (before + (clock() - before) / 2)

    month = pd.Period(CHECK_MONTH, freq="M")
    start, end = to_ms(month.start_time), to_ms(month.end_time.floor("min"))
    rows = []
    for symbol in CHECK_SYMBOLS:
        archive = load_binance(symbol, "4h", CHECK_MONTH, CHECK_MONTH, cache,
                               verbose=False, market="um")
        served = _bars_frame(feed.klines(symbol, start, end))
        rows.append(_compare(symbol, "bars", archive, served))
        settled = load_funding(symbol, CHECK_MONTH, CHECK_MONTH, cache,
                               verbose=False)[["funding_rate"]]
        times, rates = zip(*feed.funding(symbol, start, end))
        served = pd.DataFrame(
            {"funding_rate": rates},
            index=pd.to_datetime(list(times), unit="ms").as_unit("ns"))
        settled.index, served.index = (i.round("s") for i in
                                       (settled.index, served.index))
        rows.append(_compare(symbol, "funding", settled, served))
    return PaperCheck(month=CHECK_MONTH, rows=rows, skew=skew)


def _compare(symbol: str, kind: str, archive: pd.DataFrame,
             served: pd.DataFrame) -> dict:
    both = archive.index.intersection(served.index)
    differ = (archive.loc[both] != served.loc[both, archive.columns]).any(axis=1)
    return {"symbol": symbol, "kind": kind, "archive": len(archive),
            "api": len(served), "differ": int(differ.sum()),
            "match": len(both) == len(archive) == len(served) and not differ.any()}
