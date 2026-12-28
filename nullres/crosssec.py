"""Cross-sectional (relative-value) research on a panel of symbols.

Everything else in this repo asks "will BTC go up?". That question has to clear
a 24bps round trip out of a single asset's own move, and six lines of attack
have now died against that wall (docs/05-graveyard.md).

This asks a different question: **"which of these assets will outperform the
others?"** It is easier in three specific ways.

  1. The market move cancels. A dollar-neutral book is not betting on crypto
     going up, so it does not need to out-predict a 60% annualised drift.
  2. The label is balanced by construction — half the universe beats the
     median at every timestamp, in every regime.
  3. Errors are relative. Being wrong about BTC and wrong about ETH in the same
     direction costs nothing; only the ranking matters.

What it costs you is a new failure mode: **survivorship bias**. Choosing a
universe by looking at what is liquid today is a test of "assets that survived",
and it will produce a beautiful, meaningless equity curve. The universe here is
fixed as of 2021-12 and includes LUNAUSDT, which went to zero in May 2022 and
was delisted. If your cross-sectional backtest cannot lose money on LUNA, it is
not measuring anything.

Long/short also requires PERPETUAL FUTURES — you cannot short spot — so this
module uses USD-M perp bars and charges every funding settlement on the
position held through it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from nullres.config import MarginConfig
from nullres.data import load_auxiliary
from nullres.data.binance import load_binance
from nullres.errors import DataUnavailableError, InsufficientDataError
from nullres.features import build_features

log = logging.getLogger(__name__)

# The universe as it looked in December 2021, NOT today. LUNAUSDT is in it
# because it was, and because a survivorship-honest test needs the corpses.
UNIVERSE_2021_12 = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "ADAUSDT", "DOGEUSDT", "MATICUSDT", "AVAXUSDT", "DOTUSDT",
    "LUNAUSDT",
]



@dataclass
class Panel:
    """A tidy panel: MultiIndex (ts, symbol) features, plus per-bar returns.

    Three questions are kept apart here, because answering one with another is
    lookahead. *May I trade this at t?* is `tradable`, and only `tradable`.
    *What happened next?* is `y` (training) and `ret_next` (evaluation), and
    whether either of those EXISTS is itself a fact about the future.
    """

    features: pd.DataFrame          # MultiIndex (ts, symbol), one row per candidate
    y: pd.Series                    # 1 if it beats the median; NaN if not yet known
    ret_next: pd.DataFrame          # ts x symbol, open[t+1] -> open[t+2] log return
    tradable: pd.DataFrame          # ts x symbol bool, decided at the close of t
    funding: pd.DataFrame           # ts x symbol, rates settled while t is held
    times: pd.DatetimeIndex
    horizon: int
    symbols: list[str] = field(default_factory=list)
    delisted: dict[str, pd.Timestamp] = field(default_factory=dict)
    # ts x symbol, high[t+1] and low[t+1] relative to open[t+1], minus one: how
    # far the price went while position[t] was held. They exist for the margin
    # check only. Without them it sees the end of each bar and nothing between.
    adverse_up: pd.DataFrame | None = None
    adverse_down: pd.DataFrame | None = None
    # ts x symbol, trailing daily dollar volume and volatility at the close of
    # t. Only `cost.impact_coef` needs them. See `backtest.impact`.
    adv_usd: pd.DataFrame | None = None
    sigma_day: pd.DataFrame | None = None
    # Only `load_rule_panel` fills these, and it leaves `features` and `y` empty.
    # ts x symbol closes, NaN where nothing traded, and each symbol's settlements
    # exactly as `load_funding` returns them.
    closes: pd.DataFrame | None = None
    settlements: dict[str, pd.DataFrame] | None = None


@dataclass
class _Market:
    """What both loaders need before any signal exists: bars and the screen."""

    bars: dict[str, pd.DataFrame]       # as archived, zero-volume bars included
    live: dict[str, pd.DataFrame]       # only the bars in which something traded
    delisted: dict[str, pd.Timestamp]
    times: pd.DatetimeIndex
    tradable: pd.DataFrame


def _load_market(cfg, symbols: list[str] | None, top_n: int | None,
                 screen_window: int, verbose: bool,
                 progress: bool = False, source=None) -> _Market:
    """Bars for every symbol and who was tradable when. No features, no signal.

    `source` replaces the archive, see `load_rule_panel`.
    """
    from nullres.data.universe import same_asset

    symbols = symbols or UNIVERSE_2021_12
    d = cfg.data

    # Pass 1: bars only. Cheap enough to hold the whole universe in memory,
    # which is what lets the screen be computed before features are built.
    bars_by_symbol: dict[str, pd.DataFrame] = {}
    delisted: dict[str, pd.Timestamp] = {}
    for done, symbol in enumerate(symbols, start=1):
        if progress and (done % 10 == 0 or done == len(symbols)):
            log.info("  bars %s/%d", f"{done:>4}", len(symbols))
        bars = (load_binance(symbol, d.interval, d.start, d.end, d.cache_dir,
                             verbose=False, market="um", required=False)
                if source is None else source.bars(symbol))
        bars = same_asset(symbol, bars)
        # Absent data only. A minimum on len(bars) would be a minimum on how
        # long the coin WENT ON to trade: it deletes the ones that died young.
        # The screen's trailing `min_history` is the point-in-time version.
        # The archive keeps printing flat zero-volume bars for months after a
        # perp dies, so the last BAR says nothing; the last TRADE does.
        if bars is None or not (bars["volume"] > 0).any():
            continue
        bars_by_symbol[symbol] = bars
        last = bars.index[bars["volume"] > 0][-1]
        if last < pd.Timestamp(d.end) - pd.Timedelta(days=60):
            delisted[symbol] = last

    if len(bars_by_symbol) < 3:
        raise InsufficientDataError(
            f"need at least 3 symbols with data for a cross-section, "
            f"got {len(bars_by_symbol)} of {len(symbols)} requested"
        )

    times = pd.DatetimeIndex(
        sorted(set().union(*(b.index for b in bars_by_symbol.values())))
    )
    # A bar without volume is no bar: nothing traded, so nothing could have been
    # filled, and its price is the last trade repeated. The same rule applies to
    # a dead perp and to a halted one, because on the day you cannot tell which
    # of the two you are looking at.
    live = {s: b[b["volume"] > 0] for s, b in bars_by_symbol.items()}

    # What could be traded at each bar, from that bar and earlier ones only.
    tradable = pd.DataFrame(
        {s: b["open"] for s, b in live.items()}).reindex(times).notna()
    if top_n:
        from nullres.data.universe import liquidity_screen

        dollar_volume = pd.DataFrame(
            {s: b["volume"] * b["close"] for s, b in bars_by_symbol.items()}
        ).reindex(times)
        screen = liquidity_screen(dollar_volume, top_n=top_n, window=screen_window)
        # Symbols never selected cannot influence any decision, so skip the
        # cost of featurising them. This is an optimisation, not a filter:
        # the time-varying screen below is what actually gates membership.
        keep = [s for s in bars_by_symbol if screen[s].any()]
        if verbose:
            log.info("  liquidity screen: top %d by %d-bar trailing volume; "
                     "%d of %d symbols ever qualify", top_n, screen_window,
                     len(keep), len(bars_by_symbol))
        if len(keep) < 3:
            raise InsufficientDataError(
                f"only {len(keep)} symbols ever pass the top-{top_n} liquidity "
                f"screen; need at least 3 for a cross-section"
            )
        bars_by_symbol = {s: bars_by_symbol[s] for s in keep}
        live = {s: live[s] for s in keep}
        tradable = tradable[keep] & screen[keep]

    return _Market(bars=bars_by_symbol, live=live, delisted=delisted,
                   times=times, tradable=tradable)


def load_panel(cfg, symbols: list[str] | None = None, verbose: bool = True,
               top_n: int | None = None, screen_window: int = 180) -> Panel:
    """Load symbols, screen for liquidity, build features, stack into a panel.

    Args:
        top_n: keep only the top-N symbols by TRAILING dollar volume at each
            bar. Without this a wide universe ranks BTC against coins that
            traded $50k a day, which is a ranking you could not act on.
            Screening on full-sample volume instead would be lookahead — it
            selects the coins that went on to matter.
    """
    d = cfg.data
    market = _load_market(cfg, symbols, top_n, screen_window, verbose)
    bars_by_symbol, times = market.bars, market.times
    delisted, tradable = market.delisted, market.tradable

    _guard_metrics_fetch(d, list(bars_by_symbol))

    # Pass 2: features, only for symbols that can ever be traded.
    #
    # This is the longest silent stretch in the repo. On a wide universe it
    # loads auxiliary archives and builds features for a hundred-odd symbols,
    # which takes tens of minutes and used to print nothing at all — the
    # per-symbol line below is suppressed above 15 symbols, precisely when the
    # wait is longest. There was no way to tell a working run from a hung one,
    # or to see it approaching the memory ceiling before the kernel intervened.
    per_symbol: dict[str, pd.DataFrame] = {}
    funding_cols: dict[str, pd.Series] = {}
    wide = len(bars_by_symbol) > 15
    if verbose and wide:
        log.info("\nbuilding features for %d symbols "
                 "(quiet for a while; progress every 10)", len(bars_by_symbol))

    for done, (symbol, bars) in enumerate(bars_by_symbol.items(), start=1):
        sym_cfg = _symbol_cfg(d, symbol)
        fund, metrics = load_auxiliary(sym_cfg, verbose=False, bars=bars)
        funding_cols[symbol] = _settled_funding(fund, times)
        if len(bars) < 2:
            # The as-of join infers the bar interval from the spacing, and a
            # single bar has none.
            fund = metrics = None
        per_symbol[symbol] = build_features(bars, funding=fund, metrics=metrics)

        if verbose and wide and (done % 10 == 0 or done == len(bars_by_symbol)):
            columns = per_symbol[symbol].shape[1]
            held = sum(f.memory_usage(deep=True).sum() for f in per_symbol.values())
            log.info("  %s/%d  %d features  %s MB held", f"{done:>4}",
                     len(bars_by_symbol), columns, f"{held / 1e6:,.0f}")

        if verbose and len(bars_by_symbol) <= 15:
            log.info("  %-12s %s bars  %s..%s%s", symbol, f"{len(bars):>6,}",
                     f"{bars.index[0]:%Y-%m-%d}", f"{bars.index[-1]:%Y-%m-%d}",
                     "   DELISTED" if symbol in delisted else "")

    price, measured = _market_frames(market, d)
    del market
    funding = pd.DataFrame(funding_cols)

    # A wide panel is the memory peak of this whole repository: 123 symbols x
    # ~9,000 timestamps x 46 features is ~400MB per copy, and building it makes
    # several (reindex, concat, sort, rank). At 46 features that was enough to
    # get the process OOM-killed on a 2GB machine — after two and a half hours
    # of downloading, so the failure landed as far as possible from its cause.
    #
    # The obvious economy is float32, and it is NOT free: it moved the narrow
    # panel's mean AUC from 0.5443 to 0.5429. Ranking is supposed to make the
    # precision irrelevant, but near-ties reorder and the model's binning shifts
    # with them. Trading a numerical change in the headline result for memory is
    # not a trade this repo can make quietly, so the frames stay float64 and the
    # peak is cut by holding fewer copies at once instead — and by stacking only
    # the candidate rows, since the screen discards most of the grid anyway.
    built = list(per_symbol)
    frame = pd.concat(
        {s: f.reindex(times[tradable[s].to_numpy()])
         for s, f in per_symbol.items()},
        names=["symbol", "ts"],
    ).swaplevel().sort_index()
    per_symbol.clear()          # ~400MB, no longer needed once stacked
    if verbose:
        log.info("  panel frame: %s rows x %d features (%s MB)",
                 f"{len(frame):,}", frame.shape[1],
                 f"{frame.memory_usage(deep=True).sum() / 1e6:,.0f}")

    ranked = _cross_sectional_rank(frame)
    del frame                   # another ~400MB, before the label is built
    # The label is aligned to the candidates, never the other way round.
    # Intersecting the two would drop every coin whose future is missing.
    y = _relative_label(price, cfg.label.horizon, tradable).reindex(ranked.index)

    return Panel(
        features=ranked,
        y=y,
        tradable=tradable,
        funding=funding,
        times=times,
        horizon=cfg.label.horizon,
        symbols=built,
        delisted={s: t for s, t in delisted.items() if s in built},
        **measured,
    )


def _market_frames(market: _Market, data_cfg
                   ) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """The mark price, and the `Panel` fields that depend on the market alone."""
    from nullres.backtest.impact import trailing_liquidity

    live, times, tradable = market.live, market.times, market.tradable

    # open[t+1] -> open[t+2], per symbol. Same convention as the single-asset
    # engine: decided at close of t, filled at open of t+1.
    # Masked by what was tradable at t, never by what was tradable afterwards.
    log_open, log_close = (
        pd.DataFrame({s: np.log(b[side]) for s, b in live.items()}).reindex(times)
        for side in ("open", "close"))
    price = _mark_price(log_open, log_close)
    del log_open, log_close
    ret_next = (price.shift(-2) - price.shift(-1)).where(tradable)

    # The range of the holding bar, t+1. No bar, no range: the price stood still.
    adverse_up, adverse_down = (
        pd.DataFrame({s: b[side] / b["open"] - 1.0 for s, b in live.items()})
        .reindex(times).shift(-1).fillna(0.0) for side in ("high", "low"))

    # From every bar in the archive, not `live`: hours in which a thin coin did
    # not trade at all belong in its average volume.
    liquidity = {s: trailing_liquidity(b, data_cfg.bars_per_year / 365)
                 for s, b in market.bars.items()}
    adv_usd, sigma_day = (
        pd.DataFrame({s: known[column] for s, known in liquidity.items()})
        .reindex(times) for column in ("adv_usd", "sigma_day"))

    return price, {"ret_next": ret_next, "adverse_up": adverse_up,
                   "adverse_down": adverse_down, "adv_usd": adv_usd,
                   "sigma_day": sigma_day}


def load_rule_panel(cfg, symbols: list[str] | None = None, verbose: bool = True,
                    top_n: int | None = None, screen_window: int = 180,
                    source=None) -> Panel:
    """`load_panel` without the model's half: no features and no label.

    Same symbols, bars, screen, returns and liquidity, plus the closes and raw
    settlements a rule is scored on. Never touches open-interest metrics.

    `source` replaces the archive for another feed: `source.bars(symbol)` and
    `source.funding(symbol)` return frames shaped like those of `load_binance`
    and `load_funding`, or None.
    """
    market = _load_market(cfg, symbols, top_n, screen_window, verbose,
                          progress=verbose, source=source)
    settlements = {}
    for done, (symbol, bars) in enumerate(market.bars.items(), start=1):
        if source is None:
            sym_cfg = _symbol_cfg(cfg.data, symbol)
            sym_cfg.metrics = False
            settlements[symbol] = load_auxiliary(sym_cfg, verbose=False, bars=bars)[0]
        else:
            settlements[symbol] = source.funding(symbol)
        if verbose and (done % 10 == 0 or done == len(market.bars)):
            log.info("  funding %s/%d", f"{done:>4}", len(market.bars))

    _, measured = _market_frames(market, cfg.data)
    return Panel(
        features=pd.DataFrame(),
        y=pd.Series(dtype="float64"),
        tradable=market.tradable,
        funding=pd.DataFrame({s: _settled_funding(f, market.times)
                              for s, f in settlements.items()}),
        times=market.times,
        horizon=cfg.label.horizon,
        symbols=list(market.bars),
        delisted={s: t for s, t in market.delisted.items() if s in market.bars},
        closes=pd.DataFrame({s: b["close"] for s, b in market.live.items()})
        .reindex(market.times),
        settlements={s: f for s, f in settlements.items() if f is not None},
        **measured,
    )


def _settled_funding(funding: pd.DataFrame | None,
                     times: pd.DatetimeIndex) -> pd.Series:
    """Funding rates a position decided at each bar actually meets, summed.

    position[t] is held from open[t+1] to open[t+2], so it meets the settlements
    in (open[t+1], open[t+2]]: not the one it was filled at, but the one it exits
    at. Summing events rather than spreading a rate over bars keeps the charge
    where it falls and needs no assumption about the interval, which is 8h for
    most symbols and 4h, 2h or 1h for some of them some of the time.

    This is accounting. What the model may KNOW about funding at t is a
    different question, answered by the as-of join in `features.derivatives`.
    """
    out = np.zeros(len(times))
    if funding is not None and len(funding):
        # Settlements are stamped a few ms late, which would push every one of
        # them past the open it coincides with and into the next bar.
        settled = pd.DatetimeIndex(funding.index).round("s").as_unit("ns")
        # The first open at or after the settlement is where t's holding ends.
        row = times.as_unit("ns").searchsorted(settled, side="left") - 2
        # Nothing can be held before the second open or measured after the last.
        inside = (row >= 0) & (row < len(times) - 2)
        np.add.at(out, row[inside], funding["funding_rate"].to_numpy()[inside])
    return pd.Series(out, index=times)


def _guard_metrics_fetch(data_cfg, symbols: list[str],
                         free_limit: int = 15) -> None:
    """Refuse to silently start a multi-hour download.

    Open-interest metrics are published ONE FILE PER DAY, so a wide panel needs
    roughly `symbols x months x 30` requests — about 100,000 for 70 symbols over
    four years, which is four hours of quiet network traffic with no output.

    Funding and klines are monthly and cheap; only metrics have this cliff. The
    check counts what is already cached, so re-runs and gradual backfills are
    unaffected.
    """
    from pathlib import Path

    if not getattr(data_cfg, "metrics", False):
        return

    cache = Path(data_cfg.cache_dir)
    cached = {p.name.split("-metrics-")[0] for p in cache.glob("*-metrics-*.parquet")}
    missing = [s for s in symbols if s not in cached]
    if len(missing) <= free_limit:
        return

    months = len(pd.date_range(data_cfg.start, data_cfg.end, freq="MS"))
    requests_needed = len(missing) * months * 30
    raise DataUnavailableError(
        f"\n{len(missing)} of {len(symbols)} symbols have no cached open-interest "
        f"metrics.\nFetching them needs roughly {requests_needed:,} requests "
        f"(~{requests_needed / 25_000:.0f} hours), because Binance publishes "
        f"metrics one file per day.\n\n"
        f"Either run without them:\n"
        f"    --set data.metrics=false\n"
        f"or pre-cache deliberately in the background first. Refusing rather "
        f"than starting a silent multi-hour download."
    )


def _symbol_cfg(data_cfg, symbol: str):
    import copy

    out = copy.deepcopy(data_cfg)
    out.symbol = symbol
    return out


def _mark_price(log_open: pd.DataFrame, log_close: pd.DataFrame) -> pd.DataFrame:
    """Log price at which a position is marked at the start of each bar.

    The open where something traded in the bar. Where nothing did, the close of
    the last bar where it did: roughly what a delisted perp settles at, and the
    only price anyone still has during an outage. Without this a coin that dies
    has no price, a missing price has no return, and the loss that killed it
    never reaches the book. NaN only before a symbol's first trade.
    """
    return log_open.where(log_open.notna(), log_close.ffill())


def _cross_sectional_rank(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace each feature with its percentile rank WITHIN each timestamp.

    This is the transformation that makes the panel comparable. A raw RSI of 70
    means different things in different regimes; "the 3rd most overbought of 11
    right now" means the same thing always. It also removes the market-wide
    component of every feature for free — when everything sells off together,
    every symbol's return z-score drops, but their ranks do not move.

    Uses only data at time t across symbols, so it is point-in-time safe.

    `frame` must hold only the symbols tradable at each bar, which is how
    `load_panel` stacks it. Ranking against illiquid names would produce an
    ordering you cannot act on, and would shift every percentile as coins drift
    in and out of the archive.

    **This MUTATES `frame` in place**, which is ugly and deliberate. On a wide
    panel the frame is hundreds of MB, and the obvious spelling — rank the whole
    thing at once — holds a second copy at the peak. Extra copies were enough to
    get the process OOM-killed on a 2GB machine at the moment the panel was
    finally assembled, after hours of work. Ranking one feature at a time keeps
    the peak at one copy plus one column. The caller (`load_panel`) discards
    `frame` immediately afterwards.
    """
    # Timestamps with too few live symbols cannot support a ranking. Computed
    # BEFORE ranking, because ranking overwrites the values it reads.
    live = frame.notna().any(axis=1).groupby(level="ts").sum()

    # One column at a time. `frame.groupby(level="ts").rank(pct=True)` allocates
    # a second full panel; this allocates a second column.
    for column in frame.columns:
        frame[column] = frame[column].groupby(level="ts").rank(pct=True)
    usable = live[live >= 3]
    if len(usable) == len(live):
        return frame          # nothing to drop, so do not copy the panel to say so
    return frame[frame.index.get_level_values("ts").isin(usable.index)]


def _relative_label(price: pd.DataFrame, horizon: int,
                    tradable: pd.DataFrame) -> pd.Series:
    """1 if the symbol's forward return beats the cross-sectional median.

    Balanced by construction: at every timestamp roughly half the universe is
    above its own median, in a bull market and a crash alike. Compare with the
    single-asset labels, whose base rate drifts with the regime.

    The return runs open[t+1] -> open[t+1+horizon], matching the execution
    convention: you cannot trade at the close you are predicting from.

    `tradable` applies at t and nowhere else: it picks whose returns form the
    median. The forward price is deliberately unscreened (see `_mark_price`), so
    a coin that leaves the top-N or delists inside the horizon still has a
    label. NaN means not tradable at t, or a horizon running off the panel.
    """
    fwd = (price.shift(-(1 + horizon)) - price.shift(-1)).where(tradable)
    median = fwd.median(axis=1)
    relative = fwd.sub(median, axis=0)

    y = (relative > 0).astype("float64")
    y = y.where(relative.notna())
    stacked = y.stack(future_stack=True)
    stacked.index.names = ["ts", "symbol"]
    return stacked


# ---------------------------------------------------------------------------
# Splitting: folds are over TIME, and every symbol at a timestamp moves together
# ---------------------------------------------------------------------------

def time_folds(times: pd.DatetimeIndex, cfg_split, horizon: int):
    """Yield (train_times, test_times). Purged by the label horizon.

    Splitting on row position would be wrong here: rows are (ts, symbol) pairs,
    so a positional split would put BTC's Tuesday in training and ETH's Tuesday
    in test. The model would learn the day from ten correlated siblings.
    """
    n = len(times)
    if n <= cfg_split.min_train:
        raise InsufficientDataError(
            f"only {n:,} timestamps but min_train is {cfg_split.min_train:,}"
        )
    fold = (n - cfg_split.min_train) // cfg_split.n_folds
    if fold < 50:
        raise InsufficientDataError(
            "folds too small; reduce n_folds or widen the range"
        )

    for k in range(cfg_split.n_folds):
        test_start = cfg_split.min_train + k * fold
        test_end = min(test_start + fold, n)
        if test_end - test_start < 50:
            break
        train_hi = test_start - horizon - cfg_split.embargo
        if train_hi < 50:
            continue
        lo = max(0, train_hi - cfg_split.train_window) if cfg_split.scheme == "rolling" else 0
        yield times[lo:train_hi], times[test_start:test_end]


def fit_predict_panel(panel: Panel, cfg, verbose: bool = True):
    """Walk-forward P(outperforms) for every (ts, symbol) in a test fold.

    Rows with an unknown label are predicted but neither trained on nor scored.
    In each report `train` counts labelled training rows, `test` the rows
    predicted, and `scored` the labelled ones the AUC rests on.
    """
    from nullres.models.classifier import make_model
    from sklearn.metrics import roc_auc_score

    X, y = panel.features, panel.y
    ts_level = X.index.get_level_values("ts")
    known = y.notna().to_numpy()
    proba = pd.Series(np.nan, index=X.index, dtype="float64")
    reports = []

    for k, (train_times, test_times) in enumerate(
        time_folds(panel.times, cfg.split, panel.horizon), start=1
    ):
        train_mask = ts_level.isin(train_times) & known
        test_mask = ts_level.isin(test_times)
        if train_mask.sum() < 500 or not test_mask.any():
            continue

        model = make_model(cfg.model)
        model.fit(X[train_mask], y[train_mask].astype(int))
        p = model.predict_proba(X[test_mask])[:, 1]
        proba[test_mask] = p

        # Too few labels makes the AUC meaningless, not the predictions. How
        # many labels a test fold ends up with is only known afterwards, so it
        # may decide what gets scored but never what gets predicted.
        scored = known[test_mask]
        y_test = y[test_mask][scored].astype(int)
        auc = (roc_auc_score(y_test, p[scored])
               if len(y_test) >= 100 and y_test.nunique() == 2 else float("nan"))
        reports.append({"fold": k, "train": int(train_mask.sum()),
                        "test": int(test_mask.sum()),
                        "scored": int(scored.sum()), "auc": float(auc),
                        "test_from": str(test_times[0])[:10],
                        "test_to": str(test_times[-1])[:10]})
        if verbose:
            log.info("  fold %d: train %s  test %s  [%s..%s]  auc %.4f", k,
                     f"{train_mask.sum():>7,}", f"{test_mask.sum():>6,}",
                     reports[-1]["test_from"], reports[-1]["test_to"], auc)

    if not reports:
        raise InsufficientDataError("no fold produced predictions")
    return proba, reports


# ---------------------------------------------------------------------------
# Long/short book construction and backtest
# ---------------------------------------------------------------------------

def panel_positions(proba: pd.Series, panel: Panel, top_k: int = 3,
                    rebalance: int = 42, allow_short: bool = True,
                    offset: int = 0,
                    tie_break: pd.DataFrame | None = None) -> pd.DataFrame:
    """Long the top-k ranked symbols, short the bottom-k. Dollar neutral.

    Weights are +1/k and -1/k so gross exposure is 2 and net is 0 — the book
    makes no bet on the market's direction, which is the entire point.

    **That gross of 2.0 is deliberate, and `sizing.max_leverage` does not
    constrain it.** That field clips a single-asset position to +/-1 and is
    never read here; a dollar-neutral book is 100% long and 100% short by
    definition, and capping gross at 1.0 would mean holding half of each side,
    which is a different strategy rather than a safer version of this one. But
    2x gross notional is 2x notional whatever the net is: it requires margin,
    and it is why the tail census in `panelaudit` matters. `summarize` reports
    `gross_exposure` so this is visible in the results table instead of being
    inferable only from reading this function, and the engine liquidates the
    book when it can no longer carry it (`[margin]` in the config).

    These are TARGETS. The engine trades to them when they change and on the
    rebalance bars, so `backtest_panel` has to be given the same `rebalance`
    and `offset`. `offset` delays the schedule by that many bars; the book is
    empty until its first rebalance.

    `tie_break` (ts x symbol) decides between EQUAL scores: the larger value is
    preferred, on both sides. Without it such ties fall in whatever order the
    sort leaves them. If one tie spans both sides the longs are chosen first, so
    no symbol is ever on both.

    `rebalance` throttles turnover exactly as `min_hold` does in the
    single-asset engine. Reshuffling an 11-symbol book every bar is the
    cross-sectional version of the mistake that cost the original baseline 100%.

    **On the shape of this function.** The obvious spelling is one loop over
    every timestamp, and that is what this was: ~42 seconds on a 9,000 x 120
    panel, because `positions.loc[ts] = ...` reallocates and realigns a row at
    a time and `_neutralise` was called once per bar. The book only *changes*
    at rebalances, though — 214 of those 9,000 bars — and everything in between
    is a carry-forward, a liveness mask and a rescale, all of which are array
    operations over the whole panel.

    So the ranking still runs bar by bar, on rebalance bars only, and still
    through `Series.sort_values`: the selection has to break ties exactly as
    before, and reimplementing that with `argsort` risks silently reordering
    near-equal probabilities. Only the parts with no ordering subtlety were
    vectorised. That is 0.2 seconds, and `tests/test_crosssec.py` asserts the
    output is bit-identical to the original loop rather than merely close —
    this book's headline Sharpe has already been shown to move by 60% on a
    0.0003% change in its inputs, so "close" is not a standard worth anything
    here.
    """
    wide = proba.unstack("symbol").reindex(panel.times)
    cols = wide.columns
    n, m = len(panel.times), len(cols)
    position_of = {c: j for j, c in enumerate(cols)}

    # Pass 1: the target book at each rebalance bar. `current` carries forward
    # when a bar has too few live symbols to rank, exactly as before.
    target = np.zeros((n, m), dtype="float64")
    current = np.zeros(m, dtype="float64")
    if tie_break is not None:
        tie_break = tie_break.reindex(index=panel.times, columns=cols)
    for i in range(offset, n, rebalance):
        row = wide.iloc[i].dropna()
        if len(row) >= 2 * top_k:
            if tie_break is None:
                ranked = row.sort_values(ascending=False).index
                longs, shorts = ranked[:top_k], ranked[-top_k:]
            else:
                longs, shorts = _pick_sides(row, tie_break.iloc[i], top_k)
            current = np.zeros(m, dtype="float64")
            current[[position_of[c] for c in longs]] = 1.0 / top_k
            if allow_short:
                current[[position_of[c] for c in shorts]] = -1.0 / top_k
        target[i] = current

    # Pass 2: hold that book until the next rebalance, then apply the liveness
    # mask and renormalise. A delisted symbol cannot be held, so it is forced
    # flat rather than silently carried in an instrument that stopped existing.
    # Liveness is `tradable`, not "has a next return": the latter exits a dying
    # coin before its last bars, which nobody could have known were its last.
    since = np.arange(n) - offset
    held = target[np.maximum((since // rebalance) * rebalance + offset, 0)]
    held[since < 0] = 0.0
    alive = panel.tradable.reindex(index=panel.times, columns=cols,
                                   fill_value=False)
    weights = held * alive.to_numpy()
    return pd.DataFrame(_neutralise_rows(weights, allow_short),
                        index=panel.times, columns=cols)


def _pick_sides(row: pd.Series, preference: pd.Series,
                top_k: int) -> tuple[pd.Index, pd.Index]:
    """The top and bottom `top_k` of `row`, equal scores ordered by preference.

    An unknown preference comes last. What is still tied keeps column order.
    """
    score = row.to_numpy()
    prefer = -preference.reindex(row.index).fillna(-np.inf).to_numpy()
    longs = np.lexsort((prefer, -score))[:top_k]
    shorts = [j for j in np.lexsort((prefer, score)) if j not in longs][:top_k]
    return row.index[longs], row.index[shorts]


def _neutralise_rows(weights: np.ndarray, allow_short: bool = True) -> np.ndarray:
    """`_neutralise` applied to every row of a (bars x symbols) array.

    Kept beside the per-row version rather than replacing it: `_neutralise` is
    the readable statement of the rule and is what the tests compare against.
    """
    long_gross = np.where(weights > 0, weights, 0.0).sum(axis=1)
    short_gross = -np.where(weights < 0, weights, 0.0).sum(axis=1)
    out = np.zeros_like(weights)

    if not allow_short:
        usable = long_gross > 0
        np.divide(weights, long_gross[:, None], out=out,
                  where=usable[:, None] & np.ones_like(weights, dtype=bool))
        return out

    # A long/short book that has lost an entire side cannot be neutralised, so
    # it goes flat — the alternative is naked directional risk under a
    # market-neutral label.
    usable = (long_gross > 0) & (short_gross > 0)
    np.divide(weights, long_gross[:, None], out=out,
              where=(weights > 0) & usable[:, None])
    np.divide(weights, short_gross[:, None], out=out,
              where=(weights < 0) & usable[:, None])
    return out


def _neutralise(weights: pd.Series, allow_short: bool = True) -> pd.Series:
    """Rescale each side to unit gross so the book stays dollar neutral.

    Needed because symbols die mid-book. If a shorted symbol delists, zeroing
    its leg leaves the remainder NET LONG — and it stays that way until the next
    rebalance, quietly turning a market-neutral strategy into a directional one
    at exactly the moment the market is disorderly. That is not a rounding
    error: it is how a "market-neutral" book ends up holding all of the beta and
    none of the intent.
    """
    long_gross = float(weights[weights > 0].sum())
    short_gross = float(-weights[weights < 0].sum())

    if not allow_short:
        if long_gross <= 0:
            return pd.Series(0.0, index=weights.index)
        return weights / long_gross

    # A long/short book that has lost an entire side cannot be neutralised.
    # Going flat is the only honest option — the alternative is running naked
    # directional risk under a market-neutral label.
    if long_gross <= 0 or short_gross <= 0:
        return pd.Series(0.0, index=weights.index)

    out = weights.copy()
    out[weights > 0] = weights[weights > 0] / long_gross
    out[weights < 0] = weights[weights < 0] / short_gross
    return out


def backtest_panel(positions: pd.DataFrame, panel: Panel, cost_cfg,
                   charge_funding: bool = True, rebalance: int | None = None,
                   margin: MarginConfig | None = None, offset: int = 0,
                   detail: bool = False):
    """Run a book of target weights through the shared engine.

    Args:
        rebalance: the schedule the book was built on, counted from the start of
            the panel exactly as `panel_positions` counts it. On those bars the
            book is traded back to its targets even if they did not change. None
            means it trades only when a target changes and drifts in between.
        offset: the delay of that schedule, also as in `panel_positions`.
        detail: keep the P&L of every symbol on every bar, see `simulate`.

    `position` in the result is gross exposure.
    """
    from nullres.backtest.engine import simulate
    from nullres.backtest.impact import impact_scale

    def on_book(frame: pd.DataFrame | None) -> np.ndarray | None:
        return (None if frame is None else
                frame.reindex(positions.index)[positions.columns]
                .fillna(0.0).to_numpy(dtype="float64"))

    impact = None
    if cost_cfg.impact_coef > 0:
        if panel.adv_usd is None or panel.sigma_day is None:
            raise ValueError("cost.impact_coef is set but the panel has no "
                             "adv_usd and sigma_day to price it with")
        # Priced over the panel's whole history, before any cut to the book's.
        # Not `on_book`: its zero for a missing cell would be a free trade.
        scale = impact_scale(panel.adv_usd, panel.sigma_day, cost_cfg)
        impact = scale.reindex(positions.index)[positions.columns].to_numpy()

    scheduled = None
    if rebalance:
        since = panel.times.get_indexer(positions.index) - offset
        scheduled = since % rebalance == 0

    return simulate(
        positions.index,
        positions.fillna(0.0).to_numpy(dtype="float64"),
        on_book(panel.ret_next), cost_cfg, margin,
        # Longs pay funding when the rate is positive, shorts receive it. On a
        # dollar-neutral book these largely offset — but "largely" is not
        # "exactly", and the residual is a real cost of carrying perps.
        funding=on_book(panel.funding) if charge_funding else None,
        adverse_up=on_book(panel.adverse_up),
        adverse_down=on_book(panel.adverse_down),
        rebalance=scheduled,
        impact=impact,
        detail=detail,
    )


def benchmarks(panel: Panel, cost_cfg, oos_times: pd.DatetimeIndex | None = None,
               rebalance: int = 42, reference: str = "BTCUSDT",
               margin: MarginConfig | None = None) -> dict:
    """The books a cross-sectional model has to beat to be worth anything.

    All are restricted to `oos_times`. That restriction is not cosmetic: the ML
    book only trades inside its test folds, so an unmasked benchmark carries the
    entire pre-OOS period. Here that meant equal-weight absorbing the 2022 bear
    market the model never touched, reporting -83% and making a mediocre
    strategy look excellent by comparison.

    `static_vs_alts` is the important one. It is long the reference asset and
    short everything else, on no schedule: it trades only when the set of
    tradable alts changes, and needs no model. BTC
    outperformed alts massively over 2022-2025, so any model that has learned
    "the lowest-volatility member outperforms" has learned this bet under
    another name, and must be measured against it.

    Note that `static_vs_alts` is itself hindsight-selected: BTC is the long leg
    because we know how the period ended. It is a lower bound on what a model
    must beat, not a strategy.
    """
    cols = panel.ret_next.columns
    alive = panel.tradable

    def mask(pos: pd.DataFrame) -> pd.DataFrame:
        if oos_times is None:
            return pos
        out = pos.copy()
        out.loc[~pos.index.isin(oos_times)] = 0.0
        return out

    out = {}

    out["equal_weight"] = backtest_panel(
        mask(_equal_weight_book(alive, rebalance)), panel, cost_cfg,
        rebalance=rebalance, margin=margin)

    if reference in cols:
        long_only = pd.DataFrame(0.0, index=panel.times, columns=cols)
        long_only[reference] = 1.0
        out[f"{reference[:3].lower()}_only"] = backtest_panel(
            mask(long_only.where(alive, 0.0)), panel, cost_cfg, margin=margin
        )

        alts = [c for c in cols if c != reference]
        static = pd.DataFrame(0.0, index=panel.times, columns=cols)
        static[reference] = 1.0
        alt_alive = alive[alts]
        static[alts] = -alt_alive.div(
            alt_alive.sum(axis=1).replace(0, np.nan), axis=0
        ).fillna(0.0)
        out["static_vs_alts"] = backtest_panel(
            mask(static.where(alive, 0.0)), panel, cost_cfg, margin=margin
        )

    return out


def _equal_weight_book(alive: pd.DataFrame, rebalance: int) -> pd.DataFrame:
    """Equal weight across live symbols, reset every `rebalance` bars.

    Between resets a symbol that dies is zeroed and the remainder is NOT
    renormalised, so the book drifts below fully invested until the next
    rebalance. That is the existing behaviour and it is the honest one for a
    passive benchmark — a long-only holder of a coin that delisted does not get
    to redistribute the proceeds instantly.

    Written as one row-wise loop, which cost ~25 seconds on a wide panel. The
    recursion is `held[i] = held[i-1] masked by alive[i]`, so within a
    rebalance block it is just the block's opening weights times the cumulative
    AND of liveness since — a cumulative product over the block. The loop now
    runs once per block instead of once per bar.
    """
    weights = alive.div(alive.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    values, live = weights.to_numpy(), alive.to_numpy(dtype="float64")
    held = np.zeros_like(values)

    for start in range(0, len(values), rebalance):
        end = min(start + rebalance, len(values))
        held[start] = values[start]
        if end > start + 1:
            # Multiplying by 1.0 preserves the value exactly and by 0.0 clears
            # it, which is what `.where(alive, 0.0)` did one row at a time.
            held[start + 1:end] = values[start] * np.cumprod(
                live[start + 1:end], axis=0)
    return pd.DataFrame(held, index=weights.index, columns=weights.columns)


def equal_weight_benchmark(panel: Panel, cost_cfg, rebalance: int = 42,
                           margin: MarginConfig | None = None):
    """Backwards-compatible single benchmark; prefer `benchmarks`."""
    return benchmarks(panel, cost_cfg, rebalance=rebalance,
                      margin=margin)["equal_weight"]
