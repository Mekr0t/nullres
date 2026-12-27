"""Performance statistics, including the ones that are inconvenient.

Total return and Sharpe are the numbers people quote. The ones that decide
whether a strategy is real are further down this list: the t-statistic on the
mean return, how much of gross profit the costs ate, and how the Sharpe holds
up once you account for how many variants you tried before this one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from nullres.backtest.engine import RUIN_EQUITY, restrict
from nullres.errors import InsufficientDataError


def _drawdown(equity: pd.Series) -> pd.Series:
    # Equity is recorded AFTER each bar, so the 1.0 the account started with is
    # not in the series. Without that floor a loss on the first bar is its own
    # peak: 0.90, 0.95, 1.00 reported no drawdown at all.
    return equity / equity.cummax().clip(lower=1.0) - 1.0


def summarize(result, bars_per_year: int, n_trials: int = 1,
              mask: pd.Series | None = None) -> dict:
    """Return a flat dict of performance statistics.

    Args:
        n_trials: how many strategy variants were evaluated before reporting
            this one. Used for the deflated Sharpe ratio. Be honest here — the
            count includes every threshold, horizon, and feature set you tried,
            not just the ones you kept.
        mask: restrict to these bars before measuring anything. Pass the
            out-of-sample mask. Bars outside it hold a zeroed position, and
            averaging across those structural zeros multiplies the Sharpe by
            `sqrt(fraction in-window)` — see `engine.restrict`. It also fixes
            `n_obs` for the deflation term, which otherwise counts training
            bars the strategy never traded.

    A liquidated account reports -100%, whenever in the sample it died, and
    `liquidated` says when. Its volatility, Sharpe and t-statistic are computed
    with the loss entered at `RUIN_EQUITY`, so they are finite and negative but
    their size is a convention; read the date, not the ratio.
    """
    if mask is not None:
        result = restrict(result, mask)

    r = result.returns.astype("float64")
    n = len(r)
    if n == 0:
        # An empty window is not a strategy that earned nothing; it is a
        # measurement that never happened. Every line below would either
        # IndexError on `equity.iloc[-1]` or invent a number — and a Sharpe of
        # 0.00 reported for a book that was never evaluated is exactly the kind
        # of confident-looking nonsense this package exists to refuse.
        #
        # `cross_symbol` already catches NullresError per symbol, so a symbol
        # whose out-of-sample window comes out empty is recorded as a note
        # rather than taking down the whole transfer test.
        raise InsufficientDataError(
            "no bars left to measure after masking — the out-of-sample window "
            "is empty, so there is nothing to summarise"
        )
    years = n / bars_per_year
    equity = result.equity

    total = float(equity.iloc[-1] - 1.0)
    cagr = float(equity.iloc[-1] ** (1 / years) - 1.0) if years > 0 else 0.0
    ann_vol = float(r.std() * np.sqrt(bars_per_year))
    sharpe = float(r.mean() / r.std() * np.sqrt(bars_per_year)) if r.std() > 0 else 0.0

    # Nothing left is nothing left: no early gain and no rounding of the floor
    # softens it. The Sharpe needs help only where the loss is all there is, in
    # a window too short to have a variance; a lone loss in n bars scores this.
    dead = result.liquidated_at is not None
    if dead:
        total = cagr = -1.0
        if not sharpe < 0:
            sharpe = -float(np.sqrt(bars_per_year / n))

    # Downside deviation is the root-mean-square of the NEGATIVE part taken
    # over every observation — sqrt(mean(min(r,0)^2)) — not the standard
    # deviation of the losing bars alone. The difference is not cosmetic and it
    # runs one way: the std of losses is computed about the mean loss rather
    # than about zero, and divides by the count of losing bars rather than by
    # all of them, so it is smaller and the ratio it produces is larger. On a
    # representative series it overstated Sortino by 13%.
    downside_dev = float(np.sqrt((np.minimum(r, 0.0) ** 2).mean()))
    sortino = (float(r.mean() / downside_dev * np.sqrt(bars_per_year))
               if downside_dev > 0 else 0.0)

    dd = _drawdown(equity)
    max_dd = -1.0 if dead else float(dd.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    # Is the mean return distinguishable from zero at all?
    t_stat = float(r.mean() / (r.std() / np.sqrt(n))) if r.std() > 0 and n > 1 else 0.0
    p_value = float(2 * (1 - sps.norm.cdf(abs(t_stat)))) if t_stat else 1.0

    gross_total = float(np.exp(result.gross.sum()) - 1.0)
    cost_log = result.total_cost
    exposure = float((result.position.abs() > 1e-12).mean())
    # `exposure` answers "how often was it in the market", which says nothing
    # about how BIG the position was. For a panel that is the whole question: a
    # dollar-neutral long/short book carries 1.0 long and 1.0 short, so its
    # gross notional is 2x equity, and `exposure` reported a serene 100% either
    # way. Mean |position| is the same statistic for both paths — average
    # leverage — and it is the one that tells you margin is involved.
    gross_exposure = float(result.position.abs().mean())
    peak_exposure = float(result.position.abs().max())
    # returns[t] is earned by position[t] — not position[t-1]. Masking on a
    # shifted position asked whether the WRONG bar was in the market.
    active = r[result.position.abs() > 1e-12]
    hit_rate = float((active > 0).mean()) if len(active) else 0.0

    # Only with size-dependent slippage on. Otherwise it is the configured rate.
    slippage = ({} if result.impact is None
                else {"paid_slippage_bps": result.paid_slippage_bps})

    return {
        "total_return": total,
        "cagr": cagr,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "deflated_sharpe": deflated_sharpe(sharpe, n, bars_per_year, n_trials),
        "sortino": sortino,
        "max_dd": max_dd,
        "calmar": calmar,
        "t_stat": t_stat,
        "p_value": p_value,
        "gross_return": gross_total,
        "cost_drag": float(1 - np.exp(-cost_log)),
        "n_trades": result.n_trades,
        "liquidated": result.liquidated_at,
        "turnover_per_year": float(result.turnover.sum() / years) if years > 0 else 0.0,
        "exposure": exposure,
        "gross_exposure": gross_exposure,
        "peak_exposure": peak_exposure,
        "hit_rate": hit_rate,
        "bars": n,
        "years": years,
        **slippage,
    }


def deflated_sharpe(sharpe: float, n_obs: int, bars_per_year: int,
                    n_trials: int = 1) -> float:
    """Sharpe minus the best you would expect to reach by luck at `n_trials`.

    Searching 100 strategy variants on pure noise yields a best-of-100 Sharpe
    around 0.6 by luck alone. This subtracts that, so the remainder is what
    needs explaining. At or below zero means: you found nothing, you just looked
    a lot of times.

    **Two honest caveats about what this is not.** It borrows the expected-
    maximum term from Bailey & López de Prado's deflated Sharpe ratio, but it is
    not their statistic: the DSR proper is a *probability* and incorporates the
    skew and kurtosis of the return series, both of which are ignored here. And
    it treats the trials as independent, which they are not — twenty-five cells
    of one threshold sweep are nearly the same strategy, so the effective count
    is lower than the nominal one and this over-deflates. That error is in the
    conservative direction, which is the only reason it is tolerable.
    """
    if n_trials <= 1 or n_obs < 2:
        return float(sharpe)
    euler = 0.5772156649
    # Expected maximum of n_trials standard normals.
    e_max = (
        (1 - euler) * sps.norm.ppf(1 - 1 / n_trials)
        + euler * sps.norm.ppf(1 - 1 / (n_trials * np.e))
    )
    # Convert to the same annualised units as `sharpe`.
    return float(sharpe - e_max * np.sqrt(bars_per_year / n_obs))


def by_period(result, bars_per_year: int, mask: pd.Series | None = None,
              freq: str = "YE",
              min_coverage: float = 0.35) -> pd.DataFrame:
    """Break performance down by calendar period.

    A strategy with a Sharpe of 0.5 built from one spectacular year and four
    flat ones is not the same object as one that earned 0.5 every year, and the
    headline number cannot tell them apart. This is the cheapest test for
    "did I fit a regime that has since ended".

    Args:
        mask: restrict to these bars (pass the out-of-sample mask; bars outside
            it contribute structural zeros that deflate the volatility estimate
            and inflate Sharpe).
        min_coverage: drop periods covering less than this fraction of a full
            one. An out-of-sample window starting in December leaves a "2021"
            of one month, and annualising it produced a buy & hold Sharpe of
            -4.68 off two trades — a number with no meaning that nonetheless
            counted as a full observation in the stability verdict.

    A liquidated account is dead in every later period too. Those carry the
    total loss as well: skipped as inactive, they would be scored as years the
    strategy wisely sat out. The period the account died in is always reported,
    however short: `min_coverage` guards against annualising a few quiet bars,
    and a liquidation is not one of those.
    """
    r, died = result.returns, result.liquidated_at
    turnover = result.turnover
    if mask is not None:
        r, turnover = r[mask], turnover[mask]

    full_period_bars = bars_per_year if freq.startswith("Y") else None

    rows = []
    for period, chunk in r.groupby(pd.Grouper(freq=freq)):
        died_here = died is not None and died in chunk.index
        if len(chunk) < 2 and not died_here:
            continue
        ruined = died is not None and died <= chunk.index[-1]
        if ruined and not died_here:
            chunk = chunk.copy()
            chunk.iloc[0] = np.log(RUIN_EQUITY)
        if chunk.std() == 0:
            continue
        if (full_period_bars and not died_here
                and len(chunk) < min_coverage * full_period_bars):
            continue

        # A period the strategy sat out is not a period it performed badly in.
        # If a handful of bars carry every non-zero return — typically one lone
        # cost tick from a position change — that tick IS the period's entire
        # variance, and annualising it yields a confident-looking Sharpe of
        # -1.00 off a book that did nothing. `min_coverage` already guards the
        # partial-period version of this; this guards the inactive one.
        active = chunk[chunk.abs() > 1e-12]
        if not ruined and len(active) < max(2, 0.01 * len(chunk)):
            continue

        trades = int((turnover.loc[chunk.index] > 1e-12).sum())
        # One ruinous bar among n flat ones has mean/std = -1/sqrt(n), which is
        # what a single bar on its own, having no std, is scored at.
        ratio = chunk.mean() / chunk.std() if len(chunk) > 1 else -1.0
        rows.append({
            "period": str(period)[:4] if freq.startswith("Y") else str(period)[:10],
            "bars": len(chunk),
            "total_return": (-1.0 if ruined
                             else float(np.exp(chunk.sum()) - 1.0)),
            "sharpe": float(ratio * np.sqrt(bars_per_year)),
            "n_trades": trades,
        })
    return pd.DataFrame(rows)


# (metric key, column label, column width, formatter)
COLUMNS = [
    ("total_return", "total",  11, lambda v: _pct_or_sci(v)),
    ("cagr",         "cagr",    9, lambda v: f"{v:.1%}"),
    ("sharpe",       "sharpe",  8, lambda v: f"{v:.2f}"),
    ("max_dd",       "max dd",  9, lambda v: f"{v:.1%}"),
    ("calmar",       "calmar",  8, lambda v: f"{v:.2f}"),
    ("t_stat",       "t-stat",  8, lambda v: f"{v:.2f}"),
    ("n_trades",     "trades",  9, lambda v: f"{v:,.0f}"),
    ("cost_drag",    "cost",    8, lambda v: f"{v:.1%}"),
    ("exposure",     "expo",    7, lambda v: f"{v:.0%}"),
    ("gross_exposure", "gross", 8, lambda v: f"{v:.2f}x"),
]


def _pct_or_sci(v: float) -> str:
    """Percentages are unreadable past a few thousand percent."""
    return f"{v:.1%}" if abs(v) < 100 else f"{v + 1:.2e}x"


def format_table(rows: dict[str, dict]) -> str:
    """Render {strategy_name: metrics} as a fixed-width comparison table.

    Liquidated books are named under it. In the table itself a total loss is one
    more negative number.
    """
    name_w = max([len(k) for k in rows] + [8]) + 2
    head = f"{'strategy':<{name_w}}" + "".join(
        f"{label:>{w}}" for _, label, w, _ in COLUMNS
    )
    lines = [head, "-" * len(head)]
    for name, m in rows.items():
        cells = "".join(
            f"{fmt(m.get(key, 0.0)):>{w}}" for key, _, w, fmt in COLUMNS
        )
        lines.append(f"{name:<{name_w}}" + cells)
    dead = [(name, m["liquidated"]) for name, m in rows.items()
            if m.get("liquidated") is not None]
    if dead:
        lines.append("")
        lines += [f"LIQUIDATED: {name} on {when:%Y-%m-%d %H:%M}. The account was "
                  f"lost and never traded again." for name, when in dead]
    return "\n".join(lines)
