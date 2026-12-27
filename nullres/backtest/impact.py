"""Size- and liquidity-dependent slippage. Off unless `cost.impact_coef` > 0.

Per asset and per trade, one side:

    slippage = slippage_bps / 1e4
               + impact_coef * sigma_day * sqrt(order_usd / adv_usd)

This is the usual square-root law: an order that is a bigger share of a day's
volume moves the price by a bigger share of a day's volatility. The flat part is
the half-spread. `order_usd` is `capital_usd x |traded weight|`.

**The account size is held fixed at `capital_usd`.** The engine works in
multiples of equity and never knows a dollar amount, so an account that grew
tenfold is still charged for orders of its original size. That understates
impact for a book that compounded its profits and overstates it for one that
shrank.

**Point-in-time.** The estimates at bar t use bars up to the close of t, and
price the fill at the open of t+1.

**Unknown liquidity is never free.** The last known estimate stands in when
there is no current one: a coin that died is exited at the liquidity it had when
it last traded. Bars without volume do not update the estimate, because volume
and volatility would both fade towards zero together. Before there is any
estimate at all, a coin is priced as a very thin one, see `UNKNOWN_ADV_USD`.

Whoever trades more than a day's volume at once is still filled, at a price that
follows the same square root. Read a result like that as "not tradable".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Same length as the panel's liquidity screen. The minimum is what it takes for
# a volatility estimate to be good to within roughly 15%.
WINDOW = 180
MIN_BARS = 30

# Stand-ins for a coin without any usable history. Meant to be worse than what
# one would normally trade: a million a day at 10% daily volatility costs 1%
# per side for a 10,000 USD order at impact_coef = 1.
UNKNOWN_ADV_USD = 1e6
UNKNOWN_SIGMA_DAY = 0.10


def trailing_liquidity(bars: pd.DataFrame, bars_per_day: float) -> pd.DataFrame:
    """Columns `adv_usd` and `sigma_day`, each known at the close of its bar.

    NaN where there is no estimate: too little history, or nothing traded.
    Filling those is the job of `impact_scale`.
    """
    dollars = bars["volume"] * bars["close"]
    moves = np.log(bars["close"]).diff()
    out = pd.DataFrame({
        "adv_usd": dollars.rolling(WINDOW, min_periods=MIN_BARS).mean() * bars_per_day,
        "sigma_day": (moves.rolling(WINDOW, min_periods=MIN_BARS).std()
                      * np.sqrt(bars_per_day)),
    })
    return out.where(bars["volume"] > 0)


def infer_bars_per_day(index: pd.DatetimeIndex) -> float:
    """From the median spacing, which survives the odd missing bar."""
    if len(index) < 2:
        return 1.0        # one bar has no estimate to convert either
    return pd.Timedelta(days=1) / pd.Timedelta(index.to_series().diff().median())


def impact_scale(adv_usd, sigma_day, cost_cfg):
    """Impact, as a fraction of the notional, of trading 1.0x equity at once.

    A trade of |dw| pays this times sqrt(|dw|). Takes Series or DataFrames over
    time and always returns finite, positive numbers.
    """
    def known(values, fallback: float):
        return (values.where((values > 0) & (values < np.inf))
                .ffill().fillna(fallback))

    return (cost_cfg.impact_coef * known(sigma_day, UNKNOWN_SIGMA_DAY)
            * np.sqrt(cost_cfg.capital_usd / known(adv_usd, UNKNOWN_ADV_USD)))
