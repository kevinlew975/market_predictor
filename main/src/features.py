"""Build the point-in-time training table: one row per (month-end, company).

Every feature uses only information public on the decision date:
  - the latest 10-K filed strictly before the date (fiscal year 2012 or later),
  - prices up to and including the date.
The label is the total return over the following HORIZON_DAYS, which ends on or
before TRAIN_CUTOFF because the last decision date is LAST_DECISION.
"""
import numpy as np
import pandas as pd

from config import CACHE_DIR, FIRST_DECISION, FIRST_FISCAL_YEAR, HORIZON_DAYS, LAST_DECISION, TRAIN_CUTOFF
from data import (add_successor_fundamentals, clean_public_float, load_fundamentals, load_prices,
                  load_universe)

FEATURES = ["earnings_yield", "log_mcap", "pos_52w"]
MAX_REPORT_AGE_DAYS = 400  # skip companies whose latest 10-K is older than this


def decision_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each month in [FIRST_DECISION, LAST_DECISION]."""
    s = pd.Series(index, index=index)
    month_ends = s.groupby(index.to_period("M")).max()
    return pd.DatetimeIndex(month_ends[(month_ends >= FIRST_DECISION) & (month_ends <= LAST_DECISION)])


def build_dataset() -> pd.DataFrame:
    path = CACHE_DIR / "dataset.parquet"
    if path.exists():
        return pd.read_parquet(path)

    universe = load_universe()
    fund = load_fundamentals(universe)
    close, adj, sources = load_prices(universe, fund)
    fund = add_successor_fundamentals(fund, sources)
    fund = fund[fund["fy"] >= FIRST_FISCAL_YEAR]

    dates = decision_dates(close.index)
    rolling_hi = close.rolling(252, min_periods=200).max()
    rolling_lo = close.rolling(252, min_periods=200).min()
    pos_52w = (close - rolling_lo) / (rolling_hi - rolling_lo)

    rows = []
    for ticker in close.columns:
        f = fund[fund["ticker"] == ticker]
        if f.empty:
            continue
        f = clean_public_float(close[ticker], f).sort_values("filed")
        if f.empty:
            continue
        c, a = close[ticker], adj[ticker]
        for t in dates:
            known = f[f["filed"] < t]  # filed at least one day before the decision date
            if known.empty:
                continue
            k = known.iloc[-1]
            if (t - k["filed"]).days > MAX_REPORT_AGE_DAYS or pd.isna(c.get(t)):
                continue
            mcap = k["public_float"] * c[t] / k["float_price"]
            end = t + pd.Timedelta(days=HORIZON_DAYS)
            assert end <= TRAIN_CUTOFF
            a_end = a[:end].dropna()
            # The label needs a price within a week of the horizon end; otherwise the
            # stock stopped trading and the return is unknown.
            fwd = a_end.iloc[-1] / a[t] - 1 if (end - a_end.index[-1]).days <= 7 else np.nan
            rows.append(dict(date=t, ticker=ticker, fiscal_year=k["fy"], report_filed=k["filed"],
                             net_income=k["net_income"], mcap=mcap,
                             earnings_yield=k["net_income"] / mcap, log_mcap=np.log(mcap),
                             pos_52w=pos_52w.at[t, ticker], fwd_return=fwd))

    df = pd.DataFrame(rows).dropna(subset=FEATURES + ["fwd_return"]).reset_index(drop=True)
    df["up"] = (df["fwd_return"] > 0).astype(np.float32)
    assert (df["date"] + pd.Timedelta(days=HORIZON_DAYS)).max() <= TRAIN_CUTOFF
    assert (df["report_filed"] < df["date"]).all()
    df.to_parquet(path)
    return df


if __name__ == "__main__":
    df = build_dataset()
    print(df.shape, df["ticker"].nunique(), "companies,", df["date"].nunique(), "months")
    print(df["date"].min().date(), "to", df["date"].max().date())
    print(df[FEATURES + ["fwd_return", "up"]].describe(percentiles=[.01, .5, .99]).round(3).to_string())
