"""Shared settings. The cutoff below is the single guard against look-ahead bias."""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
MODEL_DIR = ROOT / "models"

# Nothing dated after this day may be loaded for training: no prices, no filings.
# 2021-2026 is reserved for the out-of-sample test.
TRAIN_CUTOFF = pd.Timestamp("2020-12-31")

# The universe: S&P 500 members on this date (last trading day of 2012).
UNIVERSE_DATE = pd.Timestamp("2012-12-31")

# Only use 10-K reports for these fiscal years.
FIRST_FISCAL_YEAR = 2012

# Each sample is a month-end decision date; its label is the next 12 months' return,
# so the last usable decision date is one year before the cutoff.
HORIZON_DAYS = 365
FIRST_DECISION = pd.Timestamp("2013-01-31")
LAST_DECISION = TRAIN_CUTOFF - pd.Timedelta(days=HORIZON_DAYS)

# The SEC requires a contact in the User-Agent. Set EDGAR_IDENTITY to your own.
EDGAR_IDENTITY = os.environ.get("EDGAR_IDENTITY", "market-predictor tom.smith@gmail.com")
