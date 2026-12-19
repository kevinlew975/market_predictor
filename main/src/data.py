"""Download and cache the raw inputs: universe, SEC fundamentals, prices.

Every loader drops anything dated after TRAIN_CUTOFF before it is cached or returned.
"""
import json
import re
import time

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from config import CACHE_DIR, DATA_DIR, EDGAR_IDENTITY, TRAIN_CUTOFF

SEC_HEADERS = {"User-Agent": EDGAR_IDENTITY}
NET_INCOME_CONCEPTS = [
    "NetIncomeLoss",
    "NetIncomeLossAvailableToCommonStockholdersBasic",
    "ProfitLoss",
]


def load_universe() -> pd.DataFrame:
    """S&P 500 members on 2012-12-29 with their SEC CIK (built by universe.py)."""
    return pd.read_csv(DATA_DIR / "universe_2012.csv")


def _ticker_to_cik() -> dict[str, int]:
    path = CACHE_DIR / "company_tickers.json"
    if not path.exists():
        r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=SEC_HEADERS, timeout=30)
        r.raise_for_status()
        path.write_text(r.text)
    data = json.loads(path.read_text())
    return {v["ticker"].upper(): int(v["cik_str"]) for v in data.values()}


def _annual_facts(raw: dict) -> pd.DataFrame:
    """One row per 10-K filing: net income for the fiscal year and the public float.

    Keeps only filings dated on or before TRAIN_CUTOFF and with the original 10-K
    (amendments are ignored, so values are what the market first saw).
    """
    usgaap = raw.get("facts", {}).get("us-gaap", {})
    dei = raw.get("facts", {}).get("dei", {})

    rows = []
    for concept_rank, concept in enumerate(NET_INCOME_CONCEPTS):
        for e in usgaap.get(concept, {}).get("units", {}).get("USD", []):
            if e.get("form") != "10-K" or "start" not in e:
                continue
            days = (pd.Timestamp(e["end"]) - pd.Timestamp(e["start"])).days
            if not 350 <= days <= 380:
                continue
            rows.append(dict(accn=e["accn"], filed=e["filed"], fy=e.get("fy"), end=e["end"],
                             net_income=e["val"], rank=concept_rank))
    ni = pd.DataFrame(rows)
    if ni.empty:
        return ni

    ni["filed"] = pd.to_datetime(ni["filed"])
    ni["end"] = pd.to_datetime(ni["end"])
    ni = ni[ni["filed"] <= TRAIN_CUTOFF]
    # A 10-K also repeats prior years; keep the period that ends latest in each filing,
    # then the most preferred concept.
    ni = ni[ni["end"] == ni.groupby("accn")["end"].transform("max")]
    ni = ni.sort_values(["accn", "rank"]).drop_duplicates("accn")

    floats = []
    for e in dei.get("EntityPublicFloat", {}).get("units", {}).get("USD", []):
        if e.get("form") == "10-K":
            floats.append(dict(accn=e["accn"], float_date=e["end"], public_float=e["val"]))
    fl = pd.DataFrame(floats, columns=["accn", "float_date", "public_float"])
    fl["float_date"] = pd.to_datetime(fl["float_date"])
    fl = fl.sort_values("float_date").drop_duplicates("accn", keep="last")

    out = ni.merge(fl, on="accn", how="left")
    # Original filing for each fiscal year end only.
    out = out.sort_values("filed").drop_duplicates("end", keep="first")
    return out[["accn", "filed", "fy", "end", "net_income", "float_date", "public_float"]]


def load_fundamentals(universe: pd.DataFrame) -> pd.DataFrame:
    path = CACHE_DIR / "fundamentals.parquet"
    if path.exists():
        return pd.read_parquet(path)

    frames = []
    for i, r in enumerate(universe.itertuples()):
        raw = _fetch_facts(int(r.cik))
        if raw is None:
            print(f"  no SEC facts for {r.ticker}")
            continue
        df = _annual_facts(raw)  # post-cutoff filings are dropped here, before caching
        if df.empty:
            continue
        df.insert(0, "ticker", r.ticker)
        frames.append(df)
        if i % 100 == 0:
            print(f"  fundamentals {i}/{len(universe)}")

    out = pd.concat(frames, ignore_index=True)
    assert out["filed"].max() <= TRAIN_CUTOFF
    out.to_parquet(path)
    return out


def _download(yf_tickers: list[str], batch: int = 50) -> pd.DataFrame:
    """Yahoo daily prices, in batches with retries. `end` is exclusive: stops at TRAIN_CUTOFF."""
    frames, todo = [], list(yf_tickers)
    for attempt in range(3):
        failed = []
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            px = yf.download(chunk, start="2011-06-01", end=TRAIN_CUTOFF + pd.Timedelta(days=1),
                             auto_adjust=False, progress=False, threads=True, group_by="column")
            got = set()
            if "Close" in px.columns.get_level_values(0):
                px = px[["Close", "Adj Close"]].dropna(how="all", axis=1)
                if "Close" in px.columns.get_level_values(0):
                    got = set(px["Close"].columns)
                    frames.append(px)
            failed += [t for t in chunk if t not in got]
            time.sleep(2)
        print(f"  prices: round {attempt + 1}, {len(failed)} of {len(todo)} tickers missing")
        todo = failed
        if not todo:
            break
        time.sleep(30 * (attempt + 1))
    return pd.concat(frames, axis=1)


def _usable(series: pd.Series) -> bool:
    """The Yahoo series must already exist in 2012, or it belongs to a later company."""
    s = series.dropna()
    return len(s) > 0 and s.index.min() <= pd.Timestamp("2013-01-31")


def clean_public_float(close: pd.Series, fundamentals: pd.DataFrame) -> pd.DataFrame:
    """Attach the price on each float date and fix floats reported in thousands or millions.

    public float / price is roughly the split-adjusted float share count, which changes
    slowly. A value off from the company's median by about 1,000x or 1,000,000x is a
    units error in the filing, and is rescaled.
    """
    s = close.dropna()
    f = fundamentals.dropna(subset=["float_date", "public_float"])
    f = f[(f["float_date"] >= s.index.min()) & (f["public_float"] > 0)].copy()
    if f.empty:
        return f.assign(float_price=[], log_ratio=[])
    f["float_price"] = s.asof(pd.DatetimeIndex(f["float_date"])).to_numpy()
    log_ratio = np.log10(f["public_float"] / f["float_price"])
    k = np.round((log_ratio - log_ratio.median()) / 3)
    f["public_float"] = f["public_float"] / 1000.0 ** k
    f["log_ratio"] = np.log(f["public_float"] / f["float_price"])
    return f


def float_fit(close: pd.Series, fundamentals: pd.DataFrame) -> tuple[int, float, float]:
    """How well a price series fits a company's SEC filings.

    Returns (years, share of years more than 3x off the median float/price ratio,
    median year-over-year change in log(float/price)). For the right company the
    ratio is nearly constant; a different company's prices drift away from it.
    """
    f = clean_public_float(close, fundamentals).drop_duplicates("float_date")
    if len(f) < 3:
        return len(f), 0.0, float("nan")
    lr = f.sort_values("float_date")["log_ratio"]
    miss = float((np.abs(lr - lr.median()) > np.log(3)).mean())
    return len(f), miss, float(lr.diff().abs().median())


MAX_MISMATCH_SHARE = 1 / 3
# Stricter bar when the SEC now assigns the 2012 ticker to another CIK (a successor
# holding company, or a different company that reused the ticker).
MAX_YOY_IF_TICKER_REASSIGNED = 0.05


def load_prices(universe: pd.DataFrame, fundamentals: pd.DataFrame
                ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Daily close (split-adjusted) and adjusted close (total return), through TRAIN_CUTOFF.

    For each 2012 company, tries its 2012 ticker and then the tickers the SEC lists today
    for the same CIK (renames). The first Yahoo series that starts by 2013 and passes
    the float-share check is used. Returns (close, adj_close, sources).
    """
    path = CACHE_DIR / "prices.parquet"
    src_path = CACHE_DIR / "price_sources.csv"
    if not path.exists():
        current = _ticker_to_cik()
        cik_to_current: dict[int, list[str]] = {}
        for t, c in current.items():
            cik_to_current.setdefault(c, []).append(t)

        names = {int(v["cik_str"]): v["title"]
                 for v in json.loads((CACHE_DIR / "company_tickers.json").read_text()).values()}
        cands = {}
        for r in universe.itertuples():
            t = r.ticker.replace(".", "-")
            # Renamed companies: the SEC's current tickers for the same CIK, skipping
            # preferred shares, notes and other classes (tickers with "-").
            renamed = [c for c in cik_to_current.get(int(r.cik), []) if c != t and "-" not in c]
            cands[r.ticker] = [t] + renamed[:1]

        raw_path = CACHE_DIR / "prices_raw.parquet"
        if not raw_path.exists():
            _download(sorted({c for cs in cands.values() for c in cs})).to_parquet(raw_path)
        raw = pd.read_parquet(raw_path)
        fund_by_ticker = dict(tuple(fundamentals.groupby("ticker")))
        cols, rows = {}, []
        for r in universe.itertuples():
            tk, cs = r.ticker, cands[r.ticker]
            fund = fund_by_ticker.get(tk, fundamentals.iloc[:0])
            best, best_yoy, notes = None, np.inf, []
            for c in cs:
                if ("Close", c) not in raw.columns or not _usable(raw[("Close", c)]):
                    notes.append(f"{c}: no Yahoo history from 2012")
                    continue
                n, miss, yoy = float_fit(raw[("Close", c)], fund)
                owner = current.get(c)
                reassigned = owner is not None and owner != int(r.cik)
                fits = yoy <= MAX_YOY_IF_TICKER_REASSIGNED or (n < 3 and _same_first_word(names.get(owner, ""), r.company))
                if miss > MAX_MISMATCH_SHARE or (reassigned and not fits):
                    notes.append(f"{c}: rejected, prices do not fit SEC float (yoy={yoy:.3f}, n={n})")
                    continue
                score = yoy if yoy == yoy else MAX_YOY_IF_TICKER_REASSIGNED
                if score < best_yoy:
                    best, best_yoy = c, score
            owner = current.get(best) if best else None
            successor = owner if owner is not None and owner != int(r.cik) else None
            rows.append(dict(ticker=tk, yahoo=best, successor_cik=successor,
                             tried=" ".join(cs), note="; ".join(notes)))
            if best:
                for f in ("Close", "Adj Close"):
                    cols[(f, tk)] = raw[(f, best)]
        px = pd.DataFrame(cols)
        px.columns = pd.MultiIndex.from_tuples(px.columns)
        px.to_parquet(path)
        pd.DataFrame(rows).to_csv(src_path, index=False)

    px = pd.read_parquet(path)
    px = px[px.index <= TRAIN_CUTOFF]
    return px["Close"], px["Adj Close"], pd.read_csv(src_path)


def _same_first_word(a: str, b: str) -> bool:
    first = lambda x: re.sub(r"[^a-z0-9 ]", "", x.lower()).split()[:1]
    return bool(first(a)) and first(a) == first(b)


def _fetch_facts(cik: int) -> dict | None:
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json"
    for attempt in range(3):
        resp = requests.get(url, headers=SEC_HEADERS, timeout=60)
        time.sleep(0.15)  # SEC asks for at most 10 requests per second
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code == 404:
            return None
        time.sleep(2 * (attempt + 1))
    return None


def add_successor_fundamentals(fundamentals: pd.DataFrame, sources: pd.DataFrame) -> pd.DataFrame:
    """Continue each company's 10-K history under its successor CIK.

    Some 2012 companies moved into a new holding company before 2021 (Google into
    Alphabet, ICE, Medtronic, ...). Their later 10-Ks are filed under the new CIK, which
    was accepted only after its prices fit the 2012 company's filings.
    """
    path = CACHE_DIR / "fundamentals_successors.parquet"
    if not path.exists():
        frames = []
        for r in sources.dropna(subset=["successor_cik"]).itertuples():
            raw = _fetch_facts(int(r.successor_cik))
            df = _annual_facts(raw) if raw else pd.DataFrame()  # drops post-cutoff filings
            if df.empty:
                continue
            last_end = fundamentals.loc[fundamentals["ticker"] == r.ticker, "end"].max()
            df = df[df["end"] > last_end] if pd.notna(last_end) else df
            df.insert(0, "ticker", r.ticker)
            frames.append(df)
        extra = pd.concat(frames, ignore_index=True) if frames else fundamentals.iloc[:0]
        extra.to_parquet(path)
    extra = pd.read_parquet(path)
    out = pd.concat([fundamentals, extra], ignore_index=True)
    assert out["filed"].max() <= TRAIN_CUTOFF
    return out.sort_values(["ticker", "filed"]).reset_index(drop=True)
