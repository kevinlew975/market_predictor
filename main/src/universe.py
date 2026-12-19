"""Build the FY2012 S&P 500 universe with each company's SEC CIK.

Source: the Wikipedia S&P 500 list as it stood on 2012-12-29 (revision 530268767),
saved in data/wiki_sp500_2012-12-29.html. Today's tickers are unreliable for 2012
companies (renames, reused tickers, new holding-company CIKs), so each company is
matched by name to the 10-K filers in the SEC's 2013 filing index.

Run directly to rebuild data/universe_2012.csv.
"""
import difflib
import re

import pandas as pd

from config import CACHE_DIR, DATA_DIR
from data import _ticker_to_cik

SUFFIXES = r"\b(the|inc|incorporated|corp|corporation|co|company|companies|ltd|limited|plc|" \
           r"lp|llc|nv|sa|ag|group|holdings?|international|intl|de|new|cos|trust|bancorp|" \
           r"class [ab]|cl [ab])\b"

# Matches checked by hand where the 2012 name and the SEC filer name differ too much
# for automatic matching. Values are CIKs of the 2012 filer.
MANUAL_CIK: dict[str, int] = {
    "ADM": 7084,      # ARCHER DANIELS MIDLAND CO
    "BBY": 764478,    # BEST BUY CO INC
    "HRB": 12659,     # H&R BLOCK INC
    "SCHW": 316709,   # SCHWAB CHARLES CORP
    "COST": 909832,   # COSTCO WHOLESALE CORP
    "DVA": 927066,    # DAVITA HEALTHCARE PARTNERS INC
    "ETFC": 1015780,  # E TRADE FINANCIAL CORP
    "EXPD": 746515,   # EXPEDITORS INTERNATIONAL OF WASHINGTON
    "IFF": 51253,     # INTERNATIONAL FLAVORS & FRAGRANCES
    "PHM": 822416,    # PULTEGROUP INC
    "RHI": 315213,    # HALF ROBERT INTERNATIONAL INC
    "HOT": 316206,    # STARWOOD HOTEL & RESORTS WORLDWIDE
    "TROW": 1113169,  # PRICE T ROWE GROUP INC
    "TSO": 50104,     # TESORO CORP
    "WPI": 884629,    # Watson Pharmaceuticals, renamed Actavis in Jan 2013
    "XL": 875159,     # XL GROUP PLC
    "ZION": 109380,   # ZIONS BANCORPORATION
}


def _norm(name: str) -> str:
    s = re.sub(r"/.*$", "", name)  # EDGAR state tags such as "/PA/"
    s = s.lower().replace("&", " and ").replace("int'l", "international")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = re.sub(SUFFIXES, " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _tenk_filers_2013() -> pd.DataFrame:
    rows = []
    for q in range(1, 5):
        path = CACHE_DIR / "edgar_index" / f"2013Q{q}.idx"
        lines = path.read_text(errors="ignore").splitlines()
        start = next(i for i, l in enumerate(lines) if l.startswith("-----")) + 1
        for l in lines[start:]:
            if l[62:74].strip() in ("10-K", "10-K405", "10-KT"):
                rows.append((l[:62].strip(), int(l[74:86])))
    df = pd.DataFrame(rows, columns=["sec_name", "cik"]).drop_duplicates("cik")
    df["norm"] = df["sec_name"].map(_norm)
    return df


def build() -> pd.DataFrame:
    wiki = pd.read_html(DATA_DIR / "wiki_sp500_2012-12-29.html")[0]
    wiki = wiki.rename(columns={"Ticker symbol": "ticker", "Company": "company", "GICS Sector": "sector"})
    wiki = wiki[["ticker", "company", "sector"]]

    filers = _tenk_filers_2013()
    by_cik = filers.set_index("cik")
    by_norm = filers.groupby("norm")["cik"].first()
    current = _ticker_to_cik()

    out = []
    for r in wiki.itertuples():
        n = _norm(r.company)
        cik, how, score = None, None, 0.0
        cur = current.get(r.ticker.replace(".", "-"))
        if r.ticker in MANUAL_CIK:
            cik, how, score = MANUAL_CIK[r.ticker], "manual", 1.0
        elif cur in by_cik.index:
            score = difflib.SequenceMatcher(None, n, by_cik.loc[cur, "norm"]).ratio()
            if score >= 0.6:
                cik, how = cur, "current_ticker"
        if cik is None and n in by_norm.index:
            cik, how, score = int(by_norm[n]), "exact_name", 1.0
        if cik is None:
            best = difflib.get_close_matches(n, by_norm.index, n=1, cutoff=0.0)
            if best:
                score = difflib.SequenceMatcher(None, n, best[0]).ratio()
                cik, how = int(by_norm[best[0]]), "fuzzy_name"
        sec_name = by_cik.loc[cik, "sec_name"] if cik in by_cik.index else None
        out.append(dict(ticker=r.ticker, company=r.company, sector=r.sector, cik=cik,
                        sec_name=sec_name, match=how, score=round(score, 2)))
    return pd.DataFrame(out)


if __name__ == "__main__":
    df = build()
    pd.set_option("display.width", 200)
    print(df["match"].value_counts())
    weak = df[(df["match"] == "fuzzy_name") | (df["score"] < 0.8)]
    print(weak.to_string())
    df.to_csv(DATA_DIR / "universe_2012.csv", index=False)
