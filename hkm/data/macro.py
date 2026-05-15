"""Macro series for HKM Table 3 correlations.

Pulls the following series at quarterly frequency:
- E/P ratio: Robert Shiller's online data (monthly → quarterly)
- Unemployment: FRED UNRATE (monthly → quarterly)
- Real GDP: FRED GDPC1 (quarterly)
- NFCI: FRED NFCI (weekly → quarterly)
- Realized market volatility: computed from CRSP VW monthly returns

All series are converted to quarterly frequency (last observation of each
quarter), aligned to quarter-end dates.
"""
from __future__ import annotations

import io
import logging
from typing import Any

import numpy as np
import pandas as pd
import pandas_datareader.data as web
import requests

from hkm.data import crsp
from hkm.utils import to_quarterly

logger = logging.getLogger(__name__)

__all__ = [
    "get_ep_ratio",
    "get_unemployment",
    "get_gdp",
    "get_nfci",
    "get_market_volatility",
    "get_all_macro",
    "get_tbill_rate",
]

# Shiller data source URL (XLS or CSV)
_SHILLER_XLS_URL = "http://www.econ.yale.edu/~shiller/data/ie_data.xls"
_SHILLER_CSV_URL = "http://www.econ.yale.edu/~shiller/data/ie_data.csv"

# FRED series IDs
_FRED_UNRATE = "UNRATE"
_FRED_GDPC1 = "GDPC1"
_FRED_NFCI = "NFCI"
_FRED_TB3MS = "TB3MS"


def get_ep_ratio(start_date: str, end_date: str) -> pd.Series:
    """Quarterly S&P 500 earnings-to-price ratio from Shiller's data.

    Downloads Robert Shiller's "Irrational Exuberance" monthly data and
    extracts the E/P ratio.  Converts to quarterly by taking the last month
    of each quarter.

    Parameters
    ----------
    start_date : str
        Start, "YYYY-MM-DD".
    end_date : str
        End, "YYYY-MM-DD".

    Returns
    -------
    pd.Series
        Index: quarter-end dates.  Values: E/P ratio (e.g., 0.04 = 4%).
    """
    df = _download_shiller_data()

    # Shiller data has monthly E and P columns; E/P = E / P
    df = df[(df.index >= pd.Timestamp(start_date)) & (df.index <= pd.Timestamp(end_date))]
    if df.empty:
        return pd.Series(dtype=float, name="ep_ratio")

    ep = df["ep_ratio"].dropna()
    return to_quarterly(ep, method="last").rename("ep_ratio")


def get_unemployment(start_date: str, end_date: str) -> pd.Series:
    """Quarterly U.S. civilian unemployment rate from FRED.

    Downloads FRED series UNRATE (monthly) and aggregates to quarterly
    by taking the last month of each quarter.

    Parameters
    ----------
    start_date : str
        Start, "YYYY-MM-DD".
    end_date : str
        End, "YYYY-MM-DD".

    Returns
    -------
    pd.Series
        Index: quarter-end dates.  Values: unemployment rate (%).
    """
    monthly = web.DataReader(_FRED_UNRATE, "fred", start_date, end_date)
    monthly.index = pd.to_datetime(monthly.index)
    series = monthly.iloc[:, 0].rename("unemployment")
    return to_quarterly(series, method="last").rename("unemployment")


def get_gdp(start_date: str, end_date: str) -> pd.Series:
    """Quarterly U.S. real GDP (seasonally adjusted) from FRED.

    Downloads FRED series GDPC1 (quarterly, BEA).

    Parameters
    ----------
    start_date : str
        Start, "YYYY-MM-DD".
    end_date : str
        End, "YYYY-MM-DD".

    Returns
    -------
    pd.Series
        Index: quarter-end dates.  Values: real GDP in billions of chained
        2017 dollars.
    """
    quarterly = web.DataReader(_FRED_GDPC1, "fred", start_date, end_date)
    quarterly.index = pd.to_datetime(quarterly.index)
    series = quarterly.iloc[:, 0].rename("gdp")
    # GDPC1 is already quarterly; align dates to quarter-ends
    return to_quarterly(series, method="last").rename("gdp")


def get_nfci(start_date: str, end_date: str) -> pd.Series:
    """Quarterly Chicago Fed NFCI from FRED.

    Downloads FRED series NFCI (weekly) and aggregates to quarterly by
    taking the last weekly observation in each quarter.

    Parameters
    ----------
    start_date : str
        Start, "YYYY-MM-DD".
    end_date : str
        End, "YYYY-MM-DD".

    Returns
    -------
    pd.Series
        Index: quarter-end dates.  Values: NFCI level (standardized;
        positive = tighter-than-average conditions).
    """
    weekly = web.DataReader(_FRED_NFCI, "fred", start_date, end_date)
    weekly.index = pd.to_datetime(weekly.index)
    series = weekly.iloc[:, 0].rename("nfci")
    return to_quarterly(series, method="last").rename("nfci")


def get_market_volatility(start_date: str, end_date: str, engine: Any = None) -> pd.Series:
    """Quarterly realized volatility of the CRSP value-weighted index.

    Computes realized variance within each quarter as:

        RealVar_t = Σ_{m=1}^{3} r_m^2

    where r_m is the monthly VW return.  Annualized realized vol:

        RealVol_t = sqrt(RealVar_t × 4)

    Parameters
    ----------
    start_date : str
        Start, "YYYY-MM-DD".
    end_date : str
        End, "YYYY-MM-DD".
    engine : sqlalchemy.Engine | None
        Optional WRDS engine.

    Returns
    -------
    pd.Series
        Index: quarter-end dates.  Values: annualized realized vol.
    """
    monthly = crsp.get_vw_index_returns(start_date, end_date, engine=engine)

    if monthly.empty:
        return pd.Series(dtype=float, name="market_vol")

    monthly = monthly.set_index("date")["vwretd"]
    monthly.index = pd.to_datetime(monthly.index)

    # Assign each month to its quarter
    monthly_df = monthly.to_frame("vwretd")
    monthly_df["quarter"] = monthly_df.index.to_period("Q")

    # Realized variance = sum of squared monthly returns per quarter
    realvar = monthly_df.groupby("quarter")["vwretd"].apply(
        lambda x: (x**2).sum()
    )
    realvol = np.sqrt(realvar * 4)  # annualize

    # Convert Period index to Timestamp (quarter-end)
    realvol.index = realvol.index.to_timestamp("D", how="end")
    realvol = realvol.rename("market_vol")
    return realvol


def get_tbill_rate(start_date: str, end_date: str) -> pd.Series:
    """Quarterly 3-month T-bill rate from FRED.

    Downloads FRED series TB3MS (monthly) and aggregates to quarterly.

    Parameters
    ----------
    start_date : str
        Start, "YYYY-MM-DD".
    end_date : str
        End, "YYYY-MM-DD".

    Returns
    -------
    pd.Series
        Index: quarter-end dates.  Values: T-bill rate (annualized %).
    """
    monthly = web.DataReader(_FRED_TB3MS, "fred", start_date, end_date)
    monthly.index = pd.to_datetime(monthly.index)
    series = monthly.iloc[:, 0].rename("tbill")
    return to_quarterly(series, method="last").rename("tbill")


def get_all_macro(
    start_date: str = "1970-01-01",
    end_date: str = "2012-12-31",
    engine: Any = None,
) -> pd.DataFrame:
    """Return all macro series aligned to quarterly dates.

    Parameters
    ----------
    start_date : str
        Start, "YYYY-MM-DD".
    end_date : str
        End, "YYYY-MM-DD".
    engine : sqlalchemy.Engine | None
        Optional WRDS engine (used for market volatility from CRSP).

    Returns
    -------
    pd.DataFrame
        Columns: [date, ep_ratio, unemployment, gdp, nfci, market_vol]
        Quarterly frequency.
    """
    ep = get_ep_ratio(start_date, end_date)
    unemp = get_unemployment(start_date, end_date)
    gdp = get_gdp(start_date, end_date)
    nfci = get_nfci(start_date, end_date)
    vol = get_market_volatility(start_date, end_date, engine=engine)

    # Align on a common quarterly index
    df = pd.DataFrame({
        "ep_ratio": ep,
        "unemployment": unemp,
        "gdp": gdp,
        "nfci": nfci,
        "market_vol": vol,
    })
    df.index = pd.to_datetime(df.index)
    df = df.reset_index().rename(columns={"index": "date"})
    return df


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _download_shiller_data() -> pd.DataFrame:
    """Download and parse Shiller's monthly S&P 500 data.

    Tries the XLS format first (requires xlrd), then the CSV version.

    Returns
    -------
    pd.DataFrame
        Monthly DataFrame with columns including ``ep_ratio``.
        Index: pd.DatetimeIndex (month-end).

    Raises
    ------
    RuntimeError
        If neither data source can be retrieved.
    """
    # Try XLS first
    _xls_err: str = ""
    try:
        response = requests.get(_SHILLER_XLS_URL, timeout=30)
        response.raise_for_status()
        xls = pd.read_excel(
            io.BytesIO(response.content),
            sheet_name="Data",
            skiprows=7,
            engine="xlrd",
        )
        return _parse_shiller_xls(xls)
    except Exception as e_xls:
        _xls_err = str(e_xls)
        logger.warning("Could not load Shiller XLS: %s. Trying CSV.", e_xls)

    # Fallback: try CSV version (may not always exist)
    try:
        response = requests.get(_SHILLER_CSV_URL, timeout=30)
        response.raise_for_status()
        csv = pd.read_csv(io.StringIO(response.text), skiprows=7)
        return _parse_shiller_xls(csv)
    except Exception as e_csv:
        raise RuntimeError(
            f"Cannot download Shiller data from {_SHILLER_XLS_URL} or "
            f"{_SHILLER_CSV_URL}. "
            f"XLS error: {_xls_err}. CSV error: {e_csv}. "
            "Download manually and place at data-raw/shiller_ie_data.csv."
        ) from e_csv


def _parse_shiller_xls(raw: pd.DataFrame) -> pd.DataFrame:
    """Parse Shiller XLS/CSV into a clean monthly DataFrame with ep_ratio.

    The Shiller data format (row 7+):
    Column A: Date (YYYY.MM format, e.g., 1871.01)
    Column B: P  (S&P price)
    Column C: D  (dividends)
    Column D: E  (earnings)
    Column E: CPI
    Column F: Date fraction
    Column G: Rate GS10
    Column H: Real Price
    Column I: Real Dividend
    Column J: Real Earnings
    Column K: CAPE (P/E10 or CAPE)

    E/P = E / P (note: Shiller uses 10-year smoothed CAPE elsewhere,
    but raw E/P = annual earnings / price).
    """
    # Keep only numeric rows
    df = raw.copy()

    # Find the date column (first column with YYYY.MM values)
    col0 = df.columns[0]
    df = df.dropna(subset=[col0])
    # Remove rows where date column is not numeric
    df = df[pd.to_numeric(df[col0], errors="coerce").notna()]
    df[col0] = pd.to_numeric(df[col0])

    # Assign standard column names based on position
    cols = list(df.columns)
    rename = {}
    if len(cols) >= 1:
        rename[cols[0]] = "date_frac"  # e.g. 1871.01
    if len(cols) >= 2:
        rename[cols[1]] = "price"
    if len(cols) >= 3:
        rename[cols[2]] = "dividend"
    if len(cols) >= 4:
        rename[cols[3]] = "earnings"
    df = df.rename(columns=rename)

    # Parse date: 1871.01 → 1871-01-31
    def _frac_to_date(f: float) -> pd.Timestamp | None:
        try:
            year = int(f)
            month_frac = round((f - year) * 100)
            month = max(1, min(12, month_frac))
            return pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
        except Exception:
            return None

    df["date"] = df["date_frac"].apply(_frac_to_date)
    df = df.dropna(subset=["date"])
    df = df.set_index("date")

    # Compute E/P ratio
    # Earnings are reported as trailing 12-month earnings per share.
    # Price and earnings must both be positive.
    price = pd.to_numeric(df.get("price", pd.Series(dtype=float)), errors="coerce")
    earnings = pd.to_numeric(df.get("earnings", pd.Series(dtype=float)), errors="coerce")

    ep = earnings / price
    df["ep_ratio"] = ep

    return df[["ep_ratio"]]
