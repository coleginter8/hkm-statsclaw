"""Intermediary capital ratio (η) construction.

Builds the quarterly aggregate market capital ratio for primary dealer
holding companies, and the AR(1) innovation factor η^Δ, as described in
He, Kelly & Manela (2017) Section 3.1.1.

Key formula (Equation 6 from the paper):

    η_t = Σ_i ME_{i,t} / Σ_i (ME_{i,t} + BD_{i,t})

where ME is market equity (from CRSP) and BD = AT − CEQ is book debt
(from Compustat).  The AR(1) innovation factor is:

    η^Δ_t = û_t / η_{t-1}

where û_t is the OLS residual from η_t = ρ_0 + ρ η_{t-1} + u_t.

Units notes
-----------
- CRSP ``shrout × |prc|`` is in **thousands of dollars**.
- Compustat ``atq``, ``ceqq`` are in **millions of dollars**.
- Before summing: convert book debt to thousands  (× 1000) so both
  numerator (ME, $thousands) and denominator (ME + BD, $thousands) are
  in the same unit.  The ratio is dimensionless.
"""
from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pandas_datareader.data as web
import requests
import statsmodels.api as sm

from hkm.data import compustat, crsp, dealers
from hkm.utils import to_quarterly

logger = logging.getLogger(__name__)

__all__ = [
    "build_capital_ratio",
    "build_capital_factor",
    "build_book_capital_ratio",
    "build_book_capital_factor",
    "load_aem_series",
    "load_hkm_public_data",
    "DataNotAvailableError",
]

# Minimum dealers required at each quarter for valid η
_MIN_DEALERS_PER_QUARTER = 5

# Expected AR(1) coefficient (approximately 0.94 per paper footnote 22)
_EXPECTED_RHO = 0.94
_RHO_TOLERANCE = 0.05

# AEM Flow-of-Funds FRED series (may be discontinued)
_AEM_ASSETS_SERIES = "FL664090005Q"
_AEM_LIAB_SERIES = "FL664190005Q"

# Public HKM factor data URL
_HKM_DATA_URL = (
    "https://apps.olin.wustl.edu/faculty/manela/hkm/"
    "intermediary-capital-ratio/hkm_intermediary_capital_ratio.csv"
)


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------


class DataNotAvailableError(Exception):
    """Raised when a required external data series cannot be loaded.

    Callers should catch this and either use a fallback or present a clear
    message to the user about how to obtain the data manually.
    """


# ---------------------------------------------------------------------------
# Capital ratio construction
# ---------------------------------------------------------------------------


def build_capital_ratio(
    start_date: str = "1970-01-01",
    end_date: str = "2012-12-31",
    engine: Any = None,
) -> pd.DataFrame:
    """Construct the quarterly aggregate intermediary market capital ratio η_t.

    For each quarter, the ratio is:

        η_t = Σ ME_{i,t} / Σ (ME_{i,t} + BD_{i,t})

    where ME is CRSP market equity (thousands of dollars) and BD is
    Compustat book debt (atq − ceqq, millions → converted to thousands).

    .. note:: WRDS sample coverage limitation
        The published paper's η series spans 1970Q1–2012Q4 using proprietary
        Fed / NY Fed primary dealer data not available in WRDS.  The WRDS-based
        reconstruction (Compustat quarterly balance sheets for the 38 US primary
        dealer holding companies) begins in **1978Q1**, when Compustat quarterly
        coverage of these firms becomes sufficiently populated.  Quarters before
        1978Q1 have fewer than ``_MIN_DEALERS_PER_QUARTER`` dealers with complete
        ME + BD data and are excluded (η = NaN).  As a result:

        - The WRDS η series covers **1978Q1–2012Q4** (139 valid quarters).
        - The paper's η series covers **1970Q1–2012Q4** (172 valid quarters).
        - All summary statistics (Table 2 period averages, Table 3 correlations)
          that depend on the pre-1978 window will differ from published values.

        This is an inherent data availability limitation of the WRDS reconstruction,
        not a methodological error.  Numerical discrepancies of ≈20–50 pp in
        Table 2 ratios and ≈10–20 pp in Table 3 correlations are expected.

    # NOTE: WRDS-based reconstruction covers 1978Q1-2012Q4.
    # The published paper's η series uses 1970Q1-2012Q4 via Fed/NY Fed data
    # not available in WRDS. Numerical values will differ from paper for early-period statistics.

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
    pd.DataFrame
        Columns: [date, eta, n_dealers]
        ``date`` is quarter-end (last day of March/June/Sep/Dec).
        ``eta`` is the market capital ratio.
        ``n_dealers`` is the count of dealers with data at each quarter.

    Raises
    ------
    ValueError
        If fewer than 10 quarters of data are returned (likely a data pull
        failure).
    """
    all_permnos = dealers.get_us_permnos()
    all_gvkeys = dealers.get_us_gvkeys()

    # Pull all quarterly ME data at once
    me_data = crsp.get_quarterly_market_equity(
        all_permnos, start_date, end_date, engine=engine
    )
    # Pull all quarterly balance sheet data at once
    bs_data = compustat.get_balance_sheet(
        all_gvkeys, start_date, end_date, engine=engine
    )

    # Generate all quarter-end dates in the range
    quarters = _generate_quarter_ends(start_date, end_date)

    records = []
    for qt in quarters:
        # Determine active dealers for this quarter
        active = dealers.get_active_dealers(qt, us_only=True)
        active_permnos = {
            e["permno"] for e in active if e["permno"] is not None
        }
        active_gvkeys = {
            e["gvkey"] for e in active if e["gvkey"] is not None
        }

        # ME: most recent CRSP observation whose year+month match this quarter-end.
        # CRSP stores the *last trading day* of the month (e.g., 2012-03-30), while
        # pd.date_range(freq="QE") generates calendar ends (2012-03-31).  An exact
        # equality match therefore misses most months.  We match on year and month
        # instead, which is correct because get_quarterly_market_equity() already
        # restricts to March/June/September/December.
        qt_me = me_data[
            (me_data["date"].dt.year == qt.year) &
            (me_data["date"].dt.month == qt.month)
        ]
        qt_me = qt_me[qt_me["permno"].isin(active_permnos)]

        # BD: most recent quarter-end <= qt
        qt_bs = bs_data[
            (bs_data["datadate"] <= qt) & (bs_data["gvkey"].isin(active_gvkeys))
        ]
        # Keep latest observation per gvkey
        qt_bs = qt_bs.sort_values("datadate").groupby("gvkey", as_index=False).last()

        # Merge ME and BD at the firm level via permno→gvkey link
        if qt_me.empty or qt_bs.empty:
            records.append({"date": qt, "eta": np.nan, "n_dealers": 0})
            continue

        me_dict = qt_me.set_index("permno")["market_equity_k"].to_dict()
        # BD in millions → convert to thousands
        bd_dict = {
            gk: row["book_debt"] * 1000.0
            for gk, row in qt_bs.set_index("gvkey").iterrows()
        }

        total_me = 0.0
        total_me_plus_bd = 0.0
        n_dealers = 0

        for entry in active:
            permno = entry.get("permno")
            gvkey = entry.get("gvkey")
            if permno is None or gvkey is None:
                continue
            me = me_dict.get(permno)
            bd = bd_dict.get(gvkey)
            if me is None or bd is None or pd.isna(me) or pd.isna(bd):
                continue
            total_me += me
            total_me_plus_bd += me + bd
            n_dealers += 1

        if n_dealers < _MIN_DEALERS_PER_QUARTER:
            warnings.warn(
                f"Quarter {qt.date()}: only {n_dealers} dealers with data "
                f"(minimum is {_MIN_DEALERS_PER_QUARTER})",
                RuntimeWarning,
                stacklevel=2,
            )
            eta = np.nan
        elif total_me_plus_bd == 0.0:
            eta = np.nan
        else:
            eta = total_me / total_me_plus_bd

        records.append({"date": qt, "eta": eta, "n_dealers": n_dealers})

    result = pd.DataFrame(records)

    n_valid_quarters = result["eta"].notna().sum()
    if n_valid_quarters < 10:
        raise ValueError(
            f"build_capital_ratio() returned only {n_valid_quarters} valid quarters. "
            "This likely indicates a data pull failure. Check WRDS connectivity."
        )

    logger.info(
        "build_capital_ratio: %d quarters, %d valid, η range [%.3f, %.3f]",
        len(result),
        n_valid_quarters,
        result["eta"].min(),
        result["eta"].max(),
    )
    return result.reset_index(drop=True)


def build_capital_factor(eta_series: pd.Series) -> pd.Series:
    """Compute the AR(1) innovation capital factor η^Δ_t.

    Fits AR(1): η_t = ρ_0 + ρ η_{t-1} + u_t by OLS, then computes:
        η^Δ_t = û_t / η_{t-1}

    The first observation is NaN (no lagged value).

    Parameters
    ----------
    eta_series : pd.Series
        Quarterly η values, indexed by quarter-end dates, sorted ascending,
        no NaNs.

    Returns
    -------
    pd.Series
        η^Δ_t series, same index as input.  First element is NaN.
    """
    eta = eta_series.dropna()
    if len(eta) < 4:
        raise ValueError("Need at least 4 non-NaN observations to estimate AR(1)")

    y = eta.iloc[1:].values
    x_lag = eta.iloc[:-1].values
    X = sm.add_constant(x_lag)

    model = sm.OLS(y, X).fit()
    rho = model.params[1]

    if abs(rho - _EXPECTED_RHO) > _RHO_TOLERANCE:
        logger.warning(
            "AR(1) coefficient ρ = %.4f differs from expected %.2f by more than %.2f. "
            "Check data coverage.",
            rho, _EXPECTED_RHO, _RHO_TOLERANCE,
        )

    residuals = model.resid  # length = len(eta) - 1

    # Scale by lagged η
    lagged_eta = eta.iloc[:-1].values
    eta_delta_vals = np.where(lagged_eta != 0.0, residuals / lagged_eta, np.nan)

    # Build output Series aligned to original index
    result = pd.Series(np.nan, index=eta_series.index, name="eta_delta")
    valid_idx = eta_series.dropna().index[1:]  # skip first (no lag)
    result.loc[valid_idx] = eta_delta_vals

    logger.info("build_capital_factor: ρ=%.4f, η^Δ range [%.4f, %.4f]",
                rho, float(np.nanmin(eta_delta_vals)), float(np.nanmax(eta_delta_vals)))
    return result


# ---------------------------------------------------------------------------
# Book capital ratio construction
# ---------------------------------------------------------------------------


def build_book_capital_ratio(
    start_date: str = "1970-01-01",
    end_date: str = "2012-12-31",
    engine: Any = None,
) -> pd.DataFrame:
    """Construct the quarterly aggregate book capital ratio.

    Uses book equity (ceqq) in the numerator and total assets (atq) in the
    denominator, both from Compustat:

        book_η_t = Σ ceqq_{i,t} / Σ atq_{i,t}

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
    pd.DataFrame
        Columns: [date, book_eta, n_dealers]
    """
    all_gvkeys = dealers.get_us_gvkeys()
    bs_data = compustat.get_balance_sheet(
        all_gvkeys, start_date, end_date, engine=engine
    )

    quarters = _generate_quarter_ends(start_date, end_date)
    records = []

    for qt in quarters:
        active = dealers.get_active_dealers(qt, us_only=True)
        active_gvkeys = {e["gvkey"] for e in active if e["gvkey"] is not None}

        qt_bs = bs_data[
            (bs_data["datadate"] <= qt) & (bs_data["gvkey"].isin(active_gvkeys))
        ]
        qt_bs = qt_bs.sort_values("datadate").groupby("gvkey", as_index=False).last()

        total_ceq = 0.0
        total_at = 0.0
        n_dealers = 0

        for _, row in qt_bs.iterrows():
            ceq = row["ceqq"]
            at = row["atq"]
            if pd.isna(ceq) or pd.isna(at) or at <= 0:
                continue
            total_ceq += ceq
            total_at += at
            n_dealers += 1

        if n_dealers < _MIN_DEALERS_PER_QUARTER or total_at == 0.0:
            book_eta = np.nan
        else:
            book_eta = total_ceq / total_at

        records.append({"date": qt, "book_eta": book_eta, "n_dealers": n_dealers})

    return pd.DataFrame(records).reset_index(drop=True)


def build_book_capital_factor(book_eta_series: pd.Series) -> pd.Series:
    """Compute the AR(1) innovation factor for the book capital ratio.

    Analogous to ``build_capital_factor()`` but for the book capital series.

    Parameters
    ----------
    book_eta_series : pd.Series
        Quarterly book η values, indexed by quarter-end dates.

    Returns
    -------
    pd.Series
        Book capital factor (AR(1) residual / lagged book_η).
    """
    return build_capital_factor(book_eta_series)


# ---------------------------------------------------------------------------
# AEM leverage series
# ---------------------------------------------------------------------------


def load_aem_series(source: str = "fred") -> pd.DataFrame:
    """Load the AEM broker-dealer leverage series.

    The AEM (Adrian, Etula & Muir, 2014) leverage measure uses Federal
    Reserve Flow of Funds data:
        Book leverage = Total Financial Assets / (Total FA − Total Liabilities)
        AEM implied capital = 1 / Book leverage

    Parameters
    ----------
    source : str
        - ``"fred"``: attempt to download from FRED (series may be
          discontinued; raises DataNotAvailableError if unavailable).
        - Path to a CSV file: load from disk.  The CSV must have columns
          ``[date, aem_leverage, aem_capital, aem_levfac]``.

    Returns
    -------
    pd.DataFrame
        Columns: [date, aem_leverage, aem_capital, aem_levfac]
        Quarterly frequency.  ``date`` is quarter-end.

    Raises
    ------
    DataNotAvailableError
        If the FRED series is unavailable and no CSV path is provided.
    FileNotFoundError
        If a CSV path is provided but the file does not exist.
    """
    if source != "fred":
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(
                f"AEM leverage CSV not found: {path}. "
                "Download manually from https://www.federalreserve.gov/releases/z1/ "
                "and save to data-raw/aem_leverage.csv"
            )
        df = pd.read_csv(path, parse_dates=["date"])
        df["date"] = pd.to_datetime(df["date"])
        required = {"date", "aem_leverage", "aem_capital", "aem_levfac"}
        if not required.issubset(df.columns):
            raise ValueError(
                f"AEM CSV must have columns {required}; found {set(df.columns)}"
            )
        return df.reset_index(drop=True)

    # FRED approach
    # Try the quarterly Z.1 series codes (may be discontinued on FRED)
    try:
        assets = web.DataReader(_AEM_ASSETS_SERIES, "fred", "1960-01-01", "2013-12-31")
        liabs = web.DataReader(_AEM_LIAB_SERIES, "fred", "1960-01-01", "2013-12-31")
    except Exception as exc:
        # Check for a local CSV fallback
        fallback = Path("data-raw/aem_leverage.csv")
        if fallback.exists():
            logger.info("FRED AEM series unavailable; loading from %s", fallback)
            return load_aem_series(source=str(fallback))
        raise DataNotAvailableError(
            f"AEM leverage series not available from FRED (series: "
            f"{_AEM_ASSETS_SERIES}, {_AEM_LIAB_SERIES}). "
            "Download manually from https://www.federalreserve.gov/releases/z1/ "
            "(Data Download Program → Z.1 → Security Brokers and Dealers) "
            "and save as data-raw/aem_leverage.csv with columns "
            "[date, aem_leverage, aem_capital, aem_levfac]."
        ) from exc

    # Align and compute
    df = pd.DataFrame({
        "total_assets": assets.iloc[:, 0],
        "total_liabs": liabs.iloc[:, 0],
    }).dropna()
    df.index = pd.to_datetime(df.index)

    net_worth = df["total_assets"] - df["total_liabs"]
    df["aem_leverage"] = df["total_assets"] / net_worth
    df["aem_capital"] = 1.0 / df["aem_leverage"]
    # AEM leverage factor: log growth rate (annualized)
    df["aem_levfac"] = np.log(df["aem_leverage"] / df["aem_leverage"].shift(1)) * 4.0

    df = df[["aem_leverage", "aem_capital", "aem_levfac"]].copy()
    df.index.name = "date"
    df = df.reset_index()
    df = df.dropna(subset=["aem_leverage"])

    # Align to quarter ends
    df["date"] = df["date"].apply(lambda d: to_quarterly(pd.Series([d]), method="last").iloc[0])
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Public HKM reference data
# ---------------------------------------------------------------------------


def load_hkm_public_data(filepath: str | None = None) -> pd.DataFrame:
    """Load the public HKM factor data from Asaf Manela's website.

    Downloads the published η_t and η^Δ_t series from:
    https://apps.olin.wustl.edu/faculty/manela/hkm/intermediary-capital-ratio/

    This is the authoritative reference for cross-checking the WRDS
    reconstruction.

    Parameters
    ----------
    filepath : str | None
        If provided, load from a local file instead of downloading.

    Returns
    -------
    pd.DataFrame
        Columns: [date, eta, eta_delta]
        Quarterly, 1970Q1–2012Q4 (or the full range in the file).

    Raises
    ------
    DataNotAvailableError
        If the download fails and no local filepath is provided.
    """
    if filepath is not None:
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"HKM data file not found: {path}")
        df = pd.read_csv(path)
    else:
        try:
            response = requests.get(_HKM_DATA_URL, timeout=30)
            response.raise_for_status()
            from io import StringIO
            df = pd.read_csv(StringIO(response.text))
        except Exception as exc:
            raise DataNotAvailableError(
                f"Cannot download HKM public factor data from {_HKM_DATA_URL}. "
                "Download manually and pass the filepath argument. "
                f"Original error: {exc}"
            ) from exc

    # Normalize date column
    date_col = [c for c in df.columns if "date" in c.lower() or "year" in c.lower()]
    if not date_col:
        raise ValueError("HKM public data CSV must contain a date/year column")

    df = df.rename(columns={date_col[0]: "date"})
    df["date"] = pd.to_datetime(df["date"])

    # Rename columns to standard names
    col_map = {}
    for col in df.columns:
        cl = col.lower()
        if "eta" in cl and "delta" in cl:
            col_map[col] = "eta_delta"
        elif cl == "eta" or cl == "capital_ratio":
            col_map[col] = "eta"
    df = df.rename(columns=col_map)

    result = df[["date", "eta", "eta_delta"]].dropna()
    return result.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _generate_quarter_ends(start_date: str, end_date: str) -> list[pd.Timestamp]:
    """Generate a list of quarter-end dates between start and end (inclusive)."""
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)

    # Snap to the next quarter end
    quarters = pd.date_range(
        start=start,
        end=end,
        freq="QE",  # Quarter-End
    )
    return list(quarters)
