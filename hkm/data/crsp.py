"""CRSP equity data pulls for HKM replication.

Pulls monthly market equity (shares × price) and value-weighted index returns
from the WRDS CRSP database.

All dollar amounts returned are in **thousands of dollars** for individual
firm market equity (``shrout × |prc|``).  Callers that need millions must
divide by 1000.
"""
from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from hkm.data import wrds_connect

logger = logging.getLogger(__name__)

__all__ = [
    "get_market_equity",
    "get_comparison_market_equity",
    "get_quarterly_market_equity",
    "get_vw_index_returns",
]

# Quarter-end months (March, June, September, December)
_QUARTER_END_MONTHS = {3, 6, 9, 12}


def get_market_equity(
    permnos: list[int],
    start_date: str,
    end_date: str,
    engine: Any = None,
) -> pd.DataFrame:
    """Pull monthly market equity for a list of CRSP permnos.

    Market equity is computed as ``shrout × abs(prc)`` where ``shrout`` is
    shares outstanding (thousands) and ``prc`` is the closing price.  The
    result is therefore in **thousands of dollars**.

    Parameters
    ----------
    permnos : list[int]
        CRSP permnos to pull.
    start_date : str
        Start of the date range, "YYYY-MM-DD" inclusive.
    end_date : str
        End of the date range, "YYYY-MM-DD" inclusive.
    engine : sqlalchemy.Engine | None
        Optional WRDS engine; created automatically if None.

    Returns
    -------
    pd.DataFrame
        Columns: [permno, date, market_equity_k]
        ``date`` is month-end (last trading day of each month, as stored in
        crsp.msf).  ``market_equity_k`` is ME in thousands of dollars.

    Raises
    ------
    ValueError
        If ``start_date > end_date``.
    ConnectionError
        If no WRDS connection can be established.
    """
    if pd.Timestamp(start_date) > pd.Timestamp(end_date):
        raise ValueError(f"start_date ({start_date}) must be <= end_date ({end_date})")

    if not permnos:
        return pd.DataFrame(columns=["permno", "date", "market_equity_k"])

    permno_list = ", ".join(str(p) for p in permnos)

    sql = f"""
        SELECT
            permno::integer AS permno,
            date::date      AS date,
            shrout          AS shrout,
            ABS(prc)        AS abs_prc
        FROM crsp.msf
        WHERE permno IN ({permno_list})
          AND date BETWEEN '{start_date}' AND '{end_date}'
          AND shrout IS NOT NULL
          AND shrout > 0
          AND prc IS NOT NULL
          AND prc <> 0
        ORDER BY permno, date
    """

    df = wrds_connect.query(sql, engine=engine)

    if df.empty:
        logger.warning("No CRSP market equity data returned for %d permnos", len(permnos))
        return pd.DataFrame(columns=["permno", "date", "market_equity_k"])

    df["date"] = pd.to_datetime(df["date"])
    df["market_equity_k"] = df["shrout"] * df["abs_prc"]
    result = df[["permno", "date", "market_equity_k"]].copy()
    result = result.dropna(subset=["market_equity_k"])
    return result.reset_index(drop=True)


def get_comparison_market_equity(
    sic_codes: list[str] | None,
    start_date: str,
    end_date: str,
    engine: Any = None,
) -> pd.DataFrame:
    """Pull monthly market equity for CRSP firms filtered by SIC code.

    Uses CRSP's own time-varying SIC codes (from ``crsp.msenames``) rather
    than requiring a Compustat link.  This captures the full CRSP universe
    of broker-dealers / banks / all firms, avoiding the artificial exclusion
    of CRSP-listed firms that lack Compustat coverage.

    Parameters
    ----------
    sic_codes : list[str] | None
        SIC codes or prefixes to match against CRSP's ``siccd`` field.
        Examples:
        - ``["6211", "6221"]``: broker-dealers (exact 4-digit match)
        - ``["602", "603"]``: bank-range prefixes (prefix match)
        - ``None``: all CRSP firms (no SIC filter)
    start_date : str
        Start of the date range, "YYYY-MM-DD" inclusive.
    end_date : str
        End of the date range, "YYYY-MM-DD" inclusive.
    engine : sqlalchemy.Engine | None
        Optional WRDS engine.

    Returns
    -------
    pd.DataFrame
        Columns: [permno, sic, date, market_equity_k]

    Raises
    ------
    ValueError
        If ``start_date > end_date``.
    """
    if pd.Timestamp(start_date) > pd.Timestamp(end_date):
        raise ValueError(f"start_date ({start_date}) must be <= end_date ({end_date})")

    sic_filter = _build_sic_filter(sic_codes, table_alias="e")

    if sic_codes is None:
        # All CRSP firms — no SIC join needed, just msf
        sql = f"""
            SELECT
                m.permno::integer AS permno,
                NULL::text         AS sic,
                m.date::date       AS date,
                m.shrout * ABS(m.prc) AS market_equity_k
            FROM crsp.msf m
            WHERE m.date BETWEEN '{start_date}' AND '{end_date}'
              AND m.shrout IS NOT NULL AND m.shrout > 0
              AND m.prc IS NOT NULL AND m.prc <> 0
            ORDER BY m.permno, m.date
        """
    else:
        # SIC-filtered using crsp.msenames (time-varying SIC per permno)
        sql = f"""
            SELECT
                m.permno::integer  AS permno,
                e.siccd::text      AS sic,
                m.date::date       AS date,
                m.shrout * ABS(m.prc) AS market_equity_k
            FROM crsp.msf m
            JOIN crsp.msenames e
                ON m.permno = e.permno
               AND m.date BETWEEN e.namedt AND COALESCE(e.nameendt, '9999-12-31'::date)
            WHERE m.date BETWEEN '{start_date}' AND '{end_date}'
              AND m.shrout IS NOT NULL AND m.shrout > 0
              AND m.prc IS NOT NULL AND m.prc <> 0
              {sic_filter}
            ORDER BY m.permno, m.date
        """

    df = wrds_connect.query(sql, engine=engine)

    if df.empty:
        return pd.DataFrame(columns=["permno", "sic", "date", "market_equity_k"])

    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["market_equity_k"])
    # Deduplicate: a permno can match multiple msenames rows in the same month
    # (edge case at name-change dates); keep the first match per (permno, date)
    df = df.drop_duplicates(subset=["permno", "date"], keep="first")
    return df.reset_index(drop=True)


def get_quarterly_market_equity(
    permnos: list[int],
    start_date: str,
    end_date: str,
    engine: Any = None,
) -> pd.DataFrame:
    """Pull market equity at quarter-end dates only (March, June, Sep, Dec).

    Calls ``get_market_equity()`` for the full period, then filters to
    quarter-end months.

    Parameters
    ----------
    permnos : list[int]
        CRSP permnos.
    start_date : str
        Start, "YYYY-MM-DD".
    end_date : str
        End, "YYYY-MM-DD".
    engine : sqlalchemy.Engine | None
        Optional WRDS engine.

    Returns
    -------
    pd.DataFrame
        Columns: [permno, date, market_equity_k]
        Only rows where the month is March, June, September, or December.
    """
    df = get_market_equity(permnos, start_date, end_date, engine=engine)
    if df.empty:
        return df
    mask = df["date"].dt.month.isin(_QUARTER_END_MONTHS)
    return df[mask].reset_index(drop=True)


def get_vw_index_returns(
    start_date: str,
    end_date: str,
    engine: Any = None,
) -> pd.DataFrame:
    """Pull monthly CRSP value-weighted index returns (including distributions).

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
        Columns: [date, vwretd]
        ``vwretd`` is the value-weighted return including distributions
        (e.g., 0.01 = 1% monthly return).

    Raises
    ------
    ValueError
        If ``start_date > end_date``.
    """
    if pd.Timestamp(start_date) > pd.Timestamp(end_date):
        raise ValueError(f"start_date ({start_date}) must be <= end_date ({end_date})")

    sql = f"""
        SELECT
            date::date AS date,
            vwretd
        FROM crsp.msi
        WHERE date BETWEEN '{start_date}' AND '{end_date}'
          AND vwretd IS NOT NULL
        ORDER BY date
    """

    df = wrds_connect.query(sql, engine=engine)

    if df.empty:
        return pd.DataFrame(columns=["date", "vwretd"])

    df["date"] = pd.to_datetime(df["date"])
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_sic_filter(sic_codes: list[str] | None, table_alias: str = "co") -> str:
    """Build a SQL WHERE clause fragment for SIC filtering.

    Handles two column types:
    - ``comp.company.sic``: VARCHAR — use string literals and ``LEFT()``.
    - ``crsp.msenames.siccd``: INTEGER — use integer literals and division.

    The column name is inferred from the table alias:
    - alias "co" (comp.company)  → column ``co.sic`` (VARCHAR)
    - alias "e"  (crsp.msenames) → column ``e.siccd`` (INTEGER)

    Parameters
    ----------
    sic_codes : list[str] | None
        SIC codes or prefixes.  None returns no filter (all firms).
    table_alias : str
        SQL table alias.

    Returns
    -------
    str
        SQL fragment or empty string if sic_codes is None.
    """
    if sic_codes is None:
        return ""

    # Determine whether we are filtering on an integer column (CRSP) or varchar (Compustat)
    is_integer_col = table_alias == "e"  # crsp.msenames.siccd is integer
    col = f"{table_alias}.siccd" if is_integer_col else f"{table_alias}.sic"

    # Separate exact codes (4 digits) from prefixes (< 4 digits)
    exact = [s for s in sic_codes if len(s) == 4]
    prefixes = [s for s in sic_codes if len(s) < 4]

    clauses = []
    if exact:
        if is_integer_col:
            int_list = ", ".join(s for s in exact)
            clauses.append(f"{col} IN ({int_list})")
        else:
            quoted = ", ".join(f"'{s}'" for s in exact)
            clauses.append(f"{col} IN ({quoted})")
    for prefix in prefixes:
        n = len(prefix)
        if is_integer_col:
            # For integer SIC: prefix "602" → siccd BETWEEN 6020 AND 6029
            low = int(prefix) * (10 ** (4 - n))
            high = low + (10 ** (4 - n)) - 1
            clauses.append(f"{col} BETWEEN {low} AND {high}")
        else:
            clauses.append(f"LEFT({col}, {n}) = '{prefix}'")

    if not clauses:
        return ""

    return "AND (" + " OR ".join(clauses) + ")"
