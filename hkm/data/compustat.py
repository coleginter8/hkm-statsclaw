"""Compustat balance sheet data pulls for HKM replication.

Pulls quarterly balance sheet items (total assets, common equity) for primary
dealer holding companies and comparison groups from WRDS Compustat.

All dollar amounts are in **millions of dollars** (Compustat default).
"""
from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from hkm.data import wrds_connect

logger = logging.getLogger(__name__)

__all__ = [
    "get_balance_sheet",
    "get_latest_quarter",
    "get_comparison_balance_sheet",
    "get_crsp_compustat_link",
]

# Standard Compustat selection filters for US domestic firms
_INDFMT = "INDL"
_DATAFMT = "STD"
_POPSRC = "D"
_CONSOL = "C"


def get_balance_sheet(
    gvkeys: list[str],
    start_date: str,
    end_date: str,
    engine: Any = None,
) -> pd.DataFrame:
    """Pull quarterly balance sheet items for specified gvkeys.

    Parameters
    ----------
    gvkeys : list[str]
        Compustat gvkeys (6-digit zero-padded strings).
    start_date : str
        Start of the date range, "YYYY-MM-DD" inclusive.
    end_date : str
        End of the date range, "YYYY-MM-DD" inclusive.
    engine : sqlalchemy.Engine | None
        Optional WRDS engine.

    Returns
    -------
    pd.DataFrame
        Columns: [gvkey, datadate, atq, ceqq, book_debt, book_equity,
                  total_assets]
        All dollar amounts in millions.  ``datadate`` is the Compustat
        quarter-end date.

    Raises
    ------
    ValueError
        If ``start_date > end_date``.
    ConnectionError
        If WRDS connection fails.
    """
    if pd.Timestamp(start_date) > pd.Timestamp(end_date):
        raise ValueError(f"start_date ({start_date}) must be <= end_date ({end_date})")

    if not gvkeys:
        return _empty_balance_sheet()

    gvkey_list = ", ".join(f"'{g}'" for g in gvkeys)

    sql = f"""
        SELECT
            gvkey,
            datadate::date AS datadate,
            atq,
            ceqq
        FROM comp.fundq
        WHERE gvkey IN ({gvkey_list})
          AND datadate BETWEEN '{start_date}' AND '{end_date}'
          AND indfmt  = '{_INDFMT}'
          AND datafmt = '{_DATAFMT}'
          AND popsrc  = '{_POPSRC}'
          AND consol  = '{_CONSOL}'
          AND atq IS NOT NULL AND atq > 0
          AND ceqq IS NOT NULL
        ORDER BY gvkey, datadate
    """

    df = wrds_connect.query(sql, engine=engine)

    if df.empty:
        return _empty_balance_sheet()

    df["datadate"] = pd.to_datetime(df["datadate"])
    # Drop duplicates: keep first occurrence per (gvkey, datadate)
    df = df.drop_duplicates(subset=["gvkey", "datadate"], keep="first")
    df = _add_derived_columns(df)
    return df.reset_index(drop=True)


def get_latest_quarter(
    gvkeys: list[str],
    as_of_date: pd.Timestamp,
    engine: Any = None,
) -> pd.DataFrame:
    """Return the most recent Compustat quarterly data for each gvkey.

    Uses only data available as of ``as_of_date`` (no look-ahead bias).

    Parameters
    ----------
    gvkeys : list[str]
        Compustat gvkeys.
    as_of_date : pd.Timestamp
        Reference date.  Only observations with ``datadate <= as_of_date``
        are considered.
    engine : sqlalchemy.Engine | None
        Optional WRDS engine.

    Returns
    -------
    pd.DataFrame
        Columns: [gvkey, datadate, atq, ceqq, book_debt, book_equity,
                  total_assets]
        One row per gvkey (the most recent available observation).
    """
    as_of_str = as_of_date.strftime("%Y-%m-%d")
    df = get_balance_sheet(gvkeys, "1950-01-01", as_of_str, engine=engine)

    if df.empty:
        return _empty_balance_sheet()

    # Keep only the latest datadate per gvkey
    df = df.sort_values("datadate")
    df = df.groupby("gvkey", as_index=False).last()
    return df.reset_index(drop=True)


def get_comparison_balance_sheet(
    sic_filter: str,
    start_date: str,
    end_date: str,
    engine: Any = None,
) -> pd.DataFrame:
    """Pull quarterly balance sheet for Compustat firms matching a SIC filter.

    Parameters
    ----------
    sic_filter : str
        One of:
        - ``"bd"``    : broker-dealers (SIC codes 6211 or 6221)
        - ``"banks"`` : commercial banks (SIC codes 6020–6099)
        - ``"all"``   : no SIC restriction
    start_date : str
        Start, "YYYY-MM-DD" inclusive.
    end_date : str
        End, "YYYY-MM-DD" inclusive.
    engine : sqlalchemy.Engine | None
        Optional WRDS engine.

    Returns
    -------
    pd.DataFrame
        Columns: [gvkey, datadate, sic, atq, ceqq, book_debt, book_equity,
                  total_assets]

    Raises
    ------
    ValueError
        If ``sic_filter`` is not one of the accepted values, or if
        ``start_date > end_date``.
    """
    if pd.Timestamp(start_date) > pd.Timestamp(end_date):
        raise ValueError(f"start_date ({start_date}) must be <= end_date ({end_date})")

    sic_sql = _build_sic_sql(sic_filter)

    sql = f"""
        SELECT
            f.gvkey,
            f.datadate::date AS datadate,
            co.sic            AS sic,
            f.atq,
            f.ceqq
        FROM comp.fundq f
        JOIN comp.company co ON f.gvkey = co.gvkey
        WHERE f.datadate BETWEEN '{start_date}' AND '{end_date}'
          AND f.indfmt  = '{_INDFMT}'
          AND f.datafmt = '{_DATAFMT}'
          AND f.popsrc  = '{_POPSRC}'
          AND f.consol  = '{_CONSOL}'
          AND f.atq IS NOT NULL AND f.atq > 0
          AND f.ceqq IS NOT NULL
          {sic_sql}
        ORDER BY f.gvkey, f.datadate
    """

    df = wrds_connect.query(sql, engine=engine)

    if df.empty:
        return pd.DataFrame(
            columns=["gvkey", "datadate", "sic", "atq", "ceqq",
                     "book_debt", "book_equity", "total_assets"]
        )

    df["datadate"] = pd.to_datetime(df["datadate"])
    df = df.drop_duplicates(subset=["gvkey", "datadate"], keep="first")
    df = _add_derived_columns(df)
    return df.reset_index(drop=True)


def get_crsp_compustat_link(engine: Any = None) -> pd.DataFrame:
    """Pull the CRSP-Compustat linking table.

    Only primary links (``linktype IN ('LU', 'LC')`` and
    ``linkprim IN ('P', 'C')``) are returned.

    Parameters
    ----------
    engine : sqlalchemy.Engine | None
        Optional WRDS engine.

    Returns
    -------
    pd.DataFrame
        Columns: [gvkey, permno, linktype, linkprim, linkdt, linkenddt]
    """
    sql = """
        SELECT
            gvkey,
            lpermno::integer AS permno,
            linktype,
            linkprim,
            linkdt::date     AS linkdt,
            linkenddt::date  AS linkenddt
        FROM crsp.ccmxpf_lnkhist
        WHERE linktype IN ('LU', 'LC')
          AND linkprim IN ('P', 'C')
        ORDER BY gvkey, linkdt
    """

    df = wrds_connect.query(sql, engine=engine)

    if df.empty:
        return pd.DataFrame(
            columns=["gvkey", "permno", "linktype", "linkprim", "linkdt", "linkenddt"]
        )

    df["linkdt"] = pd.to_datetime(df["linkdt"])
    df["linkenddt"] = pd.to_datetime(df["linkenddt"])
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add book_debt, book_equity, total_assets alias columns."""
    df = df.copy()
    df["book_debt"] = df["atq"] - df["ceqq"]
    df["book_equity"] = df["ceqq"]
    df["total_assets"] = df["atq"]
    return df


def _empty_balance_sheet() -> pd.DataFrame:
    """Return an empty DataFrame with the standard balance sheet column schema."""
    return pd.DataFrame(
        columns=["gvkey", "datadate", "atq", "ceqq",
                 "book_debt", "book_equity", "total_assets"]
    )


def _build_sic_sql(sic_filter: str) -> str:
    """Build the SIC-related SQL WHERE fragment.

    Parameters
    ----------
    sic_filter : str
        "bd", "banks", or "all".

    Returns
    -------
    str
        SQL fragment to append to the WHERE clause.
    """
    if sic_filter == "bd":
        return "AND co.sic IN ('6211', '6221')"
    elif sic_filter == "banks":
        return "AND co.sic BETWEEN '6020' AND '6099'"
    elif sic_filter == "all":
        return ""
    else:
        raise ValueError(
            f"sic_filter must be 'bd', 'banks', or 'all'; got '{sic_filter}'"
        )
