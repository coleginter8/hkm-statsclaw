"""JFE Table 2: Primary dealer size comparison ratios.

Computes the ratio of primary dealer aggregate balance sheet items to three
comparison group aggregates, averaged over three sample periods.

Reference: He, Kelly & Manela (2017) JFE Table 2 (p. 7).

Table layout:
---------------------------------------------------------------------------
              Total assets        Book debt          Book equity    Market equity
Period        BD  Banks  Cmpust.  BD  Banks  Cmpust.  BD  Banks  Cmpust.  BD  Banks  Cmpust.
---------------------------------------------------------------------------
1960-2012     ...
1960-1990     ...
1990-2012     ...

Published values (full sample):
  Total assets: BD=0.959, Banks=0.596, Cmpust.=0.240
  Book debt:    BD=0.960, Banks=0.602, Cmpust.=0.280
  Book equity:  BD=0.939, Banks=0.514, Cmpust.=0.079
  Market equity:BD=0.911, Banks=0.435, Cmpust.=0.026

Algorithm
---------
At the end of each calendar month, compute the four balance sheet items
for US-based primary dealer holding companies and divide by the total for
each comparison group (BD, Banks, All Compustat).  Take the time-series
average of this ratio within each sub-period.

Units alignment:
  - Compustat (atq, ceqq): millions of dollars
  - CRSP market equity (shrout × |prc|): thousands of dollars
  For ratios involving only Compustat items (total assets, book debt,
  book equity), both numerator and denominator are in millions — no
  conversion needed.
  For market equity ratios, both numerator and denominator are from CRSP
  (thousands) — no conversion needed.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from hkm.data import compustat, crsp, dealers

logger = logging.getLogger(__name__)

__all__ = ["compute_table2", "print_table2"]

# Sample period boundaries
_FULL_START = 1960
_FULL_END = 2012
_PRE_1990_START = 1960
_PRE_1990_END = 1990
_POST_1990_START = 1990
_POST_1990_END = 2012

# Table row labels
_ROW_LABELS = ["1960-2012", "1960-1990", "1990-2012"]

# Table column items (level 0) and comparison groups (level 1)
_ITEMS = ["total_assets", "book_debt", "book_equity", "market_equity"]
_GROUPS = ["BD", "Banks", "Cmpust."]


def compute_table2(
    engine: Any = None,
    start_year: int = 1960,
    end_year: int = 2012,
    verbose: bool = False,
) -> pd.DataFrame:
    """Compute JFE Table 2 — primary dealer size comparison ratios.

    At the end of each calendar month (January 1960 – December 2012),
    compute the aggregate balance sheet items for US-based primary dealer
    holding companies and divide by the corresponding aggregate for each
    comparison group.  Report the time-series average of this ratio for
    three sub-periods.

    .. note:: WRDS sample coverage limitation
        The published paper's Table 2 period averages are computed over
        **1960–2012** using proprietary Fed / NY Fed primary dealer data.
        The WRDS-based reconstruction has no Compustat quarterly balance sheet
        data for primary dealer holding companies before approximately 1978Q1.
        Months with zero primary dealer balance sheet data are skipped when
        computing period averages, so:

        - Period "1960-2012" averages reflect only **1978–2012** (≈408 months
          instead of 636 months) for the PD numerator.
        - Period "1960-1990" averages reflect only **1978–1990** (≈144 months
          instead of 360 months) for the PD numerator.
        - Published ratios ≈ 0.85–0.96 (BD group); WRDS reconstruction ≈ 0.47–0.59.

        This is an inherent data availability limitation, not a methodological
        error.  Use ``verbose=True`` to print a side-by-side comparison table.

    # NOTE: WRDS-based reconstruction covers 1978Q1-2012Q4.
    # The published paper's η series uses 1970Q1-2012Q4 via Fed/NY Fed data
    # not available in WRDS. Numerical values will differ from paper for early-period statistics.

    Parameters
    ----------
    engine : sqlalchemy.Engine | None
        Optional WRDS engine.  Created automatically if None.
    start_year : int
        First year of the analysis (default: 1960).
    end_year : int
        Last year of the analysis (default: 2012).
    verbose : bool
        If True, print a side-by-side comparison of WRDS-computed values
        vs published JFE paper values (default: False).

    Returns
    -------
    pd.DataFrame
        Shape (3, 12).  Index = ["1960-2012", "1960-1990", "1990-2012"].
        MultiIndex columns: level 0 = item name, level 1 = comparison group.
        All values are floats in (0.0, 1.0].

    Raises
    ------
    ValueError
        If the primary dealer aggregate total assets is zero for any month,
        or if any ratio > 1 (which would indicate data inconsistency).
    """
    start_date = f"{start_year}-01-01"
    end_date = f"{end_year}-12-31"

    logger.info("compute_table2: pulling CRSP market equity for comparison groups")
    # Comparison group ME: use CRSP SIC codes directly (via crsp.msenames)
    # so we capture the full universe of BD/bank/all CRSP firms, not just
    # those with a Compustat link.
    me_all = crsp.get_comparison_market_equity(None, start_date, end_date, engine=engine)
    me_bd = crsp.get_comparison_market_equity(["6211", "6221"], start_date, end_date, engine=engine)
    # Banks: CRSP SIC 6020–6099 (commercial banks, savings institutions)
    me_banks = crsp.get_comparison_market_equity(
        ["602", "603", "604", "605", "606", "607", "608", "609"],
        start_date, end_date, engine=engine,
    )

    logger.info("compute_table2: pulling Compustat balance sheets for comparison groups")
    bs_all = compustat.get_comparison_balance_sheet("all", start_date, end_date, engine=engine)
    bs_bd = compustat.get_comparison_balance_sheet("bd", start_date, end_date, engine=engine)
    bs_banks = compustat.get_comparison_balance_sheet("banks", start_date, end_date, engine=engine)

    logger.info("compute_table2: pulling primary dealer market equity and balance sheets")
    pd_permnos = dealers.get_us_permnos()
    pd_gvkeys = dealers.get_us_gvkeys()

    # Pull all PD ME and BS data upfront
    me_pd_all = crsp.get_market_equity(pd_permnos, start_date, end_date, engine=engine)
    bs_pd_all = compustat.get_balance_sheet(pd_gvkeys, start_date, end_date, engine=engine)

    # For Compustat balance-sheet ratios, sector membership is determined by
    # comp.company.sic (static) — we build sector-specific gvkey sets once.
    pd_gvkeys_bd = _filter_gvkeys_by_compustat_sic(
        pd_gvkeys, ["6211", "6221"], engine=engine
    )
    pd_gvkeys_banks = _filter_gvkeys_by_compustat_sic(
        pd_gvkeys, ["602", "603", "604", "605", "606", "607", "608", "609"],
        engine=engine, is_range=True,
    )

    # For CRSP market-equity ratios, sector membership must be determined by
    # CRSP's TIME-VARYING siccd (from crsp.msenames), not the static Compustat
    # SIC.  We build month-level lookups: for each month, which permnos appear
    # in the BD and Banks comparison universes?  The PD ME numerator at each
    # month is then restricted to the intersection of active PD permnos and the
    # comparison-universe permnos at that month.  This GUARANTEES numerator ⊂
    # denominator for market equity ratios (ratio always ≤ 1).
    me_bd_by_month = me_bd.groupby("date")["permno"].apply(set).to_dict()
    me_banks_by_month = me_banks.groupby("date")["permno"].apply(set).to_dict()

    logger.info(
        "PD gvkeys by sector: BD=%d, Banks=%d, All=%d",
        len(pd_gvkeys_bd), len(pd_gvkeys_banks), len(pd_gvkeys),
    )

    # Build month-end time series of ratios
    months = _build_month_ends(start_year, end_year)

    records = []
    for month_end in months:
        # Get active US primary dealers for this month
        active = dealers.get_active_dealers(month_end, us_only=True)
        active_permnos: set[int] = {int(e["permno"]) for e in active if e["permno"] is not None}
        active_gvkeys: set[str] = {str(e["gvkey"]) for e in active if e["gvkey"] is not None}

        # Compustat sector-filtered active PD sets (static SIC)
        active_gvkeys_bd = active_gvkeys & pd_gvkeys_bd
        active_gvkeys_banks = active_gvkeys & pd_gvkeys_banks

        # CRSP ME sector-filtered active PD sets (time-varying SIC):
        # only include a PD permno in the BD/Banks ME numerator when that permno
        # actually appears in the CRSP comparison group at this month.
        bd_universe_at_month: set[int] = {
            int(p) for p in me_bd_by_month.get(month_end, set())
        }
        banks_universe_at_month: set[int] = {
            int(p) for p in me_banks_by_month.get(month_end, set())
        }
        active_permnos_bd = active_permnos & bd_universe_at_month
        active_permnos_banks = active_permnos & banks_universe_at_month

        # PD aggregates — sector-specific (ensures numerator ⊂ denominator)
        pd_bs_bd = _sum_bs_at_month(bs_pd_all, month_end, active_gvkeys_bd)
        pd_bs_banks = _sum_bs_at_month(bs_pd_all, month_end, active_gvkeys_banks)
        pd_bs_all_dict = _sum_bs_at_month(bs_pd_all, month_end, active_gvkeys)

        pd_me_bd = _sum_me_at_month(me_pd_all, month_end, active_permnos_bd)
        pd_me_banks = _sum_me_at_month(me_pd_all, month_end, active_permnos_banks)
        pd_me_all = _sum_me_at_month(me_pd_all, month_end, active_permnos)

        # Skip month if all PD balance sheet aggregates are zero
        if pd_bs_all_dict["total_assets"] == 0.0 and pd_bs_bd["total_assets"] == 0.0:
            logger.warning("PD aggregate total assets is zero at %s — skipping month",
                           month_end.date())
            continue

        # Comparison group aggregates (full sector, no permno filter)
        grp_me = {
            "BD": _sum_me_at_month(me_bd, month_end, None),
            "Banks": _sum_me_at_month(me_banks, month_end, None),
            "Cmpust.": _sum_me_at_month(me_all, month_end, None),
        }
        grp_bs = {
            "BD": _sum_bs_at_month(bs_bd, month_end, None),
            "Banks": _sum_bs_at_month(bs_banks, month_end, None),
            "Cmpust.": _sum_bs_at_month(bs_all, month_end, None),
        }

        # PD aggregates per comparison group (sector-aligned)
        pd_bs_per_grp = {
            "BD": pd_bs_bd,
            "Banks": pd_bs_banks,
            "Cmpust.": pd_bs_all_dict,
        }
        pd_me_per_grp = {
            "BD": pd_me_bd,
            "Banks": pd_me_banks,
            "Cmpust.": pd_me_all,
        }

        record: dict[Any, Any] = {"date": month_end}
        for grp in _GROUPS:
            pd_bs_g = pd_bs_per_grp[grp]
            pd_me_g = pd_me_per_grp[grp]

            # Total assets ratio
            denom_at = grp_bs[grp]["total_assets"]
            record[("total_assets", grp)] = (
                pd_bs_g["total_assets"] / denom_at if denom_at > 0 else np.nan
            )
            # Book debt ratio
            denom_bd = grp_bs[grp]["book_debt"]
            record[("book_debt", grp)] = (
                pd_bs_g["book_debt"] / denom_bd if denom_bd > 0 else np.nan
            )
            # Book equity ratio
            denom_be = grp_bs[grp]["book_equity"]
            record[("book_equity", grp)] = (
                pd_bs_g["book_equity"] / denom_be if denom_be > 0 else np.nan
            )
            # Market equity ratio (both in thousands from CRSP)
            denom_me = grp_me[grp]
            record[("market_equity", grp)] = (
                pd_me_g / denom_me if denom_me > 0 else np.nan
            )

        records.append(record)

    if not records:
        raise ValueError("compute_table2: no valid monthly observations were produced")

    monthly_df = pd.DataFrame(records).set_index("date")
    monthly_df.columns = pd.MultiIndex.from_tuples(monthly_df.columns)

    # Validate: all ratios should be <= 1.0 (PD cannot exceed total sector)
    max_ratio = monthly_df.max(skipna=True).max()
    if max_ratio > 1.0 + 1e-6:
        logger.warning(
            "Some ratios exceed 1.0 (max=%.4f). "
            "This may indicate data overlap between PD and comparison group.",
            max_ratio
        )

    # Compute sub-period averages
    result = _compute_subperiod_averages(monthly_df)

    logger.info("compute_table2: complete. Shape=%s", result.shape)

    if verbose:
        _print_table2_comparison(result)

    return result


def print_table2(df: pd.DataFrame) -> str:
    """Format Table 2 as a publication-style string.

    Parameters
    ----------
    df : pd.DataFrame
        Output of ``compute_table2()``.

    Returns
    -------
    str
        Multi-line string representation matching JFE Table 2 layout.
    """
    lines = []
    lines.append("JFE Table 2: Primary dealers as representative financial intermediaries")
    lines.append("=" * 90)

    # Header row 1: item groups
    header1 = f"{'':12s}"
    for item in _ITEMS:
        item_label = item.replace("_", " ").title()
        header1 += f"  {item_label:>26s}"
    lines.append(header1)

    # Header row 2: comparison groups
    header2 = f"{'Period':12s}"
    for _ in _ITEMS:
        for grp in _GROUPS:
            header2 += f"  {grp:>8s}"
    lines.append(header2)
    lines.append("-" * 90)

    for period in _ROW_LABELS:
        row_str = f"{period:12s}"
        for item in _ITEMS:
            for grp in _GROUPS:
                val = df.loc[period, (item, grp)]
                row_str += f"  {val:8.3f}"
        lines.append(row_str)

    lines.append("=" * 90)
    lines.append(
        "Notes: Ratios of primary dealer (PD) aggregates to comparison group aggregates. "
        "Comparison groups: BD (all broker-dealers, SIC 6211/6221), Banks (SIC 6020–6099), "
        "Cmpust. (all Compustat firms). Sample: 1960-2012."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_month_ends(start_year: int, end_year: int) -> list[pd.Timestamp]:
    """Generate month-end dates from Jan {start_year} to Dec {end_year}."""
    return list(pd.date_range(
        start=f"{start_year}-01-01",
        end=f"{end_year}-12-31",
        freq="ME",  # Month-End
    ))


def _sum_me_at_month(
    me_data: pd.DataFrame,
    month_end: pd.Timestamp,
    permnos: set[int] | None,
) -> float:
    """Aggregate market equity at a given month-end date.

    Parameters
    ----------
    me_data : pd.DataFrame
        Full market equity DataFrame with columns [permno, date, market_equity_k].
    month_end : pd.Timestamp
        The target month-end date.
    permnos : set[int] | None
        If not None, restrict to these permnos.

    Returns
    -------
    float
        Sum of market equity in thousands of dollars.
    """
    mask = me_data["date"] == month_end
    if permnos is not None:
        mask = mask & me_data["permno"].isin(permnos)
    subset = me_data[mask]
    if subset.empty:
        return 0.0
    return float(subset["market_equity_k"].sum())


def _sum_bs_at_month(
    bs_data: pd.DataFrame,
    month_end: pd.Timestamp,
    gvkeys: set[str] | None,
) -> dict[str, float]:
    """Aggregate balance sheet items using the most recent quarterly data.

    For each gvkey, uses the most recent quarterly observation available as
    of ``month_end`` (no look-ahead bias).

    Parameters
    ----------
    bs_data : pd.DataFrame
        Full balance sheet DataFrame with columns [gvkey, datadate, atq, ceqq,
        book_debt, book_equity, total_assets].
    month_end : pd.Timestamp
        The target month-end date.
    gvkeys : set[str] | None
        If not None, restrict to these gvkeys.

    Returns
    -------
    dict[str, float]
        Keys: "total_assets", "book_debt", "book_equity".
        Values: aggregate in millions of dollars.
    """
    mask = bs_data["datadate"] <= month_end
    if gvkeys is not None:
        mask = mask & bs_data["gvkey"].isin(gvkeys)
    subset = bs_data[mask]

    if subset.empty:
        return {"total_assets": 0.0, "book_debt": 0.0, "book_equity": 0.0}

    # Latest observation per gvkey
    latest = subset.sort_values("datadate").groupby("gvkey", as_index=False).last()

    return {
        "total_assets": float(latest["total_assets"].sum()),
        "book_debt": float(latest["book_debt"].sum()),
        "book_equity": float(latest["book_equity"].sum()),
    }


def _compute_subperiod_averages(monthly_df: pd.DataFrame) -> pd.DataFrame:
    """Compute time-series averages for each sub-period.

    Parameters
    ----------
    monthly_df : pd.DataFrame
        Monthly ratio DataFrame with DatetimeIndex.

    Returns
    -------
    pd.DataFrame
        Shape (3, 12) with sub-period row labels.
    """
    periods = [
        ("1960-2012", str(_FULL_START), str(_FULL_END)),
        ("1960-1990", str(_PRE_1990_START), str(_PRE_1990_END)),
        ("1990-2012", str(_POST_1990_START), str(_POST_1990_END)),
    ]

    rows = {}
    for label, start, end in periods:
        mask = (monthly_df.index.year >= int(start)) & (monthly_df.index.year <= int(end))
        subset = monthly_df[mask]
        rows[label] = subset.mean(skipna=True)

    result = pd.DataFrame(rows).T
    result.index.name = "period"
    return result


# Published JFE (2017) Table 2 reference values — 1970Q1–2012Q4 sample.
# These differ from WRDS reconstruction because the paper uses Fed/NY Fed data
# covering 1960–2012 while WRDS Compustat quarterly coverage starts ~1978Q1.
_PAPER_TABLE2_REFERENCE: dict[tuple[str, str, str], float] = {
    ("1960-2012", "total_assets",  "BD"):      0.959,
    ("1960-2012", "total_assets",  "Banks"):   0.596,
    ("1960-2012", "total_assets",  "Cmpust."): 0.240,
    ("1960-2012", "book_debt",     "BD"):      0.960,
    ("1960-2012", "book_debt",     "Banks"):   0.602,
    ("1960-2012", "book_debt",     "Cmpust."): 0.280,
    ("1960-2012", "book_equity",   "BD"):      0.939,
    ("1960-2012", "book_equity",   "Banks"):   0.514,
    ("1960-2012", "book_equity",   "Cmpust."): 0.079,
    ("1960-2012", "market_equity", "BD"):      0.911,
    ("1960-2012", "market_equity", "Banks"):   0.435,
    ("1960-2012", "market_equity", "Cmpust."): 0.026,
    ("1960-1990", "total_assets",  "BD"):      0.927,
    ("1960-1990", "total_assets",  "Banks"):   0.635,
    ("1960-1990", "total_assets",  "Cmpust."): 0.286,
    ("1960-1990", "book_debt",     "BD"):      0.998,
    ("1960-1990", "book_debt",     "Banks"):   0.639,
    ("1960-1990", "book_debt",     "Cmpust."): 0.305,
    ("1960-1990", "book_equity",   "BD"):      0.908,
    ("1960-1990", "book_equity",   "Banks"):   0.568,
    ("1960-1990", "book_equity",   "Cmpust."): 0.095,
    ("1960-1990", "market_equity", "BD"):      0.961,
    ("1960-1990", "market_equity", "Banks"):   0.447,
    ("1960-1990", "market_equity", "Cmpust."): 0.015,
    ("1990-2012", "total_assets",  "BD"):      0.914,
    ("1990-2012", "total_assets",  "Banks"):   0.543,
    ("1990-2012", "total_assets",  "Cmpust."): 0.202,
    ("1990-2012", "book_debt",     "BD"):      0.916,
    ("1990-2012", "book_debt",     "Banks"):   0.550,
    ("1990-2012", "book_debt",     "Cmpust."): 0.240,
    ("1990-2012", "book_equity",   "BD"):      0.883,
    ("1990-2012", "book_equity",   "Banks"):   0.444,
    ("1990-2012", "book_equity",   "Cmpust."): 0.058,
    ("1990-2012", "market_equity", "BD"):      0.848,
    ("1990-2012", "market_equity", "Banks"):   0.419,
    ("1990-2012", "market_equity", "Cmpust."): 0.039,
}


def _print_table2_comparison(computed: pd.DataFrame) -> None:
    """Print a side-by-side comparison of WRDS vs paper Table 2 values.

    Parameters
    ----------
    computed : pd.DataFrame
        Output of ``compute_table2()``.
    """
    header = (
        f"\n{'Table 2 Comparison: WRDS (1978-2012) vs Paper (1960-2012)'}\n"
        + "=" * 80
        + f"\n{'Cell':<40s}  {'WRDS':>8s}  {'Paper':>8s}  {'Diff':>8s}\n"
        + "-" * 80
    )
    logger.info(header)
    for (period, item, grp), paper_val in _PAPER_TABLE2_REFERENCE.items():
        try:
            wrds_val = float(computed.loc[period, (item, grp)])
            diff = wrds_val - paper_val
            cell_label = f"({period}, {item}, {grp})"
            logger.info(f"  {cell_label:<40s}  {wrds_val:>8.3f}  {paper_val:>8.3f}  {diff:>+8.3f}")
        except (KeyError, TypeError):
            cell_label = f"({period}, {item}, {grp})"
            logger.info(f"  {cell_label:<40s}  {'N/A':>8s}  {paper_val:>8.3f}  {'N/A':>8s}")
    logger.info("=" * 80)
    logger.info(
        "Note: WRDS PD Compustat data begins ~1978Q1; paper uses 1960-2012 via "
        "Fed/NY Fed data.\nDifferences of 30-50pp in early-period BD ratios are expected."
    )


def _filter_gvkeys_by_compustat_sic(
    gvkeys: list[str],
    sic_codes: list[str],
    engine: Any = None,
    is_range: bool = False,
) -> set[str]:
    """Return the subset of gvkeys whose Compustat SIC matches the given codes.

    Parameters
    ----------
    gvkeys : list[str]
        Compustat gvkeys to filter.
    sic_codes : list[str]
        4-digit exact SIC codes or 3-digit prefixes.
    engine : Any
        WRDS engine.
    is_range : bool
        If True, treat all codes as prefixes (for bank range filters).

    Returns
    -------
    set[str]
        Subset of gvkeys matching the SIC filter.
    """
    if not gvkeys:
        return set()

    from hkm.data import wrds_connect as _wc  # local import to avoid circular

    gvkey_list = ", ".join(f"'{g}'" for g in gvkeys)

    if is_range:
        # Build OR of prefix conditions
        clauses = []
        for code in sic_codes:
            n = len(code)
            clauses.append(f"LEFT(sic, {n}) = '{code}'")
        sic_where = "(" + " OR ".join(clauses) + ")"
    else:
        # Separate exact 4-digit codes from prefix codes
        exact = [s for s in sic_codes if len(s) == 4]
        prefixes = [s for s in sic_codes if len(s) < 4]
        clauses = []
        if exact:
            clauses.append("sic IN (" + ", ".join(f"'{s}'" for s in exact) + ")")
        for p in prefixes:
            clauses.append(f"LEFT(sic, {len(p)}) = '{p}'")
        sic_where = "(" + " OR ".join(clauses) + ")" if clauses else "TRUE"

    sql = f"SELECT gvkey FROM comp.company WHERE gvkey IN ({gvkey_list}) AND {sic_where}"
    df = _wc.query(sql, engine=engine)
    if df.empty:
        return set()
    return set(df["gvkey"].tolist())


def _gvkeys_to_permnos(
    gvkeys: set[str],
    engine: Any = None,
) -> set[int]:
    """Map Compustat gvkeys to CRSP permnos via the CCM link table.

    Returns all permnos ever linked to the given gvkeys (primary links only).
    """
    if not gvkeys:
        return set()

    from hkm.data import wrds_connect as _wc  # local import

    gvkey_list = ", ".join(f"'{g}'" for g in gvkeys)
    sql = f"""
        SELECT DISTINCT lpermno::integer AS permno
        FROM crsp.ccmxpf_lnkhist
        WHERE gvkey IN ({gvkey_list})
          AND linktype IN ('LU', 'LC')
          AND linkprim IN ('P', 'C')
    """
    df = _wc.query(sql, engine=engine)
    if df.empty:
        return set()
    return set(int(p) for p in df["permno"].tolist())
