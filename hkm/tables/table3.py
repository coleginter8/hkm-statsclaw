"""JFE Table 3: Pairwise correlations of capital ratio with macro variables.

Computes Pearson time-series correlations over 1970Q1–2012Q4:

Panel A (levels):
  Columns: Market capital (η), Book capital (book_η), AEM leverage
  Rows:    η, book_η, AEM leverage, E/P, Unemployment, GDP,
           Financial conditions (NFCI), Market volatility

Panel B (factors/innovations):
  Columns: Market capital factor (η^Δ), Book capital factor, AEM leverage factor
  Rows:    η^Δ, Book capital factor, AEM leverage factor,
           Market excess return, E/P growth, Unemployment growth,
           GDP growth, Financial conditions growth, Market volatility growth

Reference: He, Kelly & Manela (2017) JFE Table 3 (p. 9).

Published Panel A values (selected):
  corr(η, book_η)   ≈ 0.50
  corr(η, AEM lev)  ≈ −0.42
  corr(η, E/P)      ≈ −0.83

Published Panel B values (selected):
  corr(η^Δ, book capital factor)  ≈ 0.30
  corr(η^Δ, market excess return) ≈ 0.78
  corr(η^Δ, E/P growth)           ≈ −0.75
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pandas_datareader.data as web

from hkm.data import crsp, intermediary, macro
from hkm.utils import log_change, to_quarterly

logger = logging.getLogger(__name__)

__all__ = ["compute_table3", "print_table3"]

# Default sample period for Table 3
_DEFAULT_START = "1970-01-01"
_DEFAULT_END = "2012-12-31"

# Panel A column labels (matching the paper)
_PANEL_A_COLS = ["Market capital", "Book capital", "AEM leverage"]
# Panel A row labels
_PANEL_A_ROWS = [
    "Market capital",
    "Book capital",
    "AEM leverage",
    "E/P",
    "Unemployment",
    "GDP",
    "Financial conditions",
    "Market volatility",
]

# Panel B column labels
_PANEL_B_COLS = ["Market capital factor", "Book capital factor", "AEM leverage factor"]
# Panel B row labels
_PANEL_B_ROWS = [
    "Market capital factor",
    "Book capital factor",
    "AEM leverage factor",
    "Market excess return",
    "E/P growth",
    "Unemployment growth",
    "GDP growth",
    "Financial conditions growth",
    "Market volatility growth",
]

# Minimum quarters required in common sample
_MIN_COMMON_QUARTERS = 100


def compute_table3(
    engine=None,
    start_date: str = _DEFAULT_START,
    end_date: str = _DEFAULT_END,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute JFE Table 3 — pairwise correlations.

    Parameters
    ----------
    engine : sqlalchemy.Engine | None
        Optional WRDS engine.
    start_date : str
        Start, "YYYY-MM-DD" (default 1970-01-01).
    end_date : str
        End, "YYYY-MM-DD" (default 2012-12-31).

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (panel_a, panel_b) — each a DataFrame with row/column labels
        matching JFE Table 3.

    Raises
    ------
    ValueError
        If the common sample covers fewer than ``_MIN_COMMON_QUARTERS`` quarters.
    """
    logger.info("compute_table3: building all level series")

    # ------------------------------------------------------------------
    # 1. Build level series
    # ------------------------------------------------------------------
    eta_df = intermediary.build_capital_ratio(start_date, end_date, engine=engine)
    eta_series = eta_df.set_index("date")["eta"].dropna()

    book_eta_df = intermediary.build_book_capital_ratio(start_date, end_date, engine=engine)
    book_eta_series = book_eta_df.set_index("date")["book_eta"].dropna()

    # AEM leverage (levels)
    try:
        aem_df = intermediary.load_aem_series(source="fred")
        aem_series = aem_df.set_index("date")["aem_leverage"]
    except intermediary.DataNotAvailableError as exc:
        logger.warning("AEM series not available from FRED: %s", exc)
        aem_series = pd.Series(dtype=float, name="aem_leverage")

    ep_series = macro.get_ep_ratio(start_date, end_date)
    unemp_series = macro.get_unemployment(start_date, end_date)
    gdp_series = macro.get_gdp(start_date, end_date)
    nfci_series = macro.get_nfci(start_date, end_date)
    vol_series = macro.get_market_volatility(start_date, end_date, engine=engine)

    # ------------------------------------------------------------------
    # 2. Build factor/innovation series
    # ------------------------------------------------------------------
    logger.info("compute_table3: building factor series")

    eta_delta = intermediary.build_capital_factor(eta_series)
    book_eta_factor = intermediary.build_book_capital_factor(book_eta_series)

    # AEM leverage factor
    try:
        aem_full = intermediary.load_aem_series(source="fred")
        aem_levfac = aem_full.set_index("date")["aem_levfac"]
    except intermediary.DataNotAvailableError:
        aem_levfac = pd.Series(dtype=float, name="aem_levfac")

    # Market excess return: CRSP VW return − T-bill rate (both quarterly)
    vw_monthly = crsp.get_vw_index_returns(start_date, end_date, engine=engine)
    if not vw_monthly.empty:
        vw_series = vw_monthly.set_index("date")["vwretd"]
        vw_quarterly = to_quarterly(vw_series, method="last")
        # Compound 3 monthly returns to get quarterly return
        vw_quarterly_compound = _compound_quarterly(vw_monthly)
    else:
        vw_quarterly_compound = pd.Series(dtype=float)

    tbill = macro.get_tbill_rate(start_date, end_date) / 100 / 4  # quarterly rate
    market_excess = vw_quarterly_compound.subtract(tbill, fill_value=0.0)

    # Log-change factors for macro variables
    ep_growth = log_change(ep_series)
    unemp_growth = log_change(unemp_series)
    gdp_growth = log_change(gdp_series)
    nfci_change = nfci_series.diff()  # first difference (NFCI is already standardized)
    vol_growth = log_change(vol_series)

    # ------------------------------------------------------------------
    # 3. Validate common sample
    # ------------------------------------------------------------------
    level_frame = pd.DataFrame({
        "Market capital": eta_series,
        "Book capital": book_eta_series,
        "AEM leverage": aem_series,
    })
    common_levels = level_frame.dropna(how="all")
    common_n = common_levels.dropna(subset=["Market capital", "Book capital"]).shape[0]

    if common_n < _MIN_COMMON_QUARTERS:
        raise ValueError(
            f"Common sample for η, book_η has only {common_n} quarters "
            f"(minimum required: {_MIN_COMMON_QUARTERS}). "
            "Check that WRDS data covers the full 1970Q1–2012Q4 range."
        )

    # ------------------------------------------------------------------
    # 4. Panel A: level correlations
    # ------------------------------------------------------------------
    panel_a_data = pd.DataFrame({
        "Market capital": eta_series,
        "Book capital": book_eta_series,
        "AEM leverage": aem_series,
        "E/P": ep_series,
        "Unemployment": unemp_series,
        "GDP": gdp_series,
        "Financial conditions": nfci_series,
        "Market volatility": vol_series,
    })
    panel_a = _compute_correlation_panel(
        panel_a_data,
        col_vars=_PANEL_A_COLS,
        row_vars=_PANEL_A_ROWS,
    )

    # ------------------------------------------------------------------
    # 5. Panel B: factor correlations
    # ------------------------------------------------------------------
    panel_b_data = pd.DataFrame({
        "Market capital factor": eta_delta,
        "Book capital factor": book_eta_factor,
        "AEM leverage factor": aem_levfac,
        "Market excess return": market_excess,
        "E/P growth": ep_growth,
        "Unemployment growth": unemp_growth,
        "GDP growth": gdp_growth,
        "Financial conditions growth": nfci_change,
        "Market volatility growth": vol_growth,
    })
    panel_b = _compute_correlation_panel(
        panel_b_data,
        col_vars=_PANEL_B_COLS,
        row_vars=_PANEL_B_ROWS,
    )

    logger.info("compute_table3: complete. Panel A shape=%s, Panel B shape=%s",
                panel_a.shape, panel_b.shape)
    return panel_a, panel_b


def print_table3(panel_a: pd.DataFrame, panel_b: pd.DataFrame) -> str:
    """Format Table 3 as a publication-style string.

    Parameters
    ----------
    panel_a : pd.DataFrame
        Panel A output from ``compute_table3()``.
    panel_b : pd.DataFrame
        Panel B output from ``compute_table3()``.

    Returns
    -------
    str
        Multi-line string representation matching JFE Table 3 layout.
    """
    lines = []
    lines.append("JFE Table 3: Pairwise correlations (1970Q1–2012Q4)")
    lines.append("=" * 70)
    lines.append("")
    lines.append("Panel A: Correlations of levels")
    lines.append("-" * 70)

    # Header
    header = f"{'':30s}"
    for col in _PANEL_A_COLS:
        header += f"  {col:>16s}"
    lines.append(header)
    lines.append("-" * 70)

    for row in _PANEL_A_ROWS:
        row_str = f"{row:30s}"
        for col in _PANEL_A_COLS:
            val = panel_a.loc[row, col]
            if pd.isna(val):
                row_str += f"  {'—':>16s}"
            else:
                row_str += f"  {val:>16.2f}"
        lines.append(row_str)

    lines.append("")
    lines.append("Panel B: Correlations of factors (innovations / growth rates)")
    lines.append("-" * 70)

    header_b = f"{'':30s}"
    for col in _PANEL_B_COLS:
        header_b += f"  {col:>16s}"
    lines.append(header_b)
    lines.append("-" * 70)

    for row in _PANEL_B_ROWS:
        row_str = f"{row:30s}"
        for col in _PANEL_B_COLS:
            val = panel_b.loc[row, col]
            if pd.isna(val):
                row_str += f"  {'—':>16s}"
            else:
                row_str += f"  {val:>16.2f}"
        lines.append(row_str)

    lines.append("=" * 70)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _compute_correlation_panel(
    data: pd.DataFrame,
    col_vars: list[str],
    row_vars: list[str],
) -> pd.DataFrame:
    """Compute a pairwise Pearson correlation panel.

    Uses pairwise complete cases for each pair (equivalent to pandas
    ``corr()`` default behavior).

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame with all variables as columns, DatetimeIndex.
    col_vars : list[str]
        Column variable names (the three capital ratio measures).
    row_vars : list[str]
        Row variable names (all 8 or 9 variables including macro).

    Returns
    -------
    pd.DataFrame
        Shape (len(row_vars), len(col_vars)), values in [−1, 1].
    """
    data = data.copy()
    data.index = pd.to_datetime(data.index)

    result = pd.DataFrame(index=row_vars, columns=col_vars, dtype=float)

    for row_var in row_vars:
        for col_var in col_vars:
            if row_var not in data.columns or col_var not in data.columns:
                result.loc[row_var, col_var] = np.nan
                continue

            # Pairwise: extract as Series to avoid duplicate-column issues
            s_row = data[row_var] if isinstance(data[row_var], pd.Series) else data[row_var].iloc[:, 0]
            s_col = data[col_var] if isinstance(data[col_var], pd.Series) else data[col_var].iloc[:, 0]

            # Drop NaN in either series
            combined = pd.concat([s_row.rename("r"), s_col.rename("c")], axis=1).dropna()
            if len(combined) < 2:
                result.loc[row_var, col_var] = np.nan
            else:
                corr_val = combined["r"].corr(combined["c"])
                result.loc[row_var, col_var] = round(float(corr_val), 2)

    return result


def _compound_quarterly(monthly_df: pd.DataFrame) -> pd.Series:
    """Compound monthly VW returns to quarterly returns.

    Parameters
    ----------
    monthly_df : pd.DataFrame
        DataFrame with columns [date, vwretd].

    Returns
    -------
    pd.Series
        Quarterly compounded VW returns, indexed by quarter-end date.
    """
    if monthly_df.empty:
        return pd.Series(dtype=float)

    df = monthly_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")

    # (1 + r_monthly)
    df["gross"] = 1.0 + df["vwretd"]

    # Compound within each quarter
    quarterly_gross = df["gross"].resample("QE").prod()
    quarterly_ret = quarterly_gross - 1.0
    return quarterly_ret.rename("market_excess_return")
