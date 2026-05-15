"""Shared utility functions for HKM replication.

Provides date manipulation, frequency conversion, and log-change helpers.
"""
from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "quarter_end",
    "to_quarterly",
    "log_change",
    "align_to_quarter_end",
]


def quarter_end(date: pd.Timestamp) -> pd.Timestamp:
    """Return the last calendar day of the quarter containing ``date``.

    Parameters
    ----------
    date : pd.Timestamp
        Any date.

    Returns
    -------
    pd.Timestamp
        The last day of the quarter (March 31, June 30, Sep 30, or Dec 31).

    Examples
    --------
    >>> quarter_end(pd.Timestamp("2020-02-15"))
    Timestamp('2020-03-31 00:00:00')
    >>> quarter_end(pd.Timestamp("2020-12-01"))
    Timestamp('2020-12-31 00:00:00')
    """
    return date + pd.offsets.QuarterEnd(0)


def to_quarterly(series: pd.Series, method: str = "last") -> pd.Series:
    """Convert a monthly or daily Series to quarterly frequency.

    Takes the last observation of each quarter by default.  The output
    index contains quarter-end dates (last day of March/June/Sep/Dec).

    Parameters
    ----------
    series : pd.Series
        Input series with a DatetimeIndex.
    method : str
        Aggregation method.  Currently only ``"last"`` is supported (takes
        the last observation within each quarter).

    Returns
    -------
    pd.Series
        Quarterly series indexed by quarter-end dates.

    Raises
    ------
    ValueError
        If ``method`` is not ``"last"``.
    """
    if method != "last":
        raise ValueError(f"Only method='last' is supported; got '{method}'")

    series = series.copy()
    if not isinstance(series.index, pd.DatetimeIndex):
        series.index = pd.to_datetime(series.index)

    # Resample to quarter-end frequency, taking the last observation
    quarterly = series.resample("QE").last()
    return quarterly


def log_change(series: pd.Series) -> pd.Series:
    """Compute log(x_t / x_{t-1}) = log(x_t) − log(x_{t-1}).

    Parameters
    ----------
    series : pd.Series
        Input series with positive values.

    Returns
    -------
    pd.Series
        Log-change series with the same index as input.  The first element
        is NaN.  Any zero or negative input values produce NaN in the output
        (no error is raised, but a warning is logged).

    Notes
    -----
    Uses ``numpy.log`` internally.  Log of zero or negative is treated as
    NaN rather than raising an exception.
    """
    import numpy as np

    s = series.copy().astype(float)
    if (s <= 0).any():
        n_bad = (s <= 0).sum()
        logger.warning("log_change: %d non-positive values set to NaN", n_bad)
        s[s <= 0] = float("nan")

    return s.apply(lambda x: float("nan") if pd.isna(x) else x).pipe(
        lambda x: x.div(x.shift(1)).pipe(np.log)
    )


def align_to_quarter_end(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Convert a date column to quarter-end dates.

    Maps each date to the last day of the calendar quarter it falls in.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing a date column.
    date_col : str
        Name of the date column.

    Returns
    -------
    pd.DataFrame
        A copy of ``df`` with ``date_col`` replaced by quarter-end dates.
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col]).apply(quarter_end)
    return df
