"""WRDS PostgreSQL connection utilities.

Credentials are read from ``~/.pgpass`` (standard PostgreSQL password file).
The file must have permissions 600 and contain a line of the form::

    wrds-pgdata.wharton.upenn.edu:9737:wrds:coleginter:<password>

Never hardcode passwords in source code.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pandas as pd
import sqlalchemy

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Connection constants
# ---------------------------------------------------------------------------

WRDS_HOST = "wrds-pgdata.wharton.upenn.edu"
WRDS_PORT = 9737
WRDS_DB = "wrds"
WRDS_USER = "coleginter"

_CONNECTION_STRING = (
    f"postgresql+psycopg2://{WRDS_USER}@{WRDS_HOST}:{WRDS_PORT}/{WRDS_DB}"
)

# Module-level singleton engine (lazy-initialized)
_engine: sqlalchemy.Engine | None = None

__all__ = ["WRDS_HOST", "WRDS_PORT", "WRDS_DB", "WRDS_USER", "get_engine", "query"]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_engine() -> sqlalchemy.Engine:
    """Return (or create) a SQLAlchemy engine connected to WRDS.

    Credentials are read from ``~/.pgpass`` automatically by psycopg2.
    The engine is cached at module level so repeated calls reuse the same pool.

    Returns
    -------
    sqlalchemy.Engine
        Connected engine with pool_pre_ping=True and 30-second connect timeout.

    Raises
    ------
    ConnectionError
        If the connection cannot be established.
    """
    global _engine
    if _engine is not None:
        return _engine

    try:
        engine = sqlalchemy.create_engine(
            _CONNECTION_STRING,
            connect_args={"connect_timeout": 30},
            pool_pre_ping=True,
            pool_size=5,
            max_overflow=10,
        )
        # Verify the connection works
        with engine.connect() as conn:
            conn.execute(sqlalchemy.text("SELECT 1"))
        logger.info("WRDS connection established (host=%s, user=%s)", WRDS_HOST, WRDS_USER)
        _engine = engine
        return _engine
    except Exception as exc:
        raise ConnectionError(
            f"Cannot connect to WRDS at {WRDS_HOST}:{WRDS_PORT}. "
            f"Ensure ~/.pgpass contains the correct credentials for user '{WRDS_USER}'. "
            f"Original error: {exc}"
        ) from exc


def query(sql: str, engine: sqlalchemy.Engine | None = None) -> pd.DataFrame:
    """Execute a SQL query against WRDS and return a DataFrame.

    Parameters
    ----------
    sql : str
        The SQL query to execute.
    engine : sqlalchemy.Engine | None
        Optional engine. If None, ``get_engine()`` is called automatically.

    Returns
    -------
    pd.DataFrame
        Query results. Columns match the SQL SELECT list.

    Raises
    ------
    ConnectionError
        If no WRDS connection can be established.
    """
    if engine is None:
        engine = get_engine()
    with engine.connect() as conn:
        df = pd.read_sql(sql, conn)
    return df
