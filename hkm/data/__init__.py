"""Data access modules for HKM replication.

Modules:
    wrds_connect: WRDS PostgreSQL connection utilities.
    dealers:      Primary dealer holding company mapping.
    crsp:         CRSP equity data pulls.
    compustat:    Compustat balance sheet pulls.
    intermediary: Intermediary capital ratio (η) construction.
    macro:        Macro series (FRED, Shiller, CRSP).
"""
from __future__ import annotations

__all__ = [
    "wrds_connect",
    "dealers",
    "crsp",
    "compustat",
    "intermediary",
    "macro",
]
