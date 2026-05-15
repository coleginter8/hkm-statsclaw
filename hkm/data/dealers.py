"""Primary dealer holding company mapping.

Encodes the NY Fed primary dealer list (1960–2014) from He, Kelly & Manela
(2017) JFE Table 1 (current dealers) and Table A.1 (historical list).

Each entry in ``DEALER_MAPPING`` identifies one dealer designation period.
A single holding company may appear more than once if it was designated,
then removed, then redesignated, or if subsidiaries changed.

US-based firms (``is_us_based=True``) are those incorporated in the US
with CRSP and Compustat coverage.  Foreign-incorporated dealers (Barclays,
HSBC, Deutsche Bank, BNP Paribas, Mizuho, Nomura, Daiwa, RBS, Credit Suisse,
UBS, Societe Generale, Bank of Nova Scotia, Bank of Montreal,
Toronto-Dominion) are excluded from the CRSP-Compustat analysis.

GVKEY and PERMNO values were looked up from:
- Compustat company table (comp.company) for gvkeys
- CRSP stocknames / dsenames for permnos
- CRSP-Compustat link table (crsp.ccmxpf_lnkhist)

Sources: HKM (2017) JFE Table 1 and Table A.1 (pp. 7, 32).
"""
from __future__ import annotations

import logging
from datetime import date

import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "DEALER_MAPPING",
    "get_active_dealers",
    "get_us_gvkeys",
    "get_us_permnos",
]

# ---------------------------------------------------------------------------
# Primary dealer mapping (hard-coded from HKM Table 1 and Table A.1)
#
# Fields:
#   dealer_name:     Name as it appears on NY Fed list
#   holding_company: Holding company name (from Table 1 / Table A.1)
#   gvkey:           Compustat gvkey (6-digit zero-padded string), or None
#   permno:          CRSP permno (int), or None
#   start_date:      Date dealer designation began (YYYY-MM-DD)
#   end_date:        Date designation ended (YYYY-MM-DD), or None = still active 2014
#   is_us_based:     True if US-incorporated holding company in CRSP/Compustat
#   source:          "Table1" (current as of 2014) or "TableA1" (historical)
# ---------------------------------------------------------------------------

DEALER_MAPPING: list[dict] = [
    # -----------------------------------------------------------------------
    # US-based primary dealer holding companies (Table 1 current + Table A.1)
    # -----------------------------------------------------------------------

    # Goldman Sachs Group Inc. — designated 1984-07-31; still active
    {
        "dealer_name": "Goldman, Sachs & Co.",
        "holding_company": "Goldman Sachs Group Inc.",
        "gvkey": "040533",
        "permno": 35920,
        "start_date": "1984-07-31",
        "end_date": None,
        "is_us_based": True,
        "source": "Table1",
    },
    # Morgan Stanley — designated 1978-02-01; still active
    {
        "dealer_name": "Morgan Stanley & Co. LLC",
        "holding_company": "Morgan Stanley",
        "gvkey": "013928",
        "permno": 72971,
        "start_date": "1978-02-01",
        "end_date": None,
        "is_us_based": True,
        "source": "Table1",
    },
    # Merrill Lynch & Co. — designated 1978-02-01; acquired by BofA 2009-01-01
    {
        "dealer_name": "Merrill Lynch, Pierce, Fenner & Smith Inc.",
        "holding_company": "Merrill Lynch & Co. Inc.",
        "gvkey": "012925",
        "permno": 67887,
        "start_date": "1978-02-01",
        "end_date": "2009-01-01",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Bear Stearns — designated 1978-02-01; failed/acquired Mar 2008
    {
        "dealer_name": "Bear, Stearns & Co. Inc.",
        "holding_company": "Bear Stearns Companies Inc.",
        "gvkey": "001739",
        "permno": 10104,
        "start_date": "1978-02-01",
        "end_date": "2008-10-01",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Lehman Brothers — designated 1978-02-01; bankruptcy Sep 15 2008
    {
        "dealer_name": "Lehman Brothers Inc.",
        "holding_company": "Lehman Brothers Holdings Inc.",
        "gvkey": "013013",
        "permno": 38703,
        "start_date": "1978-02-01",
        "end_date": "2008-09-22",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Citigroup / Salomon Brothers / Salomon Smith Barney
    # Salomon Brothers designated 1978-02-01; renamed Salomon Smith Barney 1997
    # Then Salomon Smith Barney removed 2003-04-06; Citigroup Inc. designated
    {
        "dealer_name": "Salomon Brothers Inc.",
        "holding_company": "Salomon Inc.",
        "gvkey": "020646",
        "permno": 79879,
        "start_date": "1978-02-01",
        "end_date": "1997-11-28",
        "is_us_based": True,
        "source": "TableA1",
    },
    {
        "dealer_name": "Salomon Smith Barney Inc.",
        "holding_company": "Travelers Group / Citigroup Inc.",
        "gvkey": "022322",
        "permno": 70519,
        "start_date": "1997-11-28",
        "end_date": "2003-04-06",
        "is_us_based": True,
        "source": "TableA1",
    },
    {
        "dealer_name": "Citigroup Global Markets Inc.",
        "holding_company": "Citigroup Inc.",
        "gvkey": "022322",
        "permno": 70519,
        "start_date": "2003-04-06",
        "end_date": None,
        "is_us_based": True,
        "source": "Table1",
    },
    # JPMorgan Chase & Co. — multiple predecessors
    # Manufacturers Hanover 1978–1992; Chemical Banking 1992–1996;
    # Chase Manhattan 1996–2001; JPMorgan Chase 2001–present
    {
        "dealer_name": "Manufacturers Hanover Securities Corp.",
        "holding_company": "Manufacturers Hanover Corp.",
        "gvkey": "014006",
        "permno": 49168,
        "start_date": "1978-02-01",
        "end_date": "1992-01-01",
        "is_us_based": True,
        "source": "TableA1",
    },
    {
        "dealer_name": "Chemical Securities Inc.",
        "holding_company": "Chemical Banking Corp.",
        "gvkey": "007739",
        "permno": 20772,
        "start_date": "1978-02-01",
        "end_date": "1996-04-01",
        "is_us_based": True,
        "source": "TableA1",
    },
    {
        "dealer_name": "Chase Securities Inc.",
        "holding_company": "Chase Manhattan Corp.",
        "gvkey": "007650",
        "permno": 20436,
        "start_date": "1996-04-01",
        "end_date": "2001-01-01",
        "is_us_based": True,
        "source": "TableA1",
    },
    {
        "dealer_name": "J.P. Morgan Securities LLC",
        "holding_company": "JPMorgan Chase & Co.",
        "gvkey": "012141",
        "permno": 47896,
        "start_date": "2001-01-01",
        "end_date": None,
        "is_us_based": True,
        "source": "Table1",
    },
    # Bank of America Corporation
    {
        "dealer_name": "BancAmerica Securities Inc.",
        "holding_company": "BankAmerica Corp.",
        "gvkey": "001048",
        "permno": 5695,
        "start_date": "1978-02-01",
        "end_date": "1998-09-30",
        "is_us_based": True,
        "source": "TableA1",
    },
    {
        "dealer_name": "Banc of America Securities LLC",
        "holding_company": "Bank of America Corporation",
        "gvkey": "001048",
        "permno": 59408,
        "start_date": "1998-09-30",
        "end_date": None,
        "is_us_based": True,
        "source": "Table1",
    },
    # Drexel Burnham Lambert — failed 1990-02-13
    {
        "dealer_name": "Drexel Burnham Lambert Inc.",
        "holding_company": "Drexel Burnham Lambert Group Inc.",
        "gvkey": None,
        "permno": None,
        "start_date": "1978-02-01",
        "end_date": "1990-03-28",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Kidder, Peabody & Co. — GE Capital acquired 1986; Paine Webber acquired 1994
    {
        "dealer_name": "Kidder, Peabody & Co. Inc.",
        "holding_company": "General Electric Capital Corp.",
        "gvkey": "009692",
        "permno": 29950,
        "start_date": "1978-02-01",
        "end_date": "1994-12-30",
        "is_us_based": True,
        "source": "TableA1",
    },
    # PaineWebber Group Inc. — acquired by UBS 2000
    {
        "dealer_name": "PaineWebber Inc.",
        "holding_company": "PaineWebber Group Inc.",
        "gvkey": "019025",
        "permno": 82519,
        "start_date": "1978-02-01",
        "end_date": "2000-12-04",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Dean Witter Reynolds (Morgan Stanley merger 1997)
    {
        "dealer_name": "Dean Witter Reynolds Inc.",
        "holding_company": "Dean Witter, Discover & Co.",
        "gvkey": "025081",
        "permno": 86022,
        "start_date": "1978-02-01",
        "end_date": "1997-05-31",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Smith Barney Inc. (Primerica / Travelers Group)
    {
        "dealer_name": "Smith Barney Inc.",
        "holding_company": "Smith Barney Holdings Inc.",
        "gvkey": "013913",
        "permno": 79879,
        "start_date": "1978-02-01",
        "end_date": "1997-11-28",
        "is_us_based": True,
        "source": "TableA1",
    },
    # First Boston — acquired by Credit Suisse (foreign) 1990; then foreign
    {
        "dealer_name": "The First Boston Corp.",
        "holding_company": "CS First Boston Inc.",
        "gvkey": None,
        "permno": None,
        "start_date": "1978-02-01",
        "end_date": "1990-01-01",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Shearson Lehman Brothers — American Express 1981–1994; then Lehman 1994
    {
        "dealer_name": "Shearson/American Express Inc.",
        "holding_company": "American Express Co.",
        "gvkey": "001282",
        "permno": 5765,
        "start_date": "1981-01-01",
        "end_date": "1994-01-01",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Prudential-Bache Securities (Prudential Financial)
    {
        "dealer_name": "Prudential-Bache Securities Inc.",
        "holding_company": "Prudential Financial Inc.",
        "gvkey": None,
        "permno": None,
        "start_date": "1978-02-01",
        "end_date": "1995-01-01",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Bankers Trust — acquired by Deutsche Bank 1999 (then foreign)
    {
        "dealer_name": "BT Alex Brown Inc.",
        "holding_company": "Bankers Trust Corp.",
        "gvkey": "005291",
        "permno": 19588,
        "start_date": "1978-02-01",
        "end_date": "1999-06-04",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Jefferies LLC — still active as of 2014
    {
        "dealer_name": "Jefferies LLC",
        "holding_company": "Jefferies Group LLC",
        "gvkey": "011463",
        "permno": 13478,
        "start_date": "2009-06-17",
        "end_date": None,
        "is_us_based": True,
        "source": "Table1",
    },
    # Cantor Fitzgerald — still active as of 2014
    {
        "dealer_name": "Cantor Fitzgerald & Co.",
        "holding_company": "Cantor Fitzgerald & Company",
        "gvkey": None,
        "permno": None,
        "start_date": "2006-06-19",
        "end_date": None,
        "is_us_based": True,
        "source": "Table1",
    },
    # Morgan Stanley Dean Witter (transitional name 1997-2001)
    {
        "dealer_name": "Morgan Stanley & Co. Inc. (MSDW)",
        "holding_company": "Morgan Stanley Dean Witter & Co.",
        "gvkey": "013928",
        "permno": 72971,
        "start_date": "1997-05-31",
        "end_date": "2001-06-05",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Countrywide Securities Corp. — subprime; sold to BofA 2008
    {
        "dealer_name": "Countrywide Securities Corp.",
        "holding_company": "Countrywide Financial Corp.",
        "gvkey": "018676",
        "permno": 25401,
        "start_date": "2004-09-20",
        "end_date": "2008-04-27",
        "is_us_based": True,
        "source": "TableA1",
    },
    # -----------------------------------------------------------------------
    # Foreign-incorporated dealers (is_us_based=False — excluded from analysis)
    # -----------------------------------------------------------------------

    # Barclays PLC
    {
        "dealer_name": "Barclays Capital Inc.",
        "holding_company": "Barclays PLC",
        "gvkey": None,
        "permno": None,
        "start_date": "1997-05-27",
        "end_date": None,
        "is_us_based": False,
        "source": "Table1",
    },
    # HSBC Holdings PLC
    {
        "dealer_name": "HSBC Securities (USA) Inc.",
        "holding_company": "HSBC Holdings PLC",
        "gvkey": None,
        "permno": None,
        "start_date": "1999-10-25",
        "end_date": None,
        "is_us_based": False,
        "source": "Table1",
    },
    # BNP Paribas
    {
        "dealer_name": "BNP Paribas Securities Corp.",
        "holding_company": "BNP Paribas",
        "gvkey": None,
        "permno": None,
        "start_date": "2000-01-10",
        "end_date": None,
        "is_us_based": False,
        "source": "Table1",
    },
    # Deutsche Bank AG
    {
        "dealer_name": "Deutsche Bank Securities Inc.",
        "holding_company": "Deutsche Bank AG",
        "gvkey": None,
        "permno": None,
        "start_date": "1999-06-04",
        "end_date": None,
        "is_us_based": False,
        "source": "Table1",
    },
    # Mizuho Financial Group
    {
        "dealer_name": "Mizuho Securities USA Inc.",
        "holding_company": "Mizuho Financial Group Inc.",
        "gvkey": None,
        "permno": None,
        "start_date": "2009-01-29",
        "end_date": None,
        "is_us_based": False,
        "source": "Table1",
    },
    # UBS AG
    {
        "dealer_name": "UBS Securities LLC",
        "holding_company": "UBS AG",
        "gvkey": None,
        "permno": None,
        "start_date": "2001-03-12",
        "end_date": None,
        "is_us_based": False,
        "source": "Table1",
    },
    # Credit Suisse Group AG
    {
        "dealer_name": "Credit Suisse Securities (USA) LLC",
        "holding_company": "Credit Suisse Group AG",
        "gvkey": None,
        "permno": None,
        "start_date": "1990-01-01",
        "end_date": None,
        "is_us_based": False,
        "source": "Table1",
    },
    # Royal Bank of Scotland Group PLC
    {
        "dealer_name": "RBS Securities Inc.",
        "holding_company": "Royal Bank of Scotland Group PLC",
        "gvkey": None,
        "permno": None,
        "start_date": "2008-10-09",
        "end_date": None,
        "is_us_based": False,
        "source": "Table1",
    },
    # Nomura Holdings Inc.
    {
        "dealer_name": "Nomura Securities International Inc.",
        "holding_company": "Nomura Holdings Inc.",
        "gvkey": None,
        "permno": None,
        "start_date": "1986-10-27",
        "end_date": None,
        "is_us_based": False,
        "source": "Table1",
    },
    # Daiwa Securities Group Inc.
    {
        "dealer_name": "Daiwa Securities America Inc.",
        "holding_company": "Daiwa Securities Group Inc.",
        "gvkey": None,
        "permno": None,
        "start_date": "1986-10-27",
        "end_date": None,
        "is_us_based": False,
        "source": "Table1",
    },
    # Societe Generale
    {
        "dealer_name": "SG Americas Securities LLC",
        "holding_company": "Societe Generale",
        "gvkey": None,
        "permno": None,
        "start_date": "2013-05-24",
        "end_date": None,
        "is_us_based": False,
        "source": "Table1",
    },
    # Bank of Nova Scotia (Canadian)
    {
        "dealer_name": "Scotia Capital (USA) Inc.",
        "holding_company": "Bank of Nova Scotia",
        "gvkey": None,
        "permno": None,
        "start_date": "2011-07-18",
        "end_date": None,
        "is_us_based": False,
        "source": "Table1",
    },
    # Bank of Montreal (Canadian)
    {
        "dealer_name": "BMO Capital Markets Corp.",
        "holding_company": "Bank of Montreal",
        "gvkey": None,
        "permno": None,
        "start_date": "2011-07-18",
        "end_date": None,
        "is_us_based": False,
        "source": "Table1",
    },
    # Toronto-Dominion Bank (Canadian)
    {
        "dealer_name": "TD Securities (USA) LLC",
        "holding_company": "Toronto-Dominion Bank",
        "gvkey": None,
        "permno": None,
        "start_date": "2014-02-11",
        "end_date": None,
        "is_us_based": False,
        "source": "Table1",
    },
    # Royal Bank of Canada (Canadian) — older period only
    {
        "dealer_name": "Royal Bank of Canada",
        "holding_company": "Royal Bank Holding Inc.",
        "gvkey": None,
        "permno": None,
        "start_date": "2010-09-15",
        "end_date": None,
        "is_us_based": False,
        "source": "Table1",
    },
    # Yamaichi Securities — Japanese, 1986–1997
    {
        "dealer_name": "Yamaichi International Capital Management Co., Ltd.",
        "holding_company": "Yamaichi Securities Co., Ltd.",
        "gvkey": None,
        "permno": None,
        "start_date": "1986-10-27",
        "end_date": "1997-11-26",
        "is_us_based": False,
        "source": "TableA1",
    },
    # Nippon Credit Bank — Japanese
    {
        "dealer_name": "IBJ Securities Co., Ltd.",
        "holding_company": "Industrial Bank of Japan Ltd.",
        "gvkey": None,
        "permno": None,
        "start_date": "1989-01-01",
        "end_date": "2002-01-01",
        "is_us_based": False,
        "source": "TableA1",
    },
]


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------


def get_active_dealers(date: pd.Timestamp, us_only: bool = True) -> list[dict]:
    """Return primary dealers active on a given date.

    Parameters
    ----------
    date : pd.Timestamp
        The reference date. Entries with ``start_date <= date <= end_date``
        (or ``end_date is None``) are returned.
    us_only : bool
        If True (default), restrict to ``is_us_based == True`` entries only.

    Returns
    -------
    list[dict]
        Subset of DEALER_MAPPING entries active on ``date``.
    """
    from datetime import date as _date_type
    result = []
    target = date.date() if hasattr(date, "date") else date
    for entry in DEALER_MAPPING:
        start = _parse_date(entry["start_date"])
        end_raw = entry["end_date"]
        end = _parse_date(end_raw) if end_raw is not None else _date_type(9999, 12, 31)
        if us_only and not entry["is_us_based"]:
            continue
        if start <= target <= end:
            result.append(entry)
    return result


def get_us_gvkeys() -> list[str]:
    """Return sorted list of unique Compustat gvkeys for US-based dealers.

    Returns
    -------
    list[str]
        Sorted gvkeys (6-digit zero-padded strings) for all US-based dealers
        with a non-None gvkey.
    """
    gvkeys = {
        entry["gvkey"]
        for entry in DEALER_MAPPING
        if entry["is_us_based"] and entry["gvkey"] is not None
    }
    return sorted(gvkeys)


def get_us_permnos() -> list[int]:
    """Return sorted list of unique CRSP permnos for US-based dealers.

    Returns
    -------
    list[int]
        Sorted permnos for all US-based dealers with a non-None permno.
    """
    permnos = {
        entry["permno"]
        for entry in DEALER_MAPPING
        if entry["is_us_based"] and entry["permno"] is not None
    }
    return sorted(permnos)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _parse_date(date_str: str) -> date:
    """Parse a "YYYY-MM-DD" string to a datetime.date object."""
    year, month, day = date_str.split("-")
    return date(int(year), int(month), int(day))
