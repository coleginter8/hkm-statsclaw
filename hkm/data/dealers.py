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
from typing import TypedDict

import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "DEALER_MAPPING",
    "DealerEntry",
    "get_active_dealers",
    "get_us_gvkeys",
    "get_us_permnos",
]


class DealerEntry(TypedDict):
    """Type for a single primary dealer mapping entry."""

    dealer_name: str
    holding_company: str
    gvkey: str | None
    permno: int | None
    start_date: str
    end_date: str | None
    is_us_based: bool
    source: str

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

DEALER_MAPPING: list[DealerEntry] = [
    # -----------------------------------------------------------------------
    # US-based primary dealer holding companies (Table 1 current + Table A.1)
    #
    # gvkey and permno verified against:
    #   comp.company (SELECT gvkey, conm, sic FROM comp.company WHERE ...)
    #   crsp.ccmxpf_lnkhist (SELECT gvkey, lpermno FROM ... WHERE linktype IN
    #     ('LU','LC') AND linkprim IN ('P','C'))
    #   crsp.stocknames (SELECT permno, comnam, namedt, nameenddt FROM ...)
    # -----------------------------------------------------------------------

    # Goldman Sachs Group Inc. — IPO May 1999; gvkey=114628, permno=86868
    {
        "dealer_name": "Goldman, Sachs & Co.",
        "holding_company": "Goldman Sachs Group Inc.",
        "gvkey": "114628",
        "permno": 86868,
        "start_date": "1984-07-31",
        "end_date": None,
        "is_us_based": True,
        "source": "Table1",
    },
    # Morgan Stanley — gvkey=012124, permno=69032 (IPO 1986)
    {
        "dealer_name": "Morgan Stanley & Co. LLC",
        "holding_company": "Morgan Stanley",
        "gvkey": "012124",
        "permno": 69032,
        "start_date": "1978-02-01",
        "end_date": None,
        "is_us_based": True,
        "source": "Table1",
    },
    # Merrill Lynch & Co. — gvkey=007267, permno=52919
    {
        "dealer_name": "Merrill Lynch, Pierce, Fenner & Smith Inc.",
        "holding_company": "Merrill Lynch & Co. Inc.",
        "gvkey": "007267",
        "permno": 52919,
        "start_date": "1978-02-01",
        "end_date": "2009-01-01",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Bear Stearns — gvkey=011818, permno=68304
    {
        "dealer_name": "Bear, Stearns & Co. Inc.",
        "holding_company": "Bear Stearns Companies Inc.",
        "gvkey": "011818",
        "permno": 68304,
        "start_date": "1985-10-29",
        "end_date": "2008-10-01",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Lehman Brothers Holdings — gvkey=030128, permno=80599 (public from 1994)
    # Pre-1994 Lehman was part of Shearson/American Express (see below)
    {
        "dealer_name": "Lehman Brothers Inc.",
        "holding_company": "Lehman Brothers Holdings Inc.",
        "gvkey": "030128",
        "permno": 80599,
        "start_date": "1994-05-31",
        "end_date": "2008-09-22",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Shearson Lehman Brothers — operated under American Express 1981–1993
    # gvkey=013419 (Shearson Lehman Bros Hldg), permno=75093; brief link 1987
    # Better represented by American Express parent below for 1981-1993
    # Salomon Inc. / Citigroup chain:
    # Salomon Inc (Phibro-Salomon 1982–1986, Salomon Inc 1986–1997)
    # gvkey=008537 (Citigroup Global Mkts Hldgs), permno=27596
    {
        "dealer_name": "Salomon Brothers Inc.",
        "holding_company": "Salomon Inc.",
        "gvkey": "008537",
        "permno": 27596,
        "start_date": "1978-02-01",
        "end_date": "1997-11-28",
        "is_us_based": True,
        "source": "TableA1",
    },
    # After Travelers Group / Citigroup merger: gvkey=003243 (Citigroup Inc), permno=70519
    {
        "dealer_name": "Salomon Smith Barney Inc.",
        "holding_company": "Travelers Group / Citigroup Inc.",
        "gvkey": "003243",
        "permno": 70519,
        "start_date": "1997-11-28",
        "end_date": "2003-04-06",
        "is_us_based": True,
        "source": "TableA1",
    },
    {
        "dealer_name": "Citigroup Global Markets Inc.",
        "holding_company": "Citigroup Inc.",
        "gvkey": "003243",
        "permno": 70519,
        "start_date": "2003-04-06",
        "end_date": None,
        "is_us_based": True,
        "source": "Table1",
    },
    # JPMorgan Chase & Co. — multiple predecessors
    # Manufacturers Hanover Corp. — gvkey=007003, permno=48223 (through 1991)
    {
        "dealer_name": "Manufacturers Hanover Securities Corp.",
        "holding_company": "Manufacturers Hanover Corp.",
        "gvkey": "007003",
        "permno": 48223,
        "start_date": "1978-02-01",
        "end_date": "1992-01-01",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Chemical Banking Corp. merged with Chase in 1996
    # No distinct permno found in CRSP link for Chemical Banking Corp; use Chase
    # Chase Manhattan Corp. — gvkey=002943, permno=41718 (through 1996)
    {
        "dealer_name": "Chase Securities Inc.",
        "holding_company": "Chase Manhattan Corp.",
        "gvkey": "002943",
        "permno": 41718,
        "start_date": "1978-02-01",
        "end_date": "2001-01-01",
        "is_us_based": True,
        "source": "TableA1",
    },
    # JPMorgan Chase & Co. — gvkey=002968, permno=47896 (post 2001 merger)
    {
        "dealer_name": "J.P. Morgan Securities LLC",
        "holding_company": "JPMorgan Chase & Co.",
        "gvkey": "002968",
        "permno": 47896,
        "start_date": "2001-01-01",
        "end_date": None,
        "is_us_based": True,
        "source": "Table1",
    },
    # Bank of America / BankAmerica — gvkey=002024, permno=58827 (pre-merger)
    # NationsBank merged with BankAmerica 1998 → Bank of America (BAC)
    {
        "dealer_name": "BancAmerica Securities Inc.",
        "holding_company": "BankAmerica Corp.",
        "gvkey": "002024",
        "permno": 58827,
        "start_date": "1978-02-01",
        "end_date": "1998-09-30",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Bank of America post-merger: NationsBank became BAC; permno=59408 for NationsBank→BAC
    {
        "dealer_name": "Banc of America Securities LLC",
        "holding_company": "Bank of America Corporation",
        "gvkey": "002024",
        "permno": 58827,
        "start_date": "1998-09-30",
        "end_date": None,
        "is_us_based": True,
        "source": "Table1",
    },
    # Drexel Burnham Lambert — failed 1990-02-13; no CRSP/Compustat coverage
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
    # Kidder, Peabody & Co. — owned by GE (gvkey=005048 GE Cap Corp) pre-1994
    # GE Capital Corp is not publicly traded separately; no standalone permno
    {
        "dealer_name": "Kidder, Peabody & Co. Inc.",
        "holding_company": "General Electric Capital Corp.",
        "gvkey": None,
        "permno": None,
        "start_date": "1978-02-01",
        "end_date": "1994-12-30",
        "is_us_based": True,
        "source": "TableA1",
    },
    # PaineWebber Group Inc. — gvkey=008299, permno=54463
    {
        "dealer_name": "PaineWebber Inc.",
        "holding_company": "PaineWebber Group Inc.",
        "gvkey": "008299",
        "permno": 54463,
        "start_date": "1978-02-01",
        "end_date": "2000-12-04",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Dean Witter Reynolds / Dean Witter Discover — gvkey=003823, permno=54455
    # (through 1982 link; 1986+ Dean Witter Discover gvkey=027867, permno=78946)
    {
        "dealer_name": "Dean Witter Reynolds Inc.",
        "holding_company": "Dean Witter, Discover & Co.",
        "gvkey": "027867",
        "permno": 78946,
        "start_date": "1978-02-01",
        "end_date": "1997-05-31",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Smith Barney Holdings Inc. — gvkey=060841; no standalone permno found via link
    {
        "dealer_name": "Smith Barney Inc.",
        "holding_company": "Smith Barney Holdings Inc.",
        "gvkey": "060841",
        "permno": None,
        "start_date": "1978-02-01",
        "end_date": "1997-11-28",
        "is_us_based": True,
        "source": "TableA1",
    },
    # First Boston — acquired by Credit Suisse (foreign) 1990; no CRSP coverage post-1990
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
    # Shearson Lehman Brothers — subsidiary of American Express 1981–1993
    # American Express Co — gvkey=001447, permno=59176 (public through present)
    # Note: Shearson was a unit of AmEx; using AmEx as holding company
    {
        "dealer_name": "Shearson/American Express Inc.",
        "holding_company": "American Express Co.",
        "gvkey": "001447",
        "permno": 59176,
        "start_date": "1981-01-01",
        "end_date": "1994-01-01",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Prudential-Bache Securities — subsidiary of Prudential Insurance (private); no CRSP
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
    # Bankers Trust Corp. — gvkey=002029, permno=48354 (through 1999 DB acquisition)
    {
        "dealer_name": "BT Alex Brown Inc.",
        "holding_company": "Bankers Trust Corp.",
        "gvkey": "002029",
        "permno": 48354,
        "start_date": "1978-02-01",
        "end_date": "1999-06-04",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Jefferies Group LLC — gvkey=006239, permno=86804 (primary from 1999)
    {
        "dealer_name": "Jefferies LLC",
        "holding_company": "Jefferies Group LLC",
        "gvkey": "006239",
        "permno": 86804,
        "start_date": "2009-06-17",
        "end_date": None,
        "is_us_based": True,
        "source": "Table1",
    },
    # Cantor Fitzgerald — privately held; no CRSP/Compustat coverage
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
    # Morgan Stanley Dean Witter (transitional name 1997-2001; same entity as Morgan Stanley)
    {
        "dealer_name": "Morgan Stanley & Co. Inc. (MSDW)",
        "holding_company": "Morgan Stanley Dean Witter & Co.",
        "gvkey": "012124",
        "permno": 69032,
        "start_date": "1997-05-31",
        "end_date": "2001-06-05",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Countrywide Securities Corp. — gvkey=003555 (Countrywide Financial), permno=64565
    {
        "dealer_name": "Countrywide Securities Corp.",
        "holding_company": "Countrywide Financial Corp.",
        "gvkey": "003555",
        "permno": 64565,
        "start_date": "2004-09-20",
        "end_date": "2008-04-27",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Chemical Securities Inc. — wholly owned by Chemical Banking Corp.
    # Chemical Banking merged with Chase Manhattan in 1996 to form the combined entity.
    # Chemical Banking Corp. gvkey=002490, permno=29250 (CRSP name: Chemical Banking Corp)
    # Active as NY Fed primary dealer through ~1996 merger date.
    {
        "dealer_name": "Chemical Securities Inc.",
        "holding_company": "Chemical Banking Corp.",
        "gvkey": "002490",
        "permno": 29250,
        "start_date": "1978-02-01",
        "end_date": "1996-03-31",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Dillon, Read & Co. Inc. — private partnership; merged into SBC Warburg Dillon Read 1997.
    # NY Fed primary dealer throughout the 1990s. No public equity listing (partnership);
    # gvkey and permno are None.
    {
        "dealer_name": "Dillon, Read & Co. Inc.",
        "holding_company": "Dillon Read & Co. Inc.",
        "gvkey": None,
        "permno": None,
        "start_date": "1978-02-01",
        "end_date": "1997-09-25",
        "is_us_based": True,
        "source": "TableA1",
    },
    # Donaldson, Lufkin & Jenrette Securities Corp. (DLJ)
    # Parent: DLJ Inc. (gvkey=006267, permno=11308). Acquired by Credit Suisse 2000.
    # DLJ was a NY Fed primary dealer from 1991 through the 2000 acquisition.
    {
        "dealer_name": "Donaldson, Lufkin & Jenrette Securities Corp.",
        "holding_company": "Donaldson, Lufkin & Jenrette Inc.",
        "gvkey": "006267",
        "permno": 11308,
        "start_date": "1991-01-28",
        "end_date": "2000-11-03",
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


def get_active_dealers(date: pd.Timestamp, us_only: bool = True) -> list[DealerEntry]:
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
