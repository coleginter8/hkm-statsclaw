# HKM Replication

Replication of **Tables 2 and 3** from:

> He, Z., Kelly, B., & Manela, A. (2017). Intermediary asset pricing: New theory and evidence. *Journal of Financial Economics*, 126(1), 1–35.

## What This Package Replicates

**Table 2 — Primary dealer size comparison ratios**  
At the end of each calendar month, computes the ratio of the aggregate balance sheet of US-based primary dealer holding companies to each of three comparison groups (all broker-dealers, all banks, all Compustat firms). Reports time-series averages for three periods: 1960–2012, 1960–1990, 1990–2012.

**Table 3 — Pairwise correlations**  
Computes Pearson correlations over 1970Q1–2012Q4 between:
- **Panel A (levels)**: Market capital ratio (η), Book capital ratio, AEM leverage vs. E/P, Unemployment, GDP, NFCI, and realized market volatility.
- **Panel B (factors)**: Capital factor η^Δ, Book capital factor, AEM leverage factor vs. market excess return and log-changes of macro variables.

## Requirements

- Python ≥ 3.10
- WRDS subscription (Compustat and CRSP access)
- `~/.pgpass` configured with WRDS credentials

## Installation

```bash
pip install -e ".[dev]"
```

## WRDS Setup

Ensure `~/.pgpass` contains:

```
wrds-pgdata.wharton.upenn.edu:9737:wrds:coleginter:<password>
```

Set file permissions: `chmod 600 ~/.pgpass`

## Quick Start

```python
from hkm.tables.table2 import compute_table2, print_table2
from hkm.tables.table3 import compute_table3, print_table3

# Replicate Table 2
table2 = compute_table2()
print(print_table2(table2))

# Replicate Table 3
panel_a, panel_b = compute_table3()
print(print_table3(panel_a, panel_b))
```

## Package Structure

```
hkm/
├── data/
│   ├── wrds_connect.py    # WRDS PostgreSQL connection
│   ├── dealers.py         # Primary dealer holding company mapping
│   ├── crsp.py            # CRSP equity data pulls
│   ├── compustat.py       # Compustat balance sheet pulls
│   ├── intermediary.py    # η construction and factor innovation
│   └── macro.py           # FRED and Shiller macro series
├── tables/
│   ├── table2.py          # JFE Table 2: size comparison ratios
│   └── table3.py          # JFE Table 3: pairwise correlations
└── utils.py               # Date alignment, log-change helpers
```

## Data Sources

| Series | Source | Notes |
|--------|--------|-------|
| Market equity, VW index returns | WRDS CRSP (`crsp.msf`, `crsp.msi`) | Monthly |
| Balance sheet (AT, CEQ) | WRDS Compustat (`comp.fundq`) | Quarterly |
| CRSP-Compustat link | WRDS (`crsp.ccmxpf_lnkhist`) | Link table |
| E/P ratio | [Robert Shiller's website](http://www.econ.yale.edu/~shiller/data/ie_data.xls) | Monthly, auto-downloaded |
| Unemployment | FRED series `UNRATE` | Monthly → quarterly |
| Real GDP | FRED series `GDPC1` | Quarterly |
| NFCI | FRED series `NFCI` | Weekly → quarterly |
| T-bill rate | FRED series `TB3MS` | Monthly → quarterly |
| AEM leverage | Fed Z.1 Flow of Funds | See notes below |

### AEM Leverage Series

The AEM leverage series (from Adrian, Etula & Muir 2014) comes from the Federal Reserve Z.1 release, Security Brokers and Dealers section. The FRED series codes (FL664090005Q and FL664190005Q) may be discontinued. If automatic download fails:

1. Download from the Fed's Data Download Program: https://www.federalreserve.gov/releases/z1/
2. Save as `data-raw/aem_leverage.csv` with columns `[date, aem_leverage, aem_capital, aem_levfac]`
3. Pass the path: `load_aem_series(source="data-raw/aem_leverage.csv")`

## Running Tests

```bash
# Fast unit tests only (no WRDS or network required)
pytest tests/ -m "not wrds and not network and not integration"

# All tests including WRDS integration (requires live connection)
pytest tests/ -m "integration"
```

## Primary Dealer Identification

The package hard-codes the NY Fed primary dealer list from HKM Table 1 (current, as of Feb 2014) and Table A.1 (historical, 1960–2014). US-based holding companies are matched to CRSP permnos and Compustat gvkeys. Foreign-incorporated dealers (Barclays, Deutsche Bank, UBS, Nomura, etc.) are excluded from the CRSP-Compustat analysis.

## Reference Values

### Table 2 (1960–2012 full sample)

| Item | vs. BD | vs. Banks | vs. Cmpust. |
|------|--------|-----------|-------------|
| Total assets | 0.959 | 0.596 | 0.240 |
| Book debt | 0.960 | 0.602 | 0.280 |
| Book equity | 0.939 | 0.514 | 0.079 |
| Market equity | 0.911 | 0.435 | 0.026 |

### Table 3 (selected correlations)

Panel A: corr(η, E/P) ≈ −0.83, corr(η, book η) ≈ 0.50  
Panel B: corr(η^Δ, market excess return) ≈ 0.78, corr(η^Δ, E/P growth) ≈ −0.75

## Public HKM Data

The published η_t and η^Δ_t series are available for download at:  
https://apps.olin.wustl.edu/faculty/manela/hkm/intermediary-capital-ratio/

Use `intermediary.load_hkm_public_data()` to download and use as a reference.

## License

Academic use for replication purposes.
