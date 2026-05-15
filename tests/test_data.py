"""Unit tests for hkm data modules.

Tests are designed to run without a live WRDS connection (no @pytest.mark.wrds).
WRDS-dependent tests are marked with @pytest.mark.wrds.
Network-dependent tests (FRED, Shiller) are marked with @pytest.mark.network.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from hkm.data.dealers import (
    DEALER_MAPPING,
    get_active_dealers,
    get_us_gvkeys,
    get_us_permnos,
    _parse_date,
)
from hkm.data.crsp import _build_sic_filter
from hkm.data.compustat import _add_derived_columns, _build_sic_sql
from hkm.utils import quarter_end, to_quarterly, log_change, align_to_quarter_end


# ---------------------------------------------------------------------------
# Tests: dealers.py
# ---------------------------------------------------------------------------


class TestDealerMapping:
    """Tests for the DEALER_MAPPING list and filtering functions."""

    def test_mapping_is_nonempty(self):
        """DEALER_MAPPING must have at least 20 entries."""
        assert len(DEALER_MAPPING) >= 20

    def test_required_fields_present(self):
        """Every entry must have all required fields."""
        required = {
            "dealer_name", "holding_company", "gvkey", "permno",
            "start_date", "end_date", "is_us_based", "source",
        }
        for entry in DEALER_MAPPING:
            missing = required - set(entry.keys())
            assert not missing, f"Entry {entry['dealer_name']} missing fields: {missing}"

    def test_us_based_have_start_dates(self):
        """US-based entries must all have a start_date."""
        for entry in DEALER_MAPPING:
            if entry["is_us_based"]:
                assert entry["start_date"] is not None, (
                    f"{entry['dealer_name']} has no start_date"
                )

    def test_gvkeys_are_zero_padded(self):
        """Non-None gvkeys must be 6-character zero-padded strings."""
        for entry in DEALER_MAPPING:
            gvkey = entry["gvkey"]
            if gvkey is not None:
                assert len(gvkey) == 6, (
                    f"{entry['dealer_name']} gvkey '{gvkey}' is not 6 chars"
                )
                assert gvkey.isdigit(), (
                    f"{entry['dealer_name']} gvkey '{gvkey}' is not all digits"
                )

    def test_known_us_firms_present(self):
        """Goldman Sachs, Morgan Stanley, and JPMorgan must be in the mapping."""
        holding_companies = {e["holding_company"] for e in DEALER_MAPPING}
        assert any("Goldman Sachs" in hc for hc in holding_companies), (
            "Goldman Sachs not found in DEALER_MAPPING"
        )
        assert any("Morgan Stanley" in hc for hc in holding_companies), (
            "Morgan Stanley not found in DEALER_MAPPING"
        )
        assert any("JPMorgan" in hc for hc in holding_companies), (
            "JPMorgan Chase not found in DEALER_MAPPING"
        )

    def test_foreign_dealers_not_us_based(self):
        """Barclays, Deutsche Bank, UBS must have is_us_based=False."""
        foreign_names = {"Barclays", "Deutsche Bank", "UBS"}
        for entry in DEALER_MAPPING:
            hc = entry["holding_company"]
            if any(fn in hc for fn in foreign_names):
                assert not entry["is_us_based"], (
                    f"{hc} should have is_us_based=False"
                )

    def test_get_us_gvkeys_returns_sorted_list(self):
        """get_us_gvkeys() should return a sorted list of strings."""
        gvkeys = get_us_gvkeys()
        assert isinstance(gvkeys, list)
        assert all(isinstance(g, str) for g in gvkeys)
        assert gvkeys == sorted(gvkeys)

    def test_get_us_permnos_returns_sorted_list(self):
        """get_us_permnos() should return a sorted list of ints."""
        permnos = get_us_permnos()
        assert isinstance(permnos, list)
        assert all(isinstance(p, int) for p in permnos)
        assert permnos == sorted(permnos)

    def test_get_us_gvkeys_all_us_based(self):
        """All gvkeys returned by get_us_gvkeys() must be from US-based firms."""
        gvkeys = set(get_us_gvkeys())
        for entry in DEALER_MAPPING:
            if not entry["is_us_based"] and entry["gvkey"] is not None:
                assert entry["gvkey"] not in gvkeys, (
                    f"Foreign firm {entry['holding_company']} gvkey in get_us_gvkeys()"
                )

    def test_get_active_dealers_date_filtering(self):
        """get_active_dealers() should respect start and end dates."""
        # Bear Stearns ended 2008-10-01; should not be active in 2009
        active_2009 = get_active_dealers(pd.Timestamp("2009-01-01"), us_only=True)
        bear_2009 = [e for e in active_2009 if "Bear Stearns" in e["holding_company"]]
        assert len(bear_2009) == 0, "Bear Stearns should not be active in 2009"

        # Goldman Sachs should be active in 2000
        active_2000 = get_active_dealers(pd.Timestamp("2000-06-30"), us_only=True)
        gs_2000 = [e for e in active_2000 if "Goldman Sachs" in e["holding_company"]]
        assert len(gs_2000) >= 1, "Goldman Sachs should be active in 2000"

    def test_get_active_dealers_us_only_filter(self):
        """us_only=False should return more dealers than us_only=True."""
        date = pd.Timestamp("2005-06-30")
        all_active = get_active_dealers(date, us_only=False)
        us_active = get_active_dealers(date, us_only=True)
        assert len(all_active) >= len(us_active)

    def test_get_active_dealers_returns_us_only(self):
        """us_only=True should return only is_us_based=True entries."""
        date = pd.Timestamp("2005-06-30")
        active = get_active_dealers(date, us_only=True)
        for entry in active:
            assert entry["is_us_based"], (
                f"{entry['holding_company']} returned by us_only=True but not US-based"
            )

    def test_parse_date_valid(self):
        """_parse_date() should parse YYYY-MM-DD strings correctly."""
        from datetime import date
        result = _parse_date("2008-09-22")
        assert result == date(2008, 9, 22)


# ---------------------------------------------------------------------------
# Tests: crsp.py helpers
# ---------------------------------------------------------------------------


class TestCrspHelpers:
    """Tests for CRSP module helper functions (no WRDS required)."""

    def test_sic_filter_none(self):
        """No filter should return empty string."""
        assert _build_sic_filter(None) == ""

    def test_sic_filter_exact_codes(self):
        """Exact 4-digit SIC codes should generate IN clause."""
        result = _build_sic_filter(["6211", "6221"])
        assert "6211" in result
        assert "6221" in result
        assert "IN" in result

    def test_sic_filter_prefix(self):
        """Short SIC codes should generate LEFT() clause."""
        result = _build_sic_filter(["602"])
        assert "LEFT" in result
        assert "602" in result

    def test_sic_filter_mixed(self):
        """Mixed exact + prefix codes should generate combined clause."""
        result = _build_sic_filter(["6211", "602"])
        assert "6211" in result
        assert "602" in result


# ---------------------------------------------------------------------------
# Tests: compustat.py helpers
# ---------------------------------------------------------------------------


class TestCompustatHelpers:
    """Tests for Compustat module helper functions."""

    def test_add_derived_columns(self):
        """_add_derived_columns() should add book_debt, book_equity, total_assets."""
        df = pd.DataFrame({"gvkey": ["001234"], "datadate": [pd.Timestamp("2020-12-31")],
                           "atq": [100.0], "ceqq": [20.0]})
        result = _add_derived_columns(df)
        assert "book_debt" in result.columns
        assert "book_equity" in result.columns
        assert "total_assets" in result.columns
        assert result["book_debt"].iloc[0] == 80.0
        assert result["book_equity"].iloc[0] == 20.0
        assert result["total_assets"].iloc[0] == 100.0

    def test_add_derived_columns_negative_equity(self):
        """Book debt should be positive even when ceqq > atq (distress)."""
        df = pd.DataFrame({"gvkey": ["001234"], "datadate": [pd.Timestamp("2008-09-30")],
                           "atq": [100.0], "ceqq": [-5.0]})
        result = _add_derived_columns(df)
        assert result["book_debt"].iloc[0] == 105.0

    def test_build_sic_sql_bd(self):
        """'bd' filter should produce IN ('6211', '6221') clause."""
        result = _build_sic_sql("bd")
        assert "6211" in result
        assert "6221" in result

    def test_build_sic_sql_banks(self):
        """'banks' filter should produce BETWEEN '6020' AND '6099' clause."""
        result = _build_sic_sql("banks")
        assert "6020" in result
        assert "6099" in result
        assert "BETWEEN" in result

    def test_build_sic_sql_all(self):
        """'all' filter should produce no SQL fragment."""
        result = _build_sic_sql("all")
        assert result == ""

    def test_build_sic_sql_invalid(self):
        """Invalid sic_filter should raise ValueError."""
        with pytest.raises(ValueError, match="sic_filter"):
            _build_sic_sql("invalid_group")


# ---------------------------------------------------------------------------
# Tests: utils.py
# ---------------------------------------------------------------------------


class TestUtils:
    """Tests for utility functions."""

    def test_quarter_end_q1(self):
        """February date should snap to March 31."""
        result = quarter_end(pd.Timestamp("2020-02-15"))
        assert result == pd.Timestamp("2020-03-31")

    def test_quarter_end_q2(self):
        """April date should snap to June 30."""
        result = quarter_end(pd.Timestamp("2020-04-01"))
        assert result == pd.Timestamp("2020-06-30")

    def test_quarter_end_q3(self):
        """July date should snap to September 30."""
        result = quarter_end(pd.Timestamp("2020-07-15"))
        assert result == pd.Timestamp("2020-09-30")

    def test_quarter_end_q4(self):
        """October date should snap to December 31."""
        result = quarter_end(pd.Timestamp("2020-10-01"))
        assert result == pd.Timestamp("2020-12-31")

    def test_quarter_end_already_at_end(self):
        """Quarter-end date should remain unchanged."""
        result = quarter_end(pd.Timestamp("2020-12-31"))
        assert result == pd.Timestamp("2020-12-31")

    def test_to_quarterly_monthly_series(self):
        """Monthly series should be converted to quarterly (last month of quarter)."""
        idx = pd.date_range("2020-01-31", periods=12, freq="ME")
        s = pd.Series(range(12), index=idx)
        q = to_quarterly(s)
        # Should have 4 quarters
        assert len(q) == 4
        # Last month of Q1 is March (index 2, value=2)
        q1_date = pd.Timestamp("2020-03-31")
        assert q.index[0] == q1_date
        assert q.iloc[0] == 2  # March = index 2

    def test_to_quarterly_invalid_method(self):
        """Non-'last' method should raise ValueError."""
        s = pd.Series([1, 2, 3], index=pd.date_range("2020-01-01", periods=3, freq="ME"))
        with pytest.raises(ValueError, match="method"):
            to_quarterly(s, method="mean")

    def test_log_change_simple(self):
        """Log-change of geometric series should equal constant."""
        s = pd.Series([1.0, 2.0, 4.0, 8.0])
        result = log_change(s)
        assert math.isnan(result.iloc[0])
        assert abs(result.iloc[1] - math.log(2)) < 1e-10
        assert abs(result.iloc[2] - math.log(2)) < 1e-10
        assert abs(result.iloc[3] - math.log(2)) < 1e-10

    def test_log_change_zero_returns_nan(self):
        """Zero values should produce NaN in log-change."""
        s = pd.Series([1.0, 0.0, 2.0])
        result = log_change(s)
        assert math.isnan(result.iloc[1])

    def test_log_change_first_element_nan(self):
        """First element of log-change should always be NaN."""
        s = pd.Series([1.0, 2.0, 3.0])
        result = log_change(s)
        assert math.isnan(result.iloc[0])

    def test_align_to_quarter_end(self):
        """align_to_quarter_end should map all dates to quarter-ends."""
        df = pd.DataFrame({
            "date": pd.to_datetime(["2020-01-15", "2020-04-30", "2020-07-01"]),
            "value": [1, 2, 3],
        })
        result = align_to_quarter_end(df)
        expected_dates = pd.to_datetime(["2020-03-31", "2020-06-30", "2020-09-30"])
        for actual, expected in zip(result["date"], expected_dates):
            assert actual == expected

    def test_align_to_quarter_end_custom_col(self):
        """align_to_quarter_end should work with a custom date column name."""
        df = pd.DataFrame({
            "period": pd.to_datetime(["2020-02-28"]),
            "value": [1],
        })
        result = align_to_quarter_end(df, date_col="period")
        assert result["period"].iloc[0] == pd.Timestamp("2020-03-31")


# ---------------------------------------------------------------------------
# Tests: intermediary.py helpers (no WRDS)
# ---------------------------------------------------------------------------


class TestIntermediaryHelpers:
    """Tests for intermediary module logic (no WRDS required)."""

    def test_build_capital_factor_ar1_coefficient(self):
        """AR(1) factor construction should produce residuals near zero mean."""
        from hkm.data.intermediary import build_capital_factor

        np.random.seed(42)
        # Simulate AR(1) with rho=0.94
        n = 172
        eta = np.zeros(n)
        eta[0] = 0.08
        for t in range(1, n):
            eta[t] = 0.005 + 0.94 * eta[t - 1] + np.random.normal(0, 0.005)
        eta = np.clip(eta, 0.01, 0.99)

        idx = pd.date_range("1970-03-31", periods=n, freq="QE")
        eta_series = pd.Series(eta, index=idx)

        eta_delta = build_capital_factor(eta_series)
        # First value should be NaN
        assert math.isnan(eta_delta.iloc[0])
        # Non-NaN values should exist
        assert eta_delta.dropna().shape[0] == n - 1
        # Residuals should be approximately mean-zero
        assert abs(eta_delta.dropna().mean()) < 0.05

    def test_build_capital_factor_requires_minimum_obs(self):
        """Should raise ValueError with fewer than 4 observations."""
        from hkm.data.intermediary import build_capital_factor

        short_series = pd.Series([0.08, 0.09], index=pd.date_range("2020-03-31", periods=2, freq="QE"))
        with pytest.raises(ValueError, match="at least 4"):
            build_capital_factor(short_series)

    def test_capital_factor_scaled_by_lagged_eta(self):
        """η^Δ = residual / η_{t-1}; check that magnitude is reasonable."""
        from hkm.data.intermediary import build_capital_factor

        np.random.seed(0)
        n = 50
        eta = 0.08 + 0.02 * np.random.randn(n)
        eta = np.clip(eta, 0.02, 0.99)
        idx = pd.date_range("2000-03-31", periods=n, freq="QE")
        s = pd.Series(eta, index=idx)

        delta = build_capital_factor(s)
        # All non-NaN values should be finite
        assert np.all(np.isfinite(delta.dropna().values))

    def test_data_not_available_error_is_exception(self):
        """DataNotAvailableError should be a subclass of Exception."""
        from hkm.data.intermediary import DataNotAvailableError
        assert issubclass(DataNotAvailableError, Exception)

    def test_load_aem_series_csv_path(self, tmp_path):
        """load_aem_series() with CSV path should load from disk."""
        from hkm.data.intermediary import load_aem_series

        csv_path = tmp_path / "aem.csv"
        df = pd.DataFrame({
            "date": pd.date_range("2000-03-31", periods=10, freq="QE"),
            "aem_leverage": [15.0 + i * 0.5 for i in range(10)],
            "aem_capital": [1 / (15.0 + i * 0.5) for i in range(10)],
            "aem_levfac": [0.1 + i * 0.01 for i in range(10)],
        })
        df.to_csv(csv_path, index=False)

        result = load_aem_series(source=str(csv_path))
        assert len(result) == 10
        assert "aem_leverage" in result.columns
        assert "aem_capital" in result.columns

    def test_load_aem_series_missing_csv(self, tmp_path):
        """load_aem_series() with nonexistent CSV should raise FileNotFoundError."""
        from hkm.data.intermediary import load_aem_series

        with pytest.raises(FileNotFoundError):
            load_aem_series(source=str(tmp_path / "nonexistent.csv"))

    def test_load_aem_series_csv_missing_columns(self, tmp_path):
        """CSV missing required columns should raise ValueError."""
        from hkm.data.intermediary import load_aem_series

        csv_path = tmp_path / "bad_aem.csv"
        pd.DataFrame({"date": ["2020-03-31"], "leverage": [15.0]}).to_csv(
            csv_path, index=False
        )
        with pytest.raises(ValueError, match="columns"):
            load_aem_series(source=str(csv_path))
