from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Callable

from pydantic import ValidationError
import pytest

from bond_engine.cashflows import CashflowError, accrued_interest, generate_cashflows
from bond_engine.conventions.business_day import BusinessDayConvention, HolidayCalendar
from bond_engine.conventions.day_count import DayCountConvention
from bond_engine.conventions.schedule import ScheduleError, generate_coupon_dates
from bond_engine.market_data import Bond, MarketDataError, load_bonds_csv
from bond_engine.pricing import dirty_price, ytm_from_price


def _base_bond(**overrides: object) -> Bond:
    params: dict[str, object] = {
        "bond_id": "ADV-BASE",
        "issue_date": date(2024, 1, 15),
        "maturity_date": date(2029, 1, 15),
        "coupon_rate": Decimal("0.0750"),
        "face_value": Decimal("100.00"),
        "frequency": 2,
        "day_count": DayCountConvention.ACT_ACT_ICMA,
        "business_day_convention": BusinessDayConvention.MODIFIED_FOLLOWING,
    }
    params.update(overrides)
    return Bond(**params)  # type: ignore[arg-type]


def _case_settlement_eq_maturity() -> None:
    b = _base_bond()
    dirty_price(b, b.maturity_date, Decimal("0.07"))


def _case_settlement_gt_maturity() -> None:
    b = _base_bond()
    accrued_interest(b, date(2030, 1, 15))


def _case_face_zero() -> None:
    _base_bond(face_value=Decimal("0"))


def _case_frequency_zero_bond() -> None:
    _base_bond(frequency=0)


def _case_frequency_zero_schedule() -> None:
    generate_coupon_dates(date(2024, 1, 15), date(2028, 1, 15), frequency=0)


def _case_10000_year_maturity() -> None:
    _base_bond(issue_date=date(1, 1, 1), maturity_date=date(9999, 12, 31))


def _case_10000_year_schedule() -> None:
    generate_coupon_dates(date(1, 1, 1), date(9999, 12, 31), frequency=12)


@pytest.mark.parametrize(
    "case_name,fn,exc_type,msg_pattern",
    [
        ("settlement_eq_maturity", _case_settlement_eq_maturity, CashflowError, "must precede maturity_date"),
        ("settlement_gt_maturity", _case_settlement_gt_maturity, CashflowError, "must precede maturity_date"),
        ("face_zero", _case_face_zero, ValidationError, "greater than 0"),
        ("frequency_zero_bond", _case_frequency_zero_bond, ValidationError, r"frequency must be in \{1, 2, 4, 12\}"),
        ("frequency_zero_schedule", _case_frequency_zero_schedule, ScheduleError, "Unsupported coupon frequency 0"),
        ("ten_thousand_year_bond", _case_10000_year_maturity, ValidationError, "exceeds maximum supported tenor of 100 years"),
        ("ten_thousand_year_schedule", _case_10000_year_schedule, ScheduleError, "exceeds 100-year limit"),
    ],
)
def test_adversarial_failure_modes(
    case_name: str,
    fn: Callable[[], object],
    exc_type: type[Exception],
    msg_pattern: str,
) -> None:
    with pytest.raises(exc_type, match=msg_pattern):
        fn()


@pytest.mark.parametrize(
    "case_name,bond_kwargs,settlement,ytm",
    [
        (
            "zero_coupon_negative_yield",
            {"coupon_rate": Decimal("0"), "frequency": 2, "day_count": DayCountConvention.ACT_365},
            date(2026, 6, 15),
            Decimal("-0.0150"),
        ),
        (
            "feb29_leap_settlement",
            {"issue_date": date(2024, 1, 15), "maturity_date": date(2028, 12, 31)},
            date(2024, 2, 29),
            Decimal("0.0725"),
        ),
        (
            "dec31_maturity_monthly_freq12",
            {"issue_date": date(2025, 1, 31), "maturity_date": date(2027, 12, 31), "frequency": 12},
            date(2026, 10, 2),  # Gandhi Jayanti holiday settlement
            Decimal("0.0680"),
        ),
    ],
)
def test_adversarial_valid_boundary_cases(
    case_name: str,
    bond_kwargs: dict[str, object],
    settlement: date,
    ytm: Decimal,
) -> None:
    cal = HolidayCalendar(holidays=frozenset({date(2026, 10, 2)}))
    bond = _base_bond(**bond_kwargs)
    dp = dirty_price(bond, settlement, ytm, calendar=cal)
    ai = accrued_interest(bond, settlement, calendar=cal)
    cp = dp - ai
    recovered = ytm_from_price(bond, settlement, cp, calendar=cal)
    assert abs(recovered - ytm) <= Decimal("1e-10")
    if bond.coupon_rate == Decimal("0"):
        assert ai == Decimal("0")
        assert dp > bond.face_value


@pytest.mark.parametrize(
    "csv_row,expected_pattern",
    [
        (
            "B1,Issuer,2024-01-15,2028-01-15,0.07,100.00,2,ACT/ACT_ICMA,MODIFIED_FOLLOWING,SHORT_FRONT,true,NaN\n",
            r"Row 2, column 'market_yield': value must be finite",
        ),
        (
            "B1,Issuer,2024-01-15,2028-01-15,0.07,100.00,2,ACT/ACT_ICMA,MODIFIED_FOLLOWING,SHORT_FRONT,true,inf\n",
            r"Row 2, column 'market_yield': value must be finite",
        ),
        (
            "B1,Issuer,2024-01-15,2028-01-15,,100.00,2,ACT/ACT_ICMA,MODIFIED_FOLLOWING,SHORT_FRONT,true,0.07\n",
            r"Row 2, column 'coupon_rate': missing or empty value",
        ),
        (
            "B1,Issuer,2024-01-15,2028-01-15,0.07,0,2,ACT/ACT_ICMA,MODIFIED_FOLLOWING,SHORT_FRONT,true,0.07\n",
            r"Row 2, column 'face_value': Input should be greater than 0",
        ),
    ],
)
def test_adversarial_csv_nan_inf_empty_and_zero_face(
    tmp_path: Path,
    csv_row: str,
    expected_pattern: str,
) -> None:
    header = (
        "bond_id,issuer,issue_date,maturity_date,coupon_rate,face_value,"
        "frequency,day_count,business_day_convention,stub_type,end_of_month,market_yield\n"
    )
    p = tmp_path / "adv.csv"
    p.write_text(header + csv_row, encoding="utf-8")
    with pytest.raises(MarketDataError, match=expected_pattern):
        load_bonds_csv(p)
