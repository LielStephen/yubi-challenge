from __future__ import annotations

from datetime import date
from decimal import Decimal
import pytest

from bond_engine.cashflows import (
    Cashflow,
    CashflowError,
    accrued_interest,
    build_cashflows,
    generate_cashflows,
    remaining_principal,
    total_coupon_amount,
)
from bond_engine.conventions.business_day import BusinessDayConvention, HolidayCalendar
from bond_engine.conventions.day_count import DECIMAL_CTX, DayCountConvention
from bond_engine.conventions.schedule import StubType
from bond_engine.market_data import Bond


@pytest.mark.parametrize(
    "day_count",
    [
        DayCountConvention.ACT_ACT_ICMA,
        DayCountConvention.THIRTY_360,
        DayCountConvention.ACT_365,
        DayCountConvention.ACT_360,
    ],
)
def test_plain_vanilla_coupon_sum_and_maturity_last_cashflow(day_count: DayCountConvention) -> None:
    bond = Bond(
        bond_id="VANILLA-1",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2028, 1, 15),
        coupon_rate=Decimal("0.0750"),
        face_value=Decimal("1000.00"),
        frequency=2,
        day_count=day_count,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    cfs = build_cashflows(bond)
    assert all(isinstance(cf, Cashflow) for cf in cfs)

    # Maturity date is the last cashflow (principal redemption)
    assert cfs[-1].date == bond.maturity_date
    assert cfs[-1].is_coupon is False
    assert cfs[-1].amount == bond.face_value

    coupons = [cf for cf in cfs if cf.is_coupon]
    assert len(coupons) == 8
    total_coupon_amt = sum((cf.amount for cf in coupons), Decimal("0"))
    total_yf = sum((cf.year_fraction for cf in coupons), Decimal("0"))
    expected = DECIMAL_CTX.multiply(
        DECIMAL_CTX.multiply(bond.face_value, bond.coupon_rate),
        total_yf,
    )
    assert abs(total_coupon_amt - expected) < Decimal("1e-24")


def test_settlement_on_coupon_date_gives_zero_accrued() -> None:
    bond = Bond(
        bond_id="CPN-SETTLE",
        issue_date=date(2024, 4, 15),
        maturity_date=date(2029, 4, 15),
        coupon_rate=Decimal("0.0800"),
        face_value=Decimal("100.00"),
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    assert accrued_interest(bond, date(2026, 4, 15)) == Decimal("0")
    assert accrued_interest(bond, date(2026, 10, 15)) == Decimal("0")
    assert accrued_interest(bond, date(2024, 4, 15)) == Decimal("0")


def test_zero_coupon_bond_cashflows_and_accrued() -> None:
    bond = Bond(
        bond_id="ZC-1",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2028, 1, 15),
        coupon_rate=Decimal("0.0000"),
        face_value=Decimal("100.00"),
        frequency=1,
        day_count=DayCountConvention.ACT_365,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    cfs = build_cashflows(bond)
    assert len(cfs) == 1
    assert cfs[0].date == date(2028, 1, 15)
    assert cfs[0].is_coupon is False
    assert cfs[0].amount == Decimal("100.00")
    assert accrued_interest(bond, date(2026, 6, 15)) == Decimal("0")


def test_feb29_issue_holiday_maturity_and_stubs() -> None:
    cal = HolidayCalendar(holidays=frozenset({date(2028, 2, 29)}))
    bond_front = Bond(
        bond_id="LEAP-STUB-FRONT",
        issue_date=date(2024, 2, 29),
        maturity_date=date(2028, 2, 29),
        coupon_rate=Decimal("0.0825"),
        face_value=Decimal("1000.00"),
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        stub_type=StubType.SHORT_FRONT,
    )
    cfs_front = build_cashflows(bond_front, calendar=cal)
    # 2028-02-29 is holiday -> MODIFIED_FOLLOWING stays in Feb if next day is Mar 1, so rolls back to Feb 28
    assert cfs_front[-1].date == date(2028, 2, 28)
    assert cfs_front[-1].is_coupon is False

    bond_back = Bond(
        bond_id="STUB-BACK",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2026, 10, 1),
        coupon_rate=Decimal("0.0700"),
        face_value=Decimal("100.00"),
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        stub_type=StubType.SHORT_BACK,
    )
    cfs_back = build_cashflows(bond_back)
    coupons_back = [c for c in cfs_back if c.is_coupon]
    assert len(coupons_back) == 4
    # Last stub (Jul 15 -> Oct 1 = 78d) is strictly smaller than full regular period (~184d)
    assert coupons_back[-1].accrued_days < coupons_back[0].accrued_days
    assert coupons_back[-1].amount < coupons_back[0].amount

    with pytest.raises(CashflowError, match="must precede maturity_date"):
        accrued_interest(bond_back, bond_back.maturity_date)


def test_total_coupon_amount_and_ex_dividend_exclusion() -> None:
    bond = Bond(
        bond_id="EXDIV-CF",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2027, 1, 15),
        coupon_rate=Decimal("0.0800"),
        face_value=Decimal("100.00"),
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        ex_dividend_days=7,
    )
    # Settle cum-dividend -> 2 remaining coupons (~4.00 each)
    cum_settle = date(2026, 6, 15)
    assert total_coupon_amount(bond, cum_settle) == Decimal("8.00")
    assert remaining_principal(bond, cum_settle) == Decimal("100.00")

    # Settle inside 7-day ex-dividend window before 2026-07-15 -> first coupon excluded
    ex_settle = date(2026, 7, 12)
    ex_cfs = generate_cashflows(bond, ex_settle)
    assert ex_cfs[0].coupon_amount == Decimal("0")
    assert total_coupon_amount(bond, ex_settle) == Decimal("4.00")
