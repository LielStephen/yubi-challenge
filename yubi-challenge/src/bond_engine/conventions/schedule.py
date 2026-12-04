from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum

from bond_engine.conventions.business_day import (
    BusinessDayConvention,
    HolidayCalendar,
    add_months_eom,
    adjust_date,
    is_end_of_month,
)


class ScheduleError(ValueError):
    """Invalid schedule dates, frequency, or tenor limit."""


class StubType(StrEnum):
    NONE = "NONE"
    SHORT_FRONT = "SHORT_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_FRONT = "LONG_FRONT"
    LONG_BACK = "LONG_BACK"


@dataclass(frozen=True, slots=True)
class CouponPeriod:
    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date
    is_stub: bool = False


def _forward_dates(
    issue_date: date,
    maturity_date: date,
    step_months: int,
    long_stub: bool,
    eom: bool,
) -> list[date]:
    dates = [issue_date]
    k = 1
    while True:
        nxt = add_months_eom(issue_date, k * step_months, eom)
        if nxt >= maturity_date:
            break
        dates.append(nxt)
        k += 1
    dates.append(maturity_date)

    if long_stub and len(dates) >= 3:
        if dates[-1] < add_months_eom(dates[-2], step_months, eom):
            dates.pop(-2)
    return dates


def _backward_dates(
    issue_date: date,
    maturity_date: date,
    step_months: int,
    long_stub: bool,
    eom: bool,
) -> list[date]:
    rev = [maturity_date]
    k = 1
    while True:
        prev = add_months_eom(maturity_date, -k * step_months, eom)
        if prev <= issue_date:
            break
        rev.append(prev)
        k += 1
    rev.append(issue_date)
    dates = list(reversed(rev))

    if long_stub and len(dates) >= 3:
        if dates[0] > add_months_eom(dates[1], -step_months, eom):
            dates.pop(1)
    return dates


def _build_period(
    u_start: date,
    u_end: date,
    ref_start: date,
    ref_end: date,
    is_stub: bool,
    conv: BusinessDayConvention,
    cal: HolidayCalendar,
    adjust_accrual: bool,
) -> CouponPeriod:
    acc_start = adjust_date(u_start, conv, cal) if adjust_accrual else u_start
    acc_end = adjust_date(u_end, conv, cal) if adjust_accrual else u_end
    return CouponPeriod(
        accrual_start=acc_start,
        accrual_end=acc_end,
        payment_date=adjust_date(u_end, conv, cal),
        ref_start=ref_start,
        ref_end=ref_end,
        is_stub=is_stub,
    )


def generate_schedule(
    issue_date: date,
    maturity_date: date,
    frequency: int,
    convention: BusinessDayConvention | str = BusinessDayConvention.MODIFIED_FOLLOWING,
    stub_type: StubType | str = StubType.SHORT_FRONT,
    end_of_month: bool = True,
    calendar: HolidayCalendar | None = None,
    adjust_accrual: bool = False,
) -> list[CouponPeriod]:
    """Generate coupon periods between issue_date and maturity_date.

    Keeps unadjusted accrual dates for ICMA reference bounds unless adjust_accrual=True,
    while rolling payment_date under the business-day convention.
    """
    if maturity_date <= issue_date:
        raise ScheduleError(f"maturity_date {maturity_date} must exceed issue_date {issue_date}")
    if (maturity_date - issue_date).days > 36600:
        raise ScheduleError(
            f"Schedule span {issue_date} -> {maturity_date} exceeds 100-year limit"
        )
    if frequency not in (1, 2, 4, 12):
        raise ScheduleError(f"Unsupported coupon frequency {frequency}; expected 1, 2, 4, or 12")

    cal = calendar or HolidayCalendar()
    conv = convention if isinstance(convention, BusinessDayConvention) else BusinessDayConvention(convention)
    stub = stub_type if isinstance(stub_type, StubType) else StubType(stub_type)

    step_months = 12 // frequency
    is_back = stub in (StubType.SHORT_BACK, StubType.LONG_BACK)
    eom = end_of_month and is_end_of_month(issue_date if is_back else maturity_date)

    # NOTE: Forward stub anchor is issue_date while backward stub anchor is maturity_date;
    # mixed front-and-back stubs would require an explicit first_coupon_date parameter.
    if is_back:
        dates = _forward_dates(issue_date, maturity_date, step_months, stub == StubType.LONG_BACK, eom)
        periods: list[CouponPeriod] = []
        for idx in range(len(dates) - 1):
            u_start, u_end = dates[idx], dates[idx + 1]
            expected_end = add_months_eom(u_start, step_months, eom)
            periods.append(
                _build_period(
                    u_start,
                    u_end,
                    u_start,
                    expected_end if u_end < expected_end else u_end,
                    u_end != expected_end,
                    conv,
                    cal,
                    adjust_accrual,
                )
            )
        return periods

    dates = _backward_dates(issue_date, maturity_date, step_months, stub == StubType.LONG_FRONT, eom)
    periods = []
    for idx in range(len(dates) - 1):
        u_start, u_end = dates[idx], dates[idx + 1]
        expected_start = add_months_eom(u_end, -step_months, eom)
        periods.append(
            _build_period(
                u_start,
                u_end,
                expected_start if u_start > expected_start else u_start,
                u_end,
                u_start != expected_start,
                conv,
                cal,
                adjust_accrual,
            )
        )
    return periods


def generate_coupon_dates(
    issue_date: date,
    maturity_date: date,
    frequency: int,
    convention: BusinessDayConvention | str = BusinessDayConvention.MODIFIED_FOLLOWING,
    stub_type: StubType | str = StubType.SHORT_FRONT,
    end_of_month: bool = True,
    calendar: HolidayCalendar | None = None,
) -> list[date]:
    """Return sorted unique business-day-adjusted coupon dates."""
    periods = generate_schedule(
        issue_date=issue_date,
        maturity_date=maturity_date,
        frequency=frequency,
        convention=convention,
        stub_type=stub_type,
        end_of_month=end_of_month,
        calendar=calendar,
    )
    return sorted({p.payment_date for p in periods})


def coupon_period_count(
    issue_date: date,
    maturity_date: date,
    frequency: int,
    stub_type: StubType | str = StubType.SHORT_FRONT,
    end_of_month: bool = True,
) -> int:
    """Count coupon periods between issue_date and maturity_date."""
    return len(
        generate_schedule(
            issue_date=issue_date,
            maturity_date=maturity_date,
            frequency=frequency,
            convention=BusinessDayConvention.UNADJUSTED,
            stub_type=stub_type,
            end_of_month=end_of_month,
        )
    )
