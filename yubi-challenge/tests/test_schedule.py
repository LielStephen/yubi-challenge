from __future__ import annotations

from datetime import date, timedelta
import pytest

from bond_engine.conventions.business_day import (
    BusinessDayConvention,
    BusinessDayError,
    HolidayCalendar,
    adjust_date,
)
from bond_engine.conventions.schedule import (
    ScheduleError,
    StubType,
    coupon_period_count,
    generate_coupon_dates,
    generate_schedule,
)


@pytest.mark.parametrize("frequency", [1, 2, 4, 12])
def test_schedule_no_duplicates_and_strictly_increasing(frequency: int) -> None:
    cal = HolidayCalendar(
        holidays=frozenset({date(2026, 1, 26), date(2026, 8, 15), date(2026, 10, 2)})
    )
    dates = generate_coupon_dates(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2028, 1, 15),
        frequency=frequency,
        convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        calendar=cal,
    )
    assert len(dates) == 4 * frequency
    assert len(set(dates)) == len(dates)
    assert all(dates[i] < dates[i + 1] for i in range(len(dates) - 1))
    assert all(cal.is_business_day(d) for d in dates)


def test_business_day_conventions_and_holiday_maturity() -> None:
    # 2026-01-31 is Saturday; FOLLOWING -> Feb 2, MODIFIED_FOLLOWING -> Jan 30
    cal = HolidayCalendar(holidays=frozenset({date(2026, 10, 2)}))
    sat = date(2026, 1, 31)
    assert adjust_date(sat, BusinessDayConvention.UNADJUSTED, cal) == sat
    assert adjust_date(sat, BusinessDayConvention.FOLLOWING, cal) == date(2026, 2, 2)
    assert adjust_date(sat, BusinessDayConvention.MODIFIED_FOLLOWING, cal) == date(2026, 1, 30)
    assert adjust_date(sat, BusinessDayConvention.PRECEDING, cal) == date(2026, 1, 30)

    # Bond maturing on Gandhi Jayanti Friday 2026-10-02 rolls over weekend to 2026-10-05
    dates = generate_coupon_dates(
        issue_date=date(2024, 10, 2),
        maturity_date=date(2026, 10, 2),
        frequency=2,
        convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        calendar=cal,
    )
    assert dates[-1] == date(2026, 10, 5)


def test_feb_29_leap_issue_date_eom_preservation() -> None:
    # Feb 29, 2024 -> Feb 28, 2025 -> Feb 28, 2026 -> Feb 28, 2027 -> Feb 29, 2028
    dates = generate_coupon_dates(
        issue_date=date(2024, 2, 29),
        maturity_date=date(2028, 2, 29),
        frequency=1,
        convention=BusinessDayConvention.UNADJUSTED,
        end_of_month=True,
    )
    assert dates == [
        date(2025, 2, 28),
        date(2026, 2, 28),
        date(2027, 2, 28),
        date(2028, 2, 29),
    ]


def test_first_and_last_stub_periods() -> None:
    first_stub = generate_schedule(
        date(2025, 8, 1),
        date(2027, 6, 15),
        frequency=2,
        convention=BusinessDayConvention.UNADJUSTED,
        stub_type=StubType.SHORT_FRONT,
    )
    assert first_stub[0].is_stub is True
    assert first_stub[0].accrual_start == date(2025, 8, 1)
    assert first_stub[0].accrual_end == date(2025, 12, 15)
    assert first_stub[-1].is_stub is False

    last_stub = generate_schedule(
        date(2025, 1, 15),
        date(2026, 10, 1),
        frequency=2,
        convention=BusinessDayConvention.UNADJUSTED,
        stub_type=StubType.SHORT_BACK,
    )
    assert last_stub[0].is_stub is False
    assert last_stub[-1].is_stub is True
    assert last_stub[-1].accrual_start == date(2026, 7, 15)
    assert last_stub[-1].accrual_end == date(2026, 10, 1)


def test_schedule_and_business_day_errors() -> None:
    with pytest.raises(ScheduleError, match="must exceed issue_date"):
        generate_coupon_dates(date(2026, 1, 1), date(2026, 1, 1), frequency=2)

    with pytest.raises(ScheduleError, match="Unsupported coupon frequency"):
        generate_coupon_dates(date(2025, 1, 1), date(2027, 1, 1), frequency=3)

    with pytest.raises(BusinessDayError, match="Unsupported business-day convention"):
        adjust_date(date(2026, 1, 1), "INVALID")

    dense_holidays = HolidayCalendar(
        holidays=frozenset(date(2026, 1, 1) + timedelta(days=i) for i in range(400))
    )
    with pytest.raises(BusinessDayError, match="No business day found"):
        adjust_date(date(2026, 1, 2), BusinessDayConvention.FOLLOWING, dense_holidays)


def test_custom_weekend_calendar_and_invalid_weekend_days() -> None:
    # Fri/Sat weekend (4, 5): 2026-06-19 (Friday) rolls forward to Sunday 2026-06-21
    fri_sat_cal = HolidayCalendar(weekend_days=frozenset({4, 5}))
    assert adjust_date(date(2026, 6, 19), BusinessDayConvention.FOLLOWING, fri_sat_cal) == date(2026, 6, 21)

    with pytest.raises(BusinessDayError, match="cannot block all 7 days"):
        HolidayCalendar(weekend_days=frozenset(range(7)))

    with pytest.raises(BusinessDayError, match="must be in 0..6"):
        HolidayCalendar(weekend_days=frozenset({7}))


def test_long_stubs_and_coupon_period_count() -> None:
    # 2025-08-01 -> 2027-06-15 semi-annual: SHORT_FRONT has 4 periods, LONG_FRONT merges to 3
    assert coupon_period_count(date(2025, 8, 1), date(2027, 6, 15), 2, StubType.SHORT_FRONT) == 4
    assert coupon_period_count(date(2025, 8, 1), date(2027, 6, 15), 2, StubType.LONG_FRONT) == 3

    # 2025-01-15 -> 2026-10-01 semi-annual: SHORT_BACK has 4 periods, LONG_BACK merges to 3
    assert coupon_period_count(date(2025, 1, 15), date(2026, 10, 1), 2, StubType.SHORT_BACK) == 4
    assert coupon_period_count(date(2025, 1, 15), date(2026, 10, 1), 2, StubType.LONG_BACK) == 3
