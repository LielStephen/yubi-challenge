from __future__ import annotations

from calendar import monthrange
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from enum import StrEnum


class BusinessDayError(ValueError):
    """Raised on invalid calendar inputs or unresolvable holiday runs."""


class BusinessDayConvention(StrEnum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


@dataclass(frozen=True, slots=True)
class HolidayCalendar:
    """Weekend and custom holiday calendar for business-day date rolling."""

    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend_days: frozenset[int] = field(default_factory=lambda: frozenset({5, 6}))

    def __post_init__(self) -> None:
        if len(self.weekend_days) >= 7:
            raise BusinessDayError("weekend_days cannot block all 7 days of the week")
        if any(day < 0 or day > 6 for day in self.weekend_days):
            raise BusinessDayError(f"weekend_days must be in 0..6, got {self.weekend_days}")

    def is_business_day(self, d: date) -> bool:
        if not isinstance(d, date) or isinstance(d, datetime):
            raise BusinessDayError(f"Expected datetime.date, got {type(d).__name__}")
        return d.weekday() not in self.weekend_days and d not in self.holidays


def is_end_of_month(d: date) -> bool:
    return d.day == monthrange(d.year, d.month)[1]


def add_months_eom(d: date, months: int, end_of_month: bool = True) -> date:
    """Shift date by integer months, pinning month-ends when end_of_month is True."""
    total = d.year * 12 + (d.month - 1) + months
    year, m_zero = divmod(total, 12)
    month = m_zero + 1
    last_day = monthrange(year, month)[1]
    day = last_day if (end_of_month and is_end_of_month(d)) else min(d.day, last_day)
    return date(year, month, day)


def _step_to_business_day(d: date, step_days: int, calendar: HolidayCalendar) -> date:
    cur = d
    # Cap search at one leap year so an all-holiday calendar fails fast instead of looping.
    for _ in range(367):
        if calendar.is_business_day(cur):
            return cur
        cur += timedelta(days=step_days)
    raise BusinessDayError(f"No business day found within 366 days from {d}")


def adjust_date(
    d: date,
    convention: BusinessDayConvention | str,
    calendar: HolidayCalendar | None = None,
) -> date:
    """Adjust a calendar date onto a business day under the given convention."""
    if not isinstance(d, date) or isinstance(d, datetime):
        raise BusinessDayError(f"Expected datetime.date, got {type(d).__name__}")
    try:
        conv = (
            convention
            if isinstance(convention, BusinessDayConvention)
            else BusinessDayConvention(convention)
        )
    except ValueError as exc:
        raise BusinessDayError(f"Unsupported business-day convention: {convention!r}") from exc

    cal = calendar or HolidayCalendar()
    if conv == BusinessDayConvention.UNADJUSTED or cal.is_business_day(d):
        return d

    if conv == BusinessDayConvention.FOLLOWING:
        return _step_to_business_day(d, 1, cal)

    if conv == BusinessDayConvention.PRECEDING:
        return _step_to_business_day(d, -1, cal)

    if conv == BusinessDayConvention.MODIFIED_FOLLOWING:
        fwd = _step_to_business_day(d, 1, cal)
        if fwd.month != d.month:
            return _step_to_business_day(d, -1, cal)
        return fwd

    bwd = _step_to_business_day(d, -1, cal)
    if bwd.month != d.month:
        return _step_to_business_day(d, 1, cal)
    return bwd
