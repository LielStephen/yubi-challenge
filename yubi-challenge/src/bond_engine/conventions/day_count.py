from __future__ import annotations

from abc import ABC, abstractmethod
from calendar import isleap, monthrange
from datetime import date, datetime
from decimal import ROUND_HALF_EVEN, Context, Decimal
from enum import StrEnum

# Day-count fractions and accrued interest use 34-digit decimal128 arithmetic (ROUND_HALF_EVEN)
# to avoid binary IEEE 754 representation drift on 1/360, 1/365, and ICMA period ratios.
DECIMAL_CTX = Context(prec=34, rounding=ROUND_HALF_EVEN)
ZERO = Decimal("0")
ONE = Decimal("1")


class DayCountError(ValueError):
    """Raised when date inputs, reference bounds, or convention parameters are invalid."""


class DayCountConvention(StrEnum):
    ACT_ACT_ICMA = "ACT/ACT_ICMA"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    THIRTY_360 = "30/360"
    THIRTY_E_360 = "30E/360"
    ACT_365 = "ACT/365"
    ACT_360 = "ACT/360"


def _add_months_raw(anchor: date, months: int, eom_preserve: bool = True) -> date:
    total_months = (anchor.year * 12 + (anchor.month - 1)) + months
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    last_day = monthrange(year, month)[1]
    if eom_preserve and anchor.day == monthrange(anchor.year, anchor.month)[1]:
        day = last_day
    else:
        day = min(anchor.day, last_day)
    return date(year, month, day)


class DayCountBase(ABC):
    """Abstract base class for market day-count conventions."""

    convention: DayCountConvention

    @staticmethod
    def _validate_dates(start: date | None, end: date | None) -> tuple[date, date]:
        if start is None or end is None:
            raise DayCountError("start and end dates must be non-null")
        if not isinstance(start, date) or isinstance(start, datetime):
            raise DayCountError(f"start must be datetime.date, got {type(start).__name__}")
        if not isinstance(end, date) or isinstance(end, datetime):
            raise DayCountError(f"end must be datetime.date, got {type(end).__name__}")
        if end < start:
            raise DayCountError(f"end date {end} precedes start date {start}")
        return start, end

    def day_count(self, start: date, end: date) -> int:
        """Return actual calendar days elapsed in [start, end]."""
        s, e = self._validate_dates(start, end)
        return (e - s).days

    @abstractmethod
    def year_fraction(
        self,
        start: date,
        end: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int = 2,
        eom_preserve: bool = True,
    ) -> Decimal:
        """Compute exact year fraction in [0, +inf) as Decimal."""


class Act360(DayCountBase):
    """ACT/360 money-market day-count convention.

    Reference: ISDA 2006 Definitions, Section 4.16(e).
    Formula:
        alpha = (d2 - d1).days / 360
    """

    convention = DayCountConvention.ACT_360

    def year_fraction(
        self,
        start: date,
        end: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int = 2,
        eom_preserve: bool = True,
    ) -> Decimal:
        s, e = self._validate_dates(start, end)
        if s == e:
            return ZERO
        return DECIMAL_CTX.divide(Decimal((e - s).days), Decimal(360))


class Act365Fixed(DayCountBase):
    """ACT/365 (Fixed) day-count convention.

    Reference: ISDA 2006 Definitions, Section 4.16(d).
    Formula:
        alpha = (d2 - d1).days / 365
    """

    convention = DayCountConvention.ACT_365

    def year_fraction(
        self,
        start: date,
        end: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int = 2,
        eom_preserve: bool = True,
    ) -> Decimal:
        s, e = self._validate_dates(start, end)
        if s == e:
            return ZERO
        return DECIMAL_CTX.divide(Decimal((e - s).days), Decimal(365))


class Thirty360US(DayCountBase):
    """30/360 (US, Bond Basis) day-count convention.

    Reference: ISDA 2006 Definitions, Section 4.16(f).
    Formula:
        D1' = 30 if D1 == 31 else D1
        D2' = 30 if (D2 == 31 and D1' >= 30) else D2
        alpha = (360 * (Y2 - Y1) + 30 * (M2 - M1) + (D2' - D1')) / 360
    """

    convention = DayCountConvention.THIRTY_360

    def year_fraction(
        self,
        start: date,
        end: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int = 2,
        eom_preserve: bool = True,
    ) -> Decimal:
        s, e = self._validate_dates(start, end)
        if s == e:
            return ZERO
        d1, m1, y1 = s.day, s.month, s.year
        d2, m2, y2 = e.day, e.month, e.year
        # NOTE: Follows ISDA 4.16(f) / QuantLib BondBasis without SIA Feb-EOM clamping.
        if d1 == 31:
            d1 = 30
        if d2 == 31 and d1 >= 30:
            d2 = 30
        num = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
        return DECIMAL_CTX.divide(Decimal(num), Decimal(360))


class ThirtyE360(DayCountBase):
    """30E/360 (Eurobond Basis) day-count convention.

    Reference: ISDA 2006 Definitions, Section 4.16(g).
    Formula:
        D1' = min(D1, 30), D2' = min(D2, 30)
        alpha = (360 * (Y2 - Y1) + 30 * (M2 - M1) + (D2' - D1')) / 360
    """

    convention = DayCountConvention.THIRTY_E_360

    def year_fraction(
        self,
        start: date,
        end: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int = 2,
        eom_preserve: bool = True,
    ) -> Decimal:
        s, e = self._validate_dates(start, end)
        if s == e:
            return ZERO
        d1, m1, y1 = min(s.day, 30), s.month, s.year
        d2, m2, y2 = min(e.day, 30), e.month, e.year
        num = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
        return DECIMAL_CTX.divide(Decimal(num), Decimal(360))


class ActActISDA(DayCountBase):
    """ACT/ACT (ISDA) calendar-year split convention.

    Reference: ISDA 2006 Definitions, Section 4.16(b).
    Formula:
        alpha = sum_{y in [Y1..Y2]} days_in_year_y(d1, d2) / (366 if isleap(y) else 365)
    """

    convention = DayCountConvention.ACT_ACT_ISDA

    def year_fraction(
        self,
        start: date,
        end: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int = 2,
        eom_preserve: bool = True,
    ) -> Decimal:
        s, e = self._validate_dates(start, end)
        if s == e:
            return ZERO
        if s.year == e.year:
            denom = Decimal(366 if isleap(s.year) else 365)
            return DECIMAL_CTX.divide(Decimal((e - s).days), denom)
        total = ZERO
        for yr in range(s.year, e.year + 1):
            y_start = s if yr == s.year else date(yr, 1, 1)
            y_end = e if yr == e.year else date(yr + 1, 1, 1)
            if y_end > y_start:
                days_y = Decimal((y_end - y_start).days)
                denom_y = Decimal(366 if isleap(yr) else 365)
                total = DECIMAL_CTX.add(total, DECIMAL_CTX.divide(days_y, denom_y))
        return total


class ActActICMA(DayCountBase):
    """ACT/ACT (ICMA / ISMA) period-splitting convention.

    Reference: ICMA Rule 251; ISDA 2006 Definitions, Section 4.16(c).
    Formula:
        For an interval [d1, d2] partitioned across notional quasi-coupon periods (r_i, r_{i+1})
        of length 12/f months anchored at reference bounds (ref_start, ref_end):
            alpha = sum_i days(max(d1, r_i), min(d2, r_{i+1})) / (f * days(r_i, r_{i+1}))
        Each quasi-coupon denominator uses the actual calendar days in (r_i, r_{i+1}), so periods
        spanning Feb 29 in a leap year naturally reflect the extra leap day.
    """

    convention = DayCountConvention.ACT_ACT_ICMA

    @staticmethod
    def _quasi_periods(
        start: date,
        end: date,
        frequency: int,
        anchor: date,
        eom_preserve: bool,
    ) -> list[tuple[date, date]]:
        step_months = 12 // frequency
        periods: list[tuple[date, date]] = []
        if anchor >= end:
            cur_end = anchor
            k = 1
            while True:
                cur_start = _add_months_raw(anchor, -k * step_months, eom_preserve)
                if cur_start < end and cur_end > start:
                    periods.append((cur_start, cur_end))
                if cur_start <= start:
                    break
                cur_end = cur_start
                k += 1
            periods.reverse()
            return periods

        cur_start = anchor
        k = 1
        while cur_start < end:
            cur_end = _add_months_raw(anchor, k * step_months, eom_preserve)
            if cur_end > start:
                periods.append((cur_start, cur_end))
            cur_start = cur_end
            k += 1
        return periods

    def year_fraction(
        self,
        start: date,
        end: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int = 2,
        eom_preserve: bool = True,
    ) -> Decimal:
        s, e = self._validate_dates(start, end)
        if s == e:
            return ZERO

        eff_freq = 1 if frequency == 0 else frequency
        if eff_freq not in (1, 2, 4, 12):
            raise DayCountError(
                f"ACT/ACT_ICMA requires frequency in {{0, 1, 2, 4, 12}}, got {frequency}"
            )

        if ref_start is not None or ref_end is not None:
            if ref_start is None or ref_end is None:
                raise DayCountError("Provide both ref_start and ref_end or neither")
            self._validate_dates(ref_start, ref_end)
            if ref_end == ref_start:
                raise DayCountError(f"ref_end {ref_end} must exceed ref_start {ref_start}")
            if ref_start <= s and e <= ref_end:
                denom = Decimal(eff_freq * (ref_end - ref_start).days)
                return DECIMAL_CTX.divide(Decimal((e - s).days), denom)
            anchor = ref_end if e <= ref_end else ref_start
        else:
            anchor = e

        # NOTE: ICMA period-splitting steps uniformly from anchor; revisit for exotic schedules.
        quasi = self._quasi_periods(s, e, eff_freq, anchor, eom_preserve)
        total = ZERO
        for q_start, q_end in quasi:
            sub_start = max(s, q_start)
            sub_end = min(e, q_end)
            if sub_end > sub_start:
                sub_days = Decimal((sub_end - sub_start).days)
                denom = Decimal(eff_freq * (q_end - q_start).days)
                total = DECIMAL_CTX.add(total, DECIMAL_CTX.divide(sub_days, denom))
        return total


Act365 = Act365Fixed

_CALCULATORS: dict[DayCountConvention, DayCountBase] = {
    DayCountConvention.ACT_360: Act360(),
    DayCountConvention.ACT_365: Act365Fixed(),
    DayCountConvention.THIRTY_360: Thirty360US(),
    DayCountConvention.THIRTY_E_360: ThirtyE360(),
    DayCountConvention.ACT_ACT_ISDA: ActActISDA(),
    DayCountConvention.ACT_ACT_ICMA: ActActICMA(),
}


def get_day_count_calculator(convention: DayCountConvention | str) -> DayCountBase:
    """Return the DayCountBase strategy instance for a DayCountConvention."""
    try:
        conv = (
            convention
            if isinstance(convention, DayCountConvention)
            else DayCountConvention(convention)
        )
    except ValueError as exc:
        raise DayCountError(f"Unsupported day-count convention: {convention!r}") from exc
    return _CALCULATORS[conv]


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention | str,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int = 2,
    eom_preserve: bool = True,
) -> Decimal:
    """Compute exact Decimal year fraction under the requested DayCountConvention."""
    calc = get_day_count_calculator(convention)
    return calc.year_fraction(
        start=start,
        end=end,
        ref_start=ref_start,
        ref_end=ref_end,
        frequency=frequency,
        eom_preserve=eom_preserve,
    )
