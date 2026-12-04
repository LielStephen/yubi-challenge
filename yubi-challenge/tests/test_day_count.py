from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from hypothesis import given, settings, strategies as st
import pytest

from bond_engine.conventions.business_day import (
    BusinessDayConvention,
    HolidayCalendar,
    adjust_date,
)
from bond_engine.conventions.day_count import (
    DECIMAL_CTX,
    Act360,
    Act365Fixed,
    ActActICMA,
    DayCountConvention,
    DayCountError,
    Thirty360US,
    ThirtyE360,
    ActActISDA,
    get_day_count_calculator,
    year_fraction,
)
from bond_engine.conventions.schedule import ScheduleError, StubType, generate_schedule


# ---------------------------------------------------------------------------
# Table-driven reference tests (>= 3 reference values per required convention)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "start,end,expected",
    [
        # ISDA 2006 Sec 4.16(e): Actual / 360 across 182-day leap span (Jan-Jul 2024)
        (date(2024, 1, 1), date(2024, 7, 1), DECIMAL_CTX.divide(Decimal(182), Decimal(360))),
        # ISDA 2006 Sec 4.16(e): 90 actual days in Q1 non-leap 2025 -> exact 0.25
        (date(2025, 1, 1), date(2025, 4, 1), Decimal("0.25")),
        # ISDA 2006 Sec 4.16(e): full leap year 366 / 360
        (date(2024, 1, 1), date(2025, 1, 1), DECIMAL_CTX.divide(Decimal(366), Decimal(360))),
    ],
)
def test_act_360_reference_table(start: date, end: date, expected: Decimal) -> None:
    calc = Act360()
    assert calc.year_fraction(start, end) == expected
    assert year_fraction(start, end, DayCountConvention.ACT_360) == expected


@pytest.mark.parametrize(
    "start,end,expected",
    [
        # ISDA 2006 Sec 4.16(d) / QuantLib Actual365Fixed: 181 days in H1 2025 -> 181 / 365
        (date(2025, 1, 1), date(2025, 7, 1), DECIMAL_CTX.divide(Decimal(181), Decimal(365))),
        # QuantLib Actual365Fixed: leap year 366 actual days still uses 365 denominator
        (date(2024, 1, 1), date(2025, 1, 1), DECIMAL_CTX.divide(Decimal(366), Decimal(365))),
        # Zero-length interval identity
        (date(2025, 3, 15), date(2025, 3, 15), Decimal("0")),
    ],
)
def test_act_365_fixed_reference_table(start: date, end: date, expected: Decimal) -> None:
    calc = Act365Fixed()
    assert calc.year_fraction(start, end) == expected
    assert year_fraction(start, end, DayCountConvention.ACT_365) == expected


@pytest.mark.parametrize(
    "start,end,expected",
    [
        # ISDA 2006 Sec 4.16(f) / QuantLib Thirty360(BondBasis): D1=31->30, D2=31->30 -> 60/360
        (date(2025, 1, 31), date(2025, 3, 31), DECIMAL_CTX.divide(Decimal(60), Decimal(360))),
        # ISDA 2006 Sec 4.16(f): D1=30, D2=31 -> D2 becomes 30 -> 0
        (date(2025, 1, 30), date(2025, 1, 31), Decimal("0")),
        # ISDA 2006 Sec 4.16(f): D1=29 (<30), so D2=31 is NOT clamped -> 2/360
        (date(2025, 1, 29), date(2025, 1, 31), DECIMAL_CTX.divide(Decimal(2), Decimal(360))),
        # UNVERIFIED against QuantLib Thirty360(USA) Feb-EOM variant: pure ISDA 4.16(f) gives 33/360
        (date(2024, 2, 28), date(2024, 3, 31), DECIMAL_CTX.divide(Decimal(33), Decimal(360))),
    ],
)
def test_thirty_360_us_reference_table(start: date, end: date, expected: Decimal) -> None:
    calc = Thirty360US()
    assert calc.year_fraction(start, end) == expected
    assert year_fraction(start, end, DayCountConvention.THIRTY_360) == expected


@pytest.mark.parametrize(
    "start,end,ref_start,ref_end,freq,expected",
    [
        # ICMA Rule 251: full regular semi-annual period spanning Feb 29, 2024 (182 days) -> 0.5
        (
            date(2024, 1, 15),
            date(2024, 7, 15),
            date(2024, 1, 15),
            date(2024, 7, 15),
            2,
            Decimal("0.5"),
        ),
        # ICMA Rule 251: partial accrual inside leap period -> 91 / (2 * 182) = 0.25
        (
            date(2024, 1, 15),
            date(2024, 4, 15),
            date(2024, 1, 15),
            date(2024, 7, 15),
            2,
            Decimal("0.25"),
        ),
        # ISDA 2006 Sec 4.16(c) classic short front stub: 150 / (2 * 181)
        (
            date(1999, 2, 1),
            date(1999, 7, 1),
            date(1999, 1, 1),
            date(1999, 7, 1),
            2,
            DECIMAL_CTX.divide(Decimal(150), Decimal(2 * 181)),
        ),
        # ISDA 2006 Sec 4.16(c) long front stub across quasi-periods (Jul23-Jan24: 184d, Jan24-Jul24: 182d)
        # UNVERIFIED against QuantLib; computed from ICMA period-splitting definition: 75/(2*184) + 182/(2*182)
        (
            date(2023, 11, 1),
            date(2024, 7, 15),
            date(2024, 1, 15),
            date(2024, 7, 15),
            2,
            DECIMAL_CTX.add(
                DECIMAL_CTX.divide(Decimal(75), Decimal(2 * 184)),
                Decimal("0.5"),
            ),
        ),
    ],
)
def test_act_act_icma_reference_table(
    start: date,
    end: date,
    ref_start: date,
    ref_end: date,
    freq: int,
    expected: Decimal,
) -> None:
    calc = ActActICMA()
    got = calc.year_fraction(start, end, ref_start=ref_start, ref_end=ref_end, frequency=freq)
    assert got == expected
    assert year_fraction(start, end, DayCountConvention.ACT_ACT_ICMA, ref_start, ref_end, freq) == expected


@pytest.mark.parametrize(
    "start,end,expected",
    [
        (date(2024, 1, 1), date(2025, 1, 1), Decimal("1")),
        (
            date(2024, 7, 1),
            date(2025, 7, 1),
            DECIMAL_CTX.add(
                DECIMAL_CTX.divide(Decimal(184), Decimal(366)),
                DECIMAL_CTX.divide(Decimal(181), Decimal(365)),
            ),
        ),
    ],
)
def test_act_act_isda_and_thirty_e_360_reference(
    start: date,
    end: date,
    expected: Decimal,
) -> None:
    assert ActActISDA().year_fraction(start, end) == expected
    assert ThirtyE360().year_fraction(date(2025, 1, 30), date(2025, 1, 31)) == Decimal("0")
    assert ThirtyE360().year_fraction(date(2025, 1, 31), date(2025, 3, 31)) == DECIMAL_CTX.divide(
        Decimal(60), Decimal(360)
    )


def test_leap_year_feb_29_spanning_bonds() -> None:
    # Coupon period crossing Feb 29, 2024 vs non-leap 2025 has 182 vs 181 days in ICMA denominator
    leap_accrual = year_fraction(
        date(2024, 1, 15),
        date(2024, 3, 1),
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=date(2024, 1, 15),
        ref_end=date(2024, 7, 15),
        frequency=2,
    )
    non_leap_accrual = year_fraction(
        date(2025, 1, 15),
        date(2025, 3, 1),
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=date(2025, 1, 15),
        ref_end=date(2025, 7, 15),
        frequency=2,
    )
    # 46/364 vs 45/362
    assert leap_accrual == DECIMAL_CTX.divide(Decimal(46), Decimal(364))
    assert non_leap_accrual == DECIMAL_CTX.divide(Decimal(45), Decimal(362))
    assert leap_accrual != non_leap_accrual


def test_invalid_inputs_raise_day_count_error() -> None:
    with pytest.raises(DayCountError, match="precedes start date"):
        year_fraction(date(2025, 5, 1), date(2025, 4, 1), DayCountConvention.ACT_365)

    with pytest.raises(DayCountError, match="non-null"):
        year_fraction(None, date(2025, 4, 1), DayCountConvention.ACT_360)  # type: ignore[arg-type]

    with pytest.raises(DayCountError, match="Unsupported day-count"):
        get_day_count_calculator("BAD/CONV")

    with pytest.raises(DayCountError, match="frequency"):
        ActActICMA().year_fraction(date(2025, 1, 1), date(2025, 6, 1), frequency=3)


# ---------------------------------------------------------------------------
# Hypothesis property tests
# ---------------------------------------------------------------------------


@settings(max_examples=150, deadline=None)
@given(
    start_offset=st.integers(min_value=0, max_value=2000),
    s1_delta=st.integers(min_value=0, max_value=360),
    s2_extra=st.integers(min_value=0, max_value=360),
    convention=st.sampled_from(
        [
            DayCountConvention.ACT_360,
            DayCountConvention.ACT_365,
            DayCountConvention.THIRTY_360,
            DayCountConvention.ACT_ACT_ICMA,
        ]
    ),
)
def test_property_bounds_and_monotonicity_in_settlement(
    start_offset: int,
    s1_delta: int,
    s2_extra: int,
    convention: DayCountConvention,
) -> None:
    d_start = date(2022, 1, 1) + timedelta(days=start_offset)
    s1 = d_start + timedelta(days=s1_delta)
    s2 = s1 + timedelta(days=s2_extra)
    d_end = d_start + timedelta(days=720)

    yf1 = year_fraction(d_start, s1, convention, ref_start=d_start, ref_end=d_end, frequency=1)
    yf2 = year_fraction(d_start, s2, convention, ref_start=d_start, ref_end=d_end, frequency=1)

    assert Decimal("0") <= yf1 <= Decimal("2")
    assert Decimal("0") <= yf2 <= Decimal("2")
    assert yf1 <= yf2


@settings(max_examples=120, deadline=None)
@given(
    span_a=st.integers(min_value=1, max_value=80),
    span_b=st.integers(min_value=1, max_value=80),
    convention=st.sampled_from(
        [
            DayCountConvention.ACT_360,
            DayCountConvention.ACT_365,
            DayCountConvention.ACT_ACT_ICMA,
        ]
    ),
)
def test_property_partition_symmetry_and_reversed_rejection(
    span_a: int,
    span_b: int,
    convention: DayCountConvention,
) -> None:
    p1 = date(2024, 1, 15)
    p2 = date(2024, 7, 15)
    mid = p1 + timedelta(days=span_a)

    # Complement symmetry inside [p1, p2]: alpha(p1, mid) + alpha(mid, p2) == alpha(p1, p2)
    left = year_fraction(p1, mid, convention, ref_start=p1, ref_end=p2, frequency=2)
    right = year_fraction(mid, p2, convention, ref_start=p1, ref_end=p2, frequency=2)
    whole = year_fraction(p1, p2, convention, ref_start=p1, ref_end=p2, frequency=2)
    assert abs((left + right) - whole) < Decimal("1e-28")

    # Day-count symmetry across swapped interval durations on fixed-denominator conventions
    other_mid = p2 - timedelta(days=span_a)
    if convention in (DayCountConvention.ACT_360, DayCountConvention.ACT_365):
        assert year_fraction(p1, mid, convention) == year_fraction(other_mid, p2, convention)

    # Reversed dates with span > 0 must raise DayCountError
    with pytest.raises(DayCountError):
        year_fraction(p1 + timedelta(days=span_b), p1, convention)


def test_day_count_days_helper() -> None:
    calc = Act365Fixed()
    assert calc.day_count(date(2024, 2, 28), date(2024, 3, 1)) == 2
    assert calc.day_count(date(2025, 2, 28), date(2025, 3, 1)) == 1
    with pytest.raises(DayCountError, match="precedes start date"):
        calc.day_count(date(2025, 3, 2), date(2025, 3, 1))


def test_business_day_and_schedule_coverage() -> None:
    cal = HolidayCalendar()
    sat_jan31 = date(2026, 1, 31)
    assert adjust_date(sat_jan31, BusinessDayConvention.MODIFIED_FOLLOWING, cal) == date(2026, 1, 30)

    short_front = generate_schedule(
        date(2025, 8, 1),
        date(2027, 6, 15),
        frequency=2,
        stub_type=StubType.SHORT_FRONT,
    )
    assert short_front[0].is_stub is True
    assert short_front[0].accrual_end == date(2025, 12, 15)
