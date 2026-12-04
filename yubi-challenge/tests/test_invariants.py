from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from hypothesis import given, settings, strategies as st

from bond_engine.cashflows import accrued_interest, generate_cashflows
from bond_engine.conventions.business_day import BusinessDayConvention, HolidayCalendar
from bond_engine.conventions.day_count import DECIMAL_CTX, DayCountConvention, year_fraction
from bond_engine.conventions.schedule import StubType, generate_coupon_dates, generate_schedule
from bond_engine.market_data import Bond
from bond_engine.pricing import (
    _pv_and_sensitivities,
    clean_price,
    dirty_price,
    price_from_yield,
    ytm_from_price,
)


# 1.Monotonicity: dirty_price is strictly decreasing in ytm
@settings(max_examples=120, deadline=None)
@given(
    coupon_bps=st.integers(min_value=0, max_value=1500),
    y1_bps=st.integers(min_value=-500, max_value=3500),
    delta_bps=st.integers(min_value=1, max_value=1000),
    freq=st.sampled_from([1, 2, 4, 12]),
    convention=st.sampled_from(list(DayCountConvention)),
    settle_offset=st.integers(min_value=0, max_value=700),
)
def test_invariant_1_dirty_price_strictly_decreasing_in_ytm(
    coupon_bps: int,
    y1_bps: int,
    delta_bps: int,
    freq: int,
    convention: DayCountConvention,
    settle_offset: int,
) -> None:
    bond = Bond(
        bond_id="HYP-MONO",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2030, 1, 15),
        coupon_rate=Decimal(coupon_bps) / Decimal(10000),
        face_value=Decimal("100.00"),
        frequency=freq,
        day_count=convention,
    )
    settlement = bond.issue_date + timedelta(days=settle_offset)
    y1 = Decimal(y1_bps) / Decimal(10000)
    y2 = Decimal(y1_bps + delta_bps) / Decimal(10000)

    assert dirty_price(bond, settlement, y1) > dirty_price(bond, settlement, y2)


# 2. Round-trip: ytm_from_price(dirty_price(y) - accrued) == y within 1e-10
@settings(max_examples=150, deadline=None)
@given(
    coupon_bps=st.integers(min_value=0, max_value=1600),
    ytm_bps=st.integers(min_value=1, max_value=5000),  # [0.0001, 0.5000]
    freq=st.sampled_from([1, 2, 4, 12]),
    convention=st.sampled_from(list(DayCountConvention)),
    settle_offset=st.integers(min_value=0, max_value=800),
)
def test_invariant_2_round_trip_ytm_from_price(
    coupon_bps: int,
    ytm_bps: int,
    freq: int,
    convention: DayCountConvention,
    settle_offset: int,
) -> None:
    bond = Bond(
        bond_id="HYP-RT",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2031, 7, 15),
        coupon_rate=Decimal(coupon_bps) / Decimal(10000),
        face_value=Decimal("1000.00"),
        frequency=freq,
        day_count=convention,
    )
    settlement = bond.issue_date + timedelta(days=settle_offset)
    ytm = Decimal(ytm_bps) / Decimal(10000)

    dp = dirty_price(bond, settlement, ytm)
    cp = DECIMAL_CTX.subtract(dp, accrued_interest(bond, settlement))
    recovered = ytm_from_price(bond, settlement, cp)

    assert abs(recovered - ytm) <= Decimal("1e-10")


# 3. Additivity: disjoint-date bonds satisfy dirty_price(A) + dirty_price(B) == dirty_price(combined)
@settings(max_examples=100, deadline=None)
@given(
    face_a=st.integers(min_value=100, max_value=5000),
    face_b=st.integers(min_value=100, max_value=5000),
    cpn_a_bps=st.integers(min_value=100, max_value=1200),
    cpn_b_bps=st.integers(min_value=100, max_value=1200),
    mat_a_years=st.integers(min_value=3, max_value=7),
    mat_b_years=st.integers(min_value=3, max_value=8),
    ytm_bps=st.integers(min_value=50, max_value=1800),
    convention=st.sampled_from(list(DayCountConvention)),
)
def test_invariant_3_disjoint_cashflow_additivity(
    face_a: int,
    face_b: int,
    cpn_a_bps: int,
    cpn_b_bps: int,
    mat_a_years: int,
    mat_b_years: int,
    ytm_bps: int,
    convention: DayCountConvention,
) -> None:
    settlement = date(2026, 6, 15)
    bond_a = Bond(
        bond_id="DISJOINT-A",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2024 + mat_a_years, 1, 15),
        coupon_rate=Decimal(cpn_a_bps) / Decimal(10000),
        face_value=Decimal(face_a),
        frequency=2,
        day_count=convention,
    )
    bond_b = Bond(
        bond_id="DISJOINT-B",
        issue_date=date(2024, 3, 20),
        maturity_date=date(2024 + mat_b_years, 9, 20),
        coupon_rate=Decimal(cpn_b_bps) / Decimal(10000),
        face_value=Decimal(face_b),
        frequency=2,
        day_count=convention,
    )
    ytm = Decimal(ytm_bps) / Decimal(10000)

    cfs_a = generate_cashflows(bond_a, settlement)
    cfs_b = generate_cashflows(bond_b, settlement)
    assert {cf.date for cf in cfs_a}.isdisjoint({cf.date for cf in cfs_b})

    dp_a = dirty_price(bond_a, settlement, ytm)
    dp_b = dirty_price(bond_b, settlement, ytm)
    dp_combined, _, _, _, _ = _pv_and_sensitivities(cfs_a + cfs_b, ytm, comp_freq=2)

    assert abs(DECIMAL_CTX.add(dp_a, dp_b) - dp_combined) <= Decimal("1e-10")


# 4. Accrued interest >= 0 and <= current period coupon amount
@settings(max_examples=120, deadline=None)
@given(
    coupon_bps=st.integers(min_value=0, max_value=1500),
    freq=st.sampled_from([1, 2, 4, 12]),
    convention=st.sampled_from(list(DayCountConvention)),
    settle_offset=st.integers(min_value=0, max_value=1400),
)
def test_invariant_4_accrued_interest_bounded_by_coupon(
    coupon_bps: int,
    freq: int,
    convention: DayCountConvention,
    settle_offset: int,
) -> None:
    bond = Bond(
        bond_id="HYP-AI",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        coupon_rate=Decimal(coupon_bps) / Decimal(10000),
        face_value=Decimal("1000.00"),
        frequency=freq,
        day_count=convention,
    )
    settlement = bond.issue_date + timedelta(days=settle_offset)
    ai = accrued_interest(bond, settlement)

    periods = generate_schedule(
        bond.issue_date,
        bond.maturity_date,
        bond.frequency,
        bond.business_day_convention,
        bond.stub_type,
        bond.end_of_month,
    )
    cur_period = next(p for p in periods if p.accrual_start <= settlement < p.accrual_end)
    period_yf = year_fraction(
        cur_period.accrual_start,
        cur_period.accrual_end,
        bond.day_count,
        ref_start=cur_period.ref_start,
        ref_end=cur_period.ref_end,
        frequency=bond.frequency,
        eom_preserve=bond.end_of_month,
    )
    period_coupon = DECIMAL_CTX.multiply(
        DECIMAL_CTX.multiply(bond.face_value, bond.coupon_rate),
        period_yf,
    )

    assert Decimal("0") <= ai <= period_coupon


# 5. Schedule: strictly increasing, no duplicates, maturity == last date
@settings(max_examples=120, deadline=None)
@given(
    issue_offset=st.integers(min_value=0, max_value=500),
    term_days=st.integers(min_value=365, max_value=2500),
    freq=st.sampled_from([1, 2, 4, 12]),
    stub=st.sampled_from(list(StubType)),
    eom=st.booleans(),
)
def test_invariant_5_schedule_strict_order_unique_and_maturity_last(
    issue_offset: int,
    term_days: int,
    freq: int,
    stub: StubType,
    eom: bool,
) -> None:
    issue = date(2024, 1, 1) + timedelta(days=issue_offset)
    maturity = issue + timedelta(days=term_days)

    dates = generate_coupon_dates(
        issue_date=issue,
        maturity_date=maturity,
        frequency=freq,
        convention=BusinessDayConvention.UNADJUSTED,
        stub_type=stub,
        end_of_month=eom,
    )
    assert len(dates) >= 1
    assert len(set(dates)) == len(dates)
    assert all(dates[i] < dates[i + 1] for i in range(len(dates) - 1))
    assert dates[-1] == maturity

    # Also verify business-day adjusted schedule preserves uniqueness and strict monotonicity
    cal = HolidayCalendar(holidays=frozenset({date(2026, 1, 26), date(2026, 8, 15)}))
    adj_dates = generate_coupon_dates(
        issue_date=issue,
        maturity_date=maturity,
        frequency=freq,
        convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        stub_type=stub,
        end_of_month=eom,
        calendar=cal,
    )
    assert len(set(adj_dates)) == len(adj_dates)
    assert all(adj_dates[i] < adj_dates[i + 1] for i in range(len(adj_dates) - 1))
    assert all(cal.is_business_day(d) for d in adj_dates)


# 6. Clean price + accrued == dirty price (exact within Decimal context)
@settings(max_examples=120, deadline=None)
@given(
    coupon_bps=st.integers(min_value=0, max_value=1500),
    ytm_bps=st.integers(min_value=-200, max_value=3000),
    freq=st.sampled_from([1, 2, 4, 12]),
    convention=st.sampled_from(list(DayCountConvention)),
    settle_offset=st.integers(min_value=0, max_value=800),
)
def test_invariant_6_clean_plus_accrued_equals_dirty_exact(
    coupon_bps: int,
    ytm_bps: int,
    freq: int,
    convention: DayCountConvention,
    settle_offset: int,
) -> None:
    bond = Bond(
        bond_id="HYP-CLEAN-DIRTY",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2030, 1, 15),
        coupon_rate=Decimal(coupon_bps) / Decimal(10000),
        face_value=Decimal("1000.00"),
        frequency=freq,
        day_count=convention,
    )
    settlement = bond.issue_date + timedelta(days=settle_offset)
    ytm = Decimal(ytm_bps) / Decimal(10000)

    res = price_from_yield(bond, settlement, ytm)
    reconstructed = DECIMAL_CTX.add(res.clean_price, res.accrued_interest)
    assert abs(reconstructed - res.dirty_price) <= Decimal("1e-30")
    assert abs(clean_price(bond, settlement, ytm) - res.clean_price) == Decimal("0")


@settings(max_examples=100, deadline=None)
@given(
    coupon_bps=st.integers(min_value=0, max_value=1400),
    ytm_bps=st.integers(min_value=-100, max_value=2500),
    freq=st.sampled_from([1, 2, 4, 12]),
)
def test_invariant_7_jensen_convexity_bound_and_dv01_positivity(
    coupon_bps: int,
    ytm_bps: int,
    freq: int,
) -> None:
    bond = Bond(
        bond_id="HYP-CONV-BOUND",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2030, 1, 15),
        coupon_rate=Decimal(coupon_bps) / Decimal(10000),
        face_value=Decimal("100.00"),
        frequency=freq,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    res = price_from_yield(bond, date(2026, 6, 15), Decimal(ytm_bps) / Decimal(10000))
    assert res.dv01 > Decimal("0")
    # By Jensen's inequality on t -> t^2 plus positive 1/f term, convexity > modified_duration^2
    assert res.convexity > DECIMAL_CTX.multiply(res.modified_duration, res.modified_duration)
