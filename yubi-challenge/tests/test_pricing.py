from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
import random
from hypothesis import given, settings, strategies as st
import pytest

from bond_engine.cashflows import accrued_interest, generate_cashflows
from bond_engine.conventions.business_day import BusinessDayConvention
from bond_engine.conventions.day_count import DayCountConvention
from bond_engine.conventions.schedule import StubType
from bond_engine.curve import (
    InterpolationMethod,
    NelsonSiegelParams,
    ZeroCurve,
    bootstrap_zero_curve,
    fit_nelson_siegel,
    nelson_siegel_yield,
)
from bond_engine.market_data import Bond, CurveInstrument
from bond_engine.pricing import (
    PricingError,
    clean_price,
    convexity,
    dirty_price,
    dv01,
    macaulay_duration,
    modified_duration,
    price_from_yield,
    yield_from_price,
    ytm_from_price,
    z_spread,
)


def test_round_trip_twenty_random_bonds() -> None:
    rng = random.Random(20261204)
    conventions = [
        DayCountConvention.ACT_ACT_ICMA,
        DayCountConvention.THIRTY_360,
        DayCountConvention.ACT_365,
        DayCountConvention.ACT_360,
    ]
    freqs = [1, 2, 4, 12]
    settlement = date(2026, 6, 15)

    for idx in range(20):
        conv = conventions[idx % len(conventions)]
        freq = freqs[(idx // len(conventions)) % len(freqs)]
        years = rng.randint(2, 12)
        cpn = Decimal(rng.randint(0, 1200)) / Decimal(10000)
        ytm = Decimal(rng.randint(1, 5000)) / Decimal(10000)  # [0.0001, 0.5000]
        bond = Bond(
            bond_id=f"RND-{idx:02d}",
            issue_date=date(2024, 1, 15),
            maturity_date=date(2026 + years, 7, 15),
            coupon_rate=cpn,
            face_value=Decimal("100.00"),
            frequency=freq,
            day_count=conv,
            business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
            stub_type=StubType.SHORT_FRONT,
        )
        dp = dirty_price(bond, settlement, ytm)
        ai = accrued_interest(bond, settlement)
        cp = dp - ai
        assert abs(cp - clean_price(bond, settlement, ytm)) < Decimal("1e-12")

        recovered_y = ytm_from_price(bond, settlement, cp)
        assert abs(recovered_y - ytm) <= Decimal("1e-10")


@settings(max_examples=100, deadline=None)
@given(
    y1_bps=st.integers(min_value=-500, max_value=3000),
    delta_bps=st.integers(min_value=1, max_value=1500),
    freq=st.sampled_from([1, 2, 4]),
    convention=st.sampled_from(
        [
            DayCountConvention.ACT_ACT_ICMA,
            DayCountConvention.THIRTY_360,
            DayCountConvention.ACT_365,
            DayCountConvention.ACT_360,
        ]
    ),
)
def test_price_strictly_decreasing_in_ytm_property(
    y1_bps: int,
    delta_bps: int,
    freq: int,
    convention: DayCountConvention,
) -> None:
    bond = Bond(
        bond_id="PROP-MONO",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2030, 1, 15),
        coupon_rate=Decimal("0.0750"),
        face_value=Decimal("100.00"),
        frequency=freq,
        day_count=convention,
    )
    settlement = date(2026, 6, 15)
    y1 = Decimal(y1_bps) / Decimal(10000)
    y2 = Decimal(y1_bps + delta_bps) / Decimal(10000)

    assert dirty_price(bond, settlement, y1) > dirty_price(bond, settlement, y2)
    assert clean_price(bond, settlement, y1) > clean_price(bond, settlement, y2)


def test_zero_coupon_bond_matches_closed_form() -> None:
    bond = Bond(
        bond_id="ZC-CF",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
        coupon_rate=Decimal("0.0000"),
        face_value=Decimal("100.00"),
        frequency=1,
        day_count=DayCountConvention.ACT_365,
    )
    settlement = date(2026, 6, 15)
    ytm = Decimal("0.0680")
    t_years = float(generate_cashflows(bond, settlement)[0].time_years)
    closed_form = 100.0 / ((1.0 + float(ytm)) ** t_years)

    got_dirty = float(dirty_price(bond, settlement, ytm))
    got_clean = float(clean_price(bond, settlement, ytm))
    assert abs(got_dirty - closed_form) < 1e-12
    assert abs(got_clean - closed_form) < 1e-12


def test_par_bond_at_ytm_equals_coupon_prices_at_100() -> None:
    bond = Bond(
        bond_id="PAR-100",
        issuer="Treasury",
        issue_date=date(2024, 4, 15),
        maturity_date=date(2034, 4, 15),
        coupon_rate=Decimal("0.0750"),
        face_value=Decimal("100.00"),
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    res = price_from_yield(bond, date(2026, 4, 15), Decimal("0.0750"))
    assert res.accrued_interest == Decimal("0")
    assert abs(res.clean_price - Decimal("100.00")) < Decimal("1e-10")
    assert abs(res.dirty_price - Decimal("100.00")) < Decimal("1e-10")


def test_negative_yield_and_zero_yield() -> None:
    bond = Bond(
        bond_id="NEG-ZERO-Y",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        coupon_rate=Decimal("0.0600"),
        face_value=Decimal("100.00"),
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    settlement = date(2026, 6, 15)

    # At y = 0, dirty price equals exact undiscounted sum of remaining cashflows
    cfs = generate_cashflows(bond, settlement)
    undiscounted = sum((cf.total_amount for cf in cfs), Decimal("0"))
    dp_zero = dirty_price(bond, settlement, Decimal("0"))
    assert abs(dp_zero - undiscounted) < Decimal("1e-11")
    assert abs(ytm_from_price(bond, settlement, clean_price(bond, settlement, Decimal("0")))) < Decimal("1e-11")

    # Negative yield discounts above undiscounted sum and round-trips via brentq
    neg_y = Decimal("-0.0125")
    dp_neg = dirty_price(bond, settlement, neg_y)
    assert dp_neg > undiscounted
    cp_neg = clean_price(bond, settlement, neg_y)
    assert abs(ytm_from_price(bond, settlement, cp_neg) - neg_y) <= Decimal("1e-10")

    with pytest.raises(PricingError, match="Target dirty price must be positive"):
        ytm_from_price(bond, settlement, Decimal("-50.00"))


def test_analytical_duration_and_convexity_match_finite_difference() -> None:
    bond = Bond(
        bond_id="GREEK-TEST",
        issue_date=date(2024, 4, 15),
        maturity_date=date(2032, 4, 15),
        coupon_rate=Decimal("0.0800"),
        face_value=Decimal("100.00"),
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    settlement = date(2026, 6, 15)
    y = Decimal("0.0725")
    h = Decimal("1e-4")

    p0 = dirty_price(bond, settlement, y)
    p_up = dirty_price(bond, settlement, y + h)
    p_dn = dirty_price(bond, settlement, y - h)

    fd_mod_dur = (p_dn - p_up) / (Decimal("2") * h * p0)
    fd_conv = (p_up - Decimal("2") * p0 + p_dn) / (h * h * p0)

    assert macaulay_duration(bond, settlement, y) > modified_duration(bond, settlement, y)
    assert abs(modified_duration(bond, settlement, y) - fd_mod_dur) < Decimal("1e-5")
    assert abs(convexity(bond, settlement, y) - fd_conv) < Decimal("1e-4")

    # Verify analytical dv01 against 1bp central yield shock
    bp = Decimal("0.0001")
    fd_dv01 = (dirty_price(bond, settlement, y - bp) - dirty_price(bond, settlement, y + bp)) / Decimal("2")
    assert abs(dv01(bond, settlement, y) - fd_dv01) < Decimal("1e-6")


def test_curve_bootstrap_repricing_and_nelson_siegel_recovery() -> None:
    instruments = [
        CurveInstrument(instrument_id="D3M", instrument_type="DEPOSIT", maturity_years=Decimal("0.25"), rate=Decimal("0.0600"), frequency=0),
        CurveInstrument(instrument_id="D6M", instrument_type="DEPOSIT", maturity_years=Decimal("0.50"), rate=Decimal("0.0620"), frequency=0),
        CurveInstrument(instrument_id="D1Y", instrument_type="DEPOSIT", maturity_years=Decimal("1.00"), rate=Decimal("0.0640"), frequency=0),
        CurveInstrument(instrument_id="P2Y", instrument_type="PAR_BOND", maturity_years=Decimal("2.00"), rate=Decimal("0.0660"), frequency=2),
        CurveInstrument(instrument_id="P5Y", instrument_type="PAR_BOND", maturity_years=Decimal("5.00"), rate=Decimal("0.0695"), frequency=2),
        CurveInstrument(instrument_id="P10Y", instrument_type="PAR_BOND", maturity_years=Decimal("10.00"), rate=Decimal("0.0720"), frequency=2),
    ]
    curve = bootstrap_zero_curve(instruments, interpolation=InterpolationMethod.LOG_LINEAR_DF)

    for inst in instruments:
        if inst.instrument_type == "PAR_BOND":
            dt = Decimal("1") / Decimal(inst.frequency)
            cpn = inst.rate / Decimal(inst.frequency)
            pv = Decimal("0")
            t = dt
            while t <= inst.maturity_years + Decimal("1e-9"):
                cf = cpn if t < inst.maturity_years - Decimal("1e-9") else (Decimal("1") + cpn)
                pv += cf * curve.discount_factor(t)
                t += dt
            assert abs(pv - Decimal("1")) < Decimal("1e-10")

    true_params = NelsonSiegelParams(
        beta0=Decimal("0.0750"),
        beta1=Decimal("-0.0150"),
        beta2=Decimal("0.0200"),
        tau=Decimal("2.25"),
    )
    tenors = [Decimal("0.25"), Decimal("0.5"), Decimal("1"), Decimal("2"), Decimal("5"), Decimal("10"), Decimal("20"), Decimal("30")]
    rates = [nelson_siegel_yield(t, true_params) for t in tenors]
    fitted = fit_nelson_siegel(tenors, rates)
    assert nelson_siegel_yield(Decimal("0"), true_params) == Decimal("0.0600")
    for t, r_true in zip(tenors, rates):
        assert abs(nelson_siegel_yield(t, fitted) - r_true) < Decimal("1e-6")


def test_z_spread_round_trip_on_flat_curve() -> None:
    import math

    r_flat = 0.06
    spread = 0.0125
    tenors = [Decimal("1"), Decimal("2"), Decimal("5"), Decimal("10")]
    dfs = [Decimal(repr(math.exp(-r_flat * float(t)))) for t in tenors]
    flat_curve = ZeroCurve(tenors, dfs, interpolation=InterpolationMethod.LINEAR_ZERO)

    bond = Bond(
        bond_id="ZS-TEST",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        coupon_rate=Decimal("0.0700"),
        face_value=Decimal("100.00"),
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    settlement = date(2026, 6, 15)
    cfs = generate_cashflows(bond, settlement)
    ai = accrued_interest(bond, settlement)
    target_dirty = sum(float(cf.total_amount) * math.exp(-(r_flat + spread) * float(cf.time_years)) for cf in cfs)
    target_clean = Decimal(repr(target_dirty)) - ai

    solved_z = z_spread(bond, settlement, target_clean, flat_curve)
    assert abs(float(solved_z) - spread) < 1e-11


def test_instantaneous_forward_rate_and_df_monotonicity() -> None:
    instruments = [
        CurveInstrument(instrument_id="D3M", instrument_type="DEPOSIT", maturity_years=Decimal("0.25"), rate=Decimal("0.0600"), frequency=0),
        CurveInstrument(instrument_id="D1Y", instrument_type="DEPOSIT", maturity_years=Decimal("1.00"), rate=Decimal("0.0640"), frequency=0),
        CurveInstrument(instrument_id="P2Y", instrument_type="PAR_BOND", maturity_years=Decimal("2.00"), rate=Decimal("0.0660"), frequency=2),
        CurveInstrument(instrument_id="P5Y", instrument_type="PAR_BOND", maturity_years=Decimal("5.00"), rate=Decimal("0.0695"), frequency=2),
    ]
    curve = bootstrap_zero_curve(instruments, interpolation=InterpolationMethod.LOG_LINEAR_DF)
    dfs = [curve.discount_factor(Decimal(str(t))) for t in (0.25, 1.0, 2.0, 3.5, 5.0)]
    assert all(dfs[i] > dfs[i + 1] for i in range(len(dfs) - 1))

    fwd_3y = curve.instantaneous_forward_rate(Decimal("3.5"))
    assert fwd_3y > curve.zero_rate(Decimal("2.0"))
