from __future__ import annotations

from datetime import date as dt_date, timedelta
from decimal import Decimal

from pydantic import BaseModel, ConfigDict

from bond_engine.conventions.business_day import HolidayCalendar
from bond_engine.conventions.day_count import DECIMAL_CTX, ZERO, year_fraction
from bond_engine.conventions.schedule import CouponPeriod, generate_schedule
from bond_engine.market_data import BondSpec


class CashflowError(ValueError):
    """Invalid settlement or cashflow boundary."""


class Cashflow(BaseModel):
    model_config = ConfigDict(frozen=True)

    date: dt_date
    amount: Decimal
    is_coupon: bool
    accrued_days: int
    year_fraction: Decimal
    accrual_start: dt_date | None = None
    accrual_end: dt_date | None = None
    ref_start: dt_date | None = None
    ref_end: dt_date | None = None
    time_years: Decimal = ZERO
    coupon_amount: Decimal = ZERO
    principal_amount: Decimal = ZERO

    @property
    def payment_date(self) -> dt_date:
        return self.date

    @property
    def total_amount(self) -> Decimal:
        return self.amount

    @property
    def accrual_factor(self) -> Decimal:
        return self.year_fraction


def _yf(
    bond: BondSpec,
    start: dt_date,
    end: dt_date,
    period: CouponPeriod,
) -> Decimal:
    return year_fraction(
        start,
        end,
        bond.day_count,
        ref_start=period.ref_start,
        ref_end=period.ref_end,
        frequency=bond.frequency,
        eom_preserve=bond.end_of_month,
    )


def _find_current_period(
    periods: list[CouponPeriod],
    settlement_date: dt_date,
) -> CouponPeriod:
    for period in periods:
        if period.accrual_start <= settlement_date < period.accrual_end:
            return period
    if settlement_date < periods[0].accrual_start:
        return periods[0]
    raise CashflowError(
        f"settlement_date {settlement_date} is at or after final accrual_end {periods[-1].accrual_end}"
    )


def _zero_coupon_cashflow(
    bond: BondSpec,
    start_date: dt_date,
    periods: list[CouponPeriod],
) -> Cashflow:
    # Zero-coupon instruments still accumulate day-count time across compounding periods
    # so discounting matches closed-form (1 + y/f)^(-f*t) regardless of f.
    total_tau = ZERO
    for idx, p in enumerate(periods):
        if idx == 0:
            eff_start = max(start_date, p.accrual_start)
            tau = _yf(bond, eff_start, p.accrual_end, p)
            if start_date < p.accrual_start:
                tau = DECIMAL_CTX.add(_yf(bond, start_date, p.accrual_start, p), tau)
            total_tau = tau
        else:
            total_tau = DECIMAL_CTX.add(total_tau, _yf(bond, p.accrual_start, p.accrual_end, p))

    last_p = periods[-1]
    eff_issue = max(start_date, bond.issue_date)
    return Cashflow(
        date=last_p.payment_date,
        amount=bond.face_value,
        is_coupon=False,
        accrued_days=(bond.maturity_date - eff_issue).days,
        year_fraction=total_tau,
        accrual_start=eff_issue,
        accrual_end=bond.maturity_date,
        ref_start=last_p.ref_start,
        ref_end=last_p.ref_end,
        time_years=total_tau,
        coupon_amount=ZERO,
        principal_amount=bond.face_value,
    )


def build_cashflows(
    bond: BondSpec,
    calendar: HolidayCalendar | None = None,
) -> list[Cashflow]:
    """Build full schedule of coupon payments and final principal redemption."""
    periods = generate_schedule(
        issue_date=bond.issue_date,
        maturity_date=bond.maturity_date,
        frequency=bond.frequency,
        convention=bond.business_day_convention,
        stub_type=bond.stub_type,
        end_of_month=bond.end_of_month,
        calendar=calendar,
    )
    if bond.coupon_rate == ZERO:
        return [_zero_coupon_cashflow(bond, bond.issue_date, periods)]

    cashflows: list[Cashflow] = []
    cum_years = ZERO
    for p in periods:
        alpha = _yf(bond, p.accrual_start, p.accrual_end, p)
        cum_years = DECIMAL_CTX.add(cum_years, alpha)
        cpn = DECIMAL_CTX.multiply(DECIMAL_CTX.multiply(bond.face_value, bond.coupon_rate), alpha)
        cashflows.append(
            Cashflow(
                date=p.payment_date,
                amount=cpn,
                is_coupon=True,
                accrued_days=(p.accrual_end - p.accrual_start).days,
                year_fraction=alpha,
                accrual_start=p.accrual_start,
                accrual_end=p.accrual_end,
                ref_start=p.ref_start,
                ref_end=p.ref_end,
                time_years=cum_years,
                coupon_amount=cpn,
                principal_amount=ZERO,
            )
        )

    last_p = periods[-1]
    cashflows.append(
        Cashflow(
            date=last_p.payment_date,
            amount=bond.face_value,
            is_coupon=False,
            accrued_days=0,
            year_fraction=ZERO,
            accrual_start=last_p.accrual_start,
            accrual_end=last_p.accrual_end,
            ref_start=last_p.ref_start,
            ref_end=last_p.ref_end,
            time_years=cum_years,
            coupon_amount=ZERO,
            principal_amount=bond.face_value,
        )
    )
    return cashflows


def accrued_interest(
    bond: BondSpec,
    settlement: dt_date,
    calendar: HolidayCalendar | None = None,
    schedule: list[CouponPeriod] | None = None,
) -> Decimal:
    """Compute exact Decimal accrued interest as of settlement."""
    if settlement >= bond.maturity_date:
        raise CashflowError(
            f"settlement_date {settlement} must precede maturity_date {bond.maturity_date}"
        )
    if settlement <= bond.issue_date or bond.frequency == 0 or bond.coupon_rate == ZERO:
        return ZERO

    periods = schedule or generate_schedule(
        issue_date=bond.issue_date,
        maturity_date=bond.maturity_date,
        frequency=bond.frequency,
        convention=bond.business_day_convention,
        stub_type=bond.stub_type,
        end_of_month=bond.end_of_month,
        calendar=calendar,
    )
    cur = _find_current_period(periods, settlement)
    if settlement == cur.accrual_start:
        return ZERO

    # TODO: Implement market-specific business-day ex-dividend cutoffs (UK Gilts / India G-Sec
    # shut periods) rather than calendar-day offsets.
    if bond.ex_dividend_days > 0 and settlement >= cur.accrual_end - timedelta(days=bond.ex_dividend_days):
        neg_alpha = _yf(bond, settlement, cur.accrual_end, cur)
        return DECIMAL_CTX.multiply(DECIMAL_CTX.multiply(-bond.face_value, bond.coupon_rate), neg_alpha)

    alpha = _yf(bond, cur.accrual_start, settlement, cur)
    return DECIMAL_CTX.multiply(DECIMAL_CTX.multiply(bond.face_value, bond.coupon_rate), alpha)


def generate_cashflows(
    bond: BondSpec,
    settlement_date: dt_date,
    calendar: HolidayCalendar | None = None,
    schedule: list[CouponPeriod] | None = None,
) -> list[Cashflow]:
    """Return future cashflows (with time_years from settlement_date) for valuation."""
    if settlement_date >= bond.maturity_date:
        raise CashflowError(
            f"settlement_date {settlement_date} must precede maturity_date {bond.maturity_date}"
        )

    periods = schedule or generate_schedule(
        issue_date=bond.issue_date,
        maturity_date=bond.maturity_date,
        frequency=bond.frequency,
        convention=bond.business_day_convention,
        stub_type=bond.stub_type,
        end_of_month=bond.end_of_month,
        calendar=calendar,
    )
    # Exclude periods ending on or before settlement_date because the seller keeps that coupon.
    future = [p for p in periods if p.accrual_end > settlement_date]
    if not future:
        raise CashflowError(f"No remaining cashflows after settlement_date {settlement_date}")

    if bond.coupon_rate == ZERO:
        return [_zero_coupon_cashflow(bond, settlement_date, future)]

    first = future[0]
    ex_div_skip = (
        bond.ex_dividend_days > 0
        and first.accrual_start <= settlement_date
        and settlement_date >= (first.accrual_end - timedelta(days=bond.ex_dividend_days))
    )

    cashflows: list[Cashflow] = []
    cum_tau = ZERO
    last_idx = len(future) - 1
    for idx, p in enumerate(future):
        period_alpha = _yf(bond, p.accrual_start, p.accrual_end, p)
        if idx == 0:
            rem = _yf(bond, max(settlement_date, p.accrual_start), p.accrual_end, p)
            if settlement_date < p.accrual_start:
                cum_tau = DECIMAL_CTX.add(_yf(bond, settlement_date, p.accrual_start, p), rem)
            else:
                cum_tau = rem
        else:
            cum_tau = DECIMAL_CTX.add(cum_tau, period_alpha)

        if idx == 0 and ex_div_skip:
            coupon = ZERO
        else:
            coupon = DECIMAL_CTX.multiply(
                DECIMAL_CTX.multiply(bond.face_value, bond.coupon_rate), period_alpha
            )
        principal = bond.face_value if idx == last_idx else ZERO
        total = DECIMAL_CTX.add(coupon, principal)

        cashflows.append(
            Cashflow(
                date=p.payment_date,
                amount=total,
                is_coupon=coupon > ZERO,
                accrued_days=(p.accrual_end - p.accrual_start).days,
                year_fraction=period_alpha,
                accrual_start=p.accrual_start,
                accrual_end=p.accrual_end,
                ref_start=p.ref_start,
                ref_end=p.ref_end,
                time_years=cum_tau,
                coupon_amount=coupon,
                principal_amount=principal,
            )
        )
    return cashflows


def generate_cashflows_and_accrued(
    bond: BondSpec,
    settlement_date: dt_date,
    calendar: HolidayCalendar | None = None,
) -> tuple[list[Cashflow], Decimal]:
    periods = generate_schedule(
        issue_date=bond.issue_date,
        maturity_date=bond.maturity_date,
        frequency=bond.frequency,
        convention=bond.business_day_convention,
        stub_type=bond.stub_type,
        end_of_month=bond.end_of_month,
        calendar=calendar,
    )
    return (
        generate_cashflows(bond, settlement_date, calendar=calendar, schedule=periods),
        accrued_interest(bond, settlement_date, calendar=calendar, schedule=periods),
    )


def total_coupon_amount(
    bond: BondSpec,
    settlement_date: dt_date,
    calendar: HolidayCalendar | None = None,
) -> Decimal:
    """Sum undiscounted future coupon cashflows payable after settlement_date."""
    cfs = generate_cashflows(bond, settlement_date, calendar=calendar)
    return sum((cf.coupon_amount for cf in cfs), ZERO)


def remaining_principal(
    bond: BondSpec,
    settlement_date: dt_date,
    calendar: HolidayCalendar | None = None,
) -> Decimal:
    """Sum undiscounted future principal redemptions after settlement_date."""
    cfs = generate_cashflows(bond, settlement_date, calendar=calendar)
    return sum((cf.principal_amount for cf in cfs), ZERO)
