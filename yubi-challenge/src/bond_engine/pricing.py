from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import math
from typing import TYPE_CHECKING, Callable

import numpy as np
from scipy.optimize import brentq

if TYPE_CHECKING:
    from bond_engine.curve import ZeroCurve

from bond_engine.cashflows import Cashflow, accrued_interest, generate_cashflows_and_accrued
from bond_engine.conventions.business_day import HolidayCalendar
from bond_engine.conventions.day_count import DECIMAL_CTX, ONE, ZERO
from bond_engine.market_data import BondSpec


class PricingError(ValueError):
    """Raised when yield domain, price bounds, or root bracketing fail."""


@dataclass(frozen=True, slots=True)
class PriceResult:
    """Valuation and interest-rate sensitivity bundle."""

    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal
    yield_to_maturity: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    dv01: Decimal
    convexity: Decimal
    remaining_cashflows: int


def _effective_compounding(bond: BondSpec, compounding_frequency: int | None) -> int:
    if compounding_frequency is not None:
        if compounding_frequency not in (1, 2, 4, 12):
            raise PricingError(f"Invalid compounding_frequency: {compounding_frequency}")
        return compounding_frequency
    return bond.frequency if bond.frequency > 0 else 1


#Precision split: day-count fractions and accrued interest remain exact Decimal to prevent
#calendar drift, whereas discounting loops convert to IEEE 754 float64 (~1e-16 rel tol)
#because repeated fractional powers in C float64 are >20x faster than Decimal.power.
def _pv_sensitivities_float64(
    cf_amounts: tuple[float, ...],
    cf_times: tuple[float, ...],
    ytm_f: float,
    comp_freq: int,
) -> tuple[float, float, float, float, float]:
    f = float(comp_freq)
    base = 1.0 + ytm_f / f
    if base <= 0.0:
        raise PricingError(f"Yield {ytm_f} violates compounding domain y > -{comp_freq}")

    pv_total = 0.0
    weighted_t = 0.0
    convex_sum = 0.0
    inv_f = 1.0 / f

    for amt, tau in zip(cf_amounts, cf_times):
        if amt == 0.0:
            continue
        df = base ** (-f * tau)
        pv = amt * df
        pv_total += pv
        weighted_t += tau * pv
        convex_sum += tau * (tau + inv_f) * pv

    if pv_total <= 0.0:
        raise PricingError("Present value is non-positive")

    mac_dur = weighted_t / pv_total
    mod_dur = mac_dur / base
    dv01 = pv_total * mod_dur * 1e-4
    conv = convex_sum / (pv_total * base * base)
    return pv_total, mac_dur, mod_dur, dv01, conv


def _extract_float_cashflows(
    cashflows: list[Cashflow],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    return (
        tuple(float(cf.total_amount) for cf in cashflows),
        tuple(float(cf.time_years) for cf in cashflows),
    )


def _pv_and_sensitivities(
    cashflows: list[Cashflow],
    ytm: Decimal,
    comp_freq: int,
) -> tuple[Decimal, Decimal, Decimal, Decimal, Decimal]:
    amounts, times = _extract_float_cashflows(cashflows)
    pv_f, mac_f, mod_f, dv01_f, conv_f = _pv_sensitivities_float64(
        amounts, times, float(ytm), comp_freq
    )
    return (
        _to_dec(pv_f),
        _to_dec(mac_f),
        _to_dec(mod_f),
        _to_dec(dv01_f),
        _to_dec(conv_f),
    )


def _solve_ytm_brentq(
    amounts: tuple[float, ...],
    times: tuple[float, ...],
    target_dirty_f: float,
    comp_freq: int,
) -> float:
    f = float(comp_freq)

    def objective(y_val: float) -> float:
        base = 1.0 + y_val / f
        pv = 0.0
        for amt, tau in zip(amounts, times):
            pv += amt * (base ** (-f * tau))
        return pv - target_dirty_f

    # NOTE: Chose scipy.optimize.brentq over Newton-Raphson for guaranteed bracketing
    # robustness over speed in single-bond pricing; revisit if we vectorize root-finding.
    low, high = -0.99, 5.0
    f_low = objective(low)
    f_high = objective(high)
    if f_low * f_high > 0.0:
        raise PricingError(
            f"Target dirty price {target_dirty_f} is outside ytm bracket [{low}, {high}]: "
            f"f(low)={f_low}, f(high)={f_high}"
        )

    ytm_f = float(brentq(objective, low, high, xtol=1e-12, maxiter=200))
    # One guarded Newton polish step tightens price residual from ~xtol*duration to ~1 ULP
    # so face=1000+ long-duration bonds stay well below 1e-10 price round-trip error.
    pv_f, _, mod_f, _, _ = _pv_sensitivities_float64(amounts, times, ytm_f, comp_freq)
    resid = pv_f - target_dirty_f
    deriv = -pv_f * mod_f
    if deriv != 0.0:
        cand = ytm_f - resid / deriv
        if low <= cand <= high and abs(objective(cand)) < abs(resid):
            ytm_f = cand
    return ytm_f


def _to_dec(val: float) -> Decimal:
    return Decimal(repr(val))


def dirty_price(
    bond: BondSpec,
    settlement: date,
    ytm: Decimal | float | str,
    calendar: HolidayCalendar | None = None,
    compounding_frequency: int | None = None,
) -> Decimal:
    """Compute dirty price as PV of remaining cashflows at nominal yield ytm.

    PV = sum(CF_t * exp(-y * t)) is NOT used; use the market convention
    PV = sum(CF_t / (1 + y/f)^(f*t)) where f is frequency.
    """
    res = price_from_yield(
        bond,
        settlement,
        ytm,
        calendar=calendar,
        compounding_frequency=compounding_frequency,
    )
    return res.dirty_price


def clean_price(
    bond: BondSpec,
    settlement: date,
    ytm: Decimal | float | str,
    calendar: HolidayCalendar | None = None,
    compounding_frequency: int | None = None,
) -> Decimal:
    """Compute clean price = dirty_price - accrued_interest using market convention PV.

    PV = sum(CF_t * exp(-y * t)) is NOT used; use the market convention
    PV = sum(CF_t / (1 + y/f)^(f*t)) where f is frequency.
    """
    res = price_from_yield(
        bond,
        settlement,
        ytm,
        calendar=calendar,
        compounding_frequency=compounding_frequency,
    )
    return res.clean_price


def price_from_yield(
    bond: BondSpec,
    settlement_date: date,
    ytm: Decimal | float | str,
    calendar: HolidayCalendar | None = None,
    compounding_frequency: int | None = None,
) -> PriceResult:
    """Compute dirty/clean price, accrued interest, duration, DV01, and convexity at ytm.

    PV = sum(CF_t * exp(-y * t)) is NOT used; use the market convention
    PV = sum(CF_t / (1 + y/f)^(f*t)) where f is frequency.
    """
    y_dec = ytm if isinstance(ytm, Decimal) else Decimal(str(ytm))
    if not y_dec.is_finite():
        raise PricingError(f"ytm must be finite, got {ytm!r}")
    comp_freq = _effective_compounding(bond, compounding_frequency)
    cfs, ai = generate_cashflows_and_accrued(bond, settlement_date, calendar=calendar)
    amounts, times = _extract_float_cashflows(cfs)

    dirty_f, mac_f, mod_f, dv01_f, conv_f = _pv_sensitivities_float64(
        amounts, times, float(y_dec), comp_freq
    )
    dirty_dec = _to_dec(dirty_f)
    clean_dec = DECIMAL_CTX.subtract(dirty_dec, ai)
    return PriceResult(
        dirty_price=dirty_dec,
        clean_price=clean_dec,
        accrued_interest=ai,
        yield_to_maturity=y_dec,
        macaulay_duration=_to_dec(mac_f),
        modified_duration=_to_dec(mod_f),
        dv01=_to_dec(dv01_f),
        convexity=_to_dec(conv_f),
        remaining_cashflows=len(cfs),
    )


def ytm_from_price(
    bond: BondSpec,
    settlement: date,
    clean_price: Decimal | float | str,
    calendar: HolidayCalendar | None = None,
    compounding_frequency: int | None = None,
) -> Decimal:
    """Solve for yield-to-maturity given clean_price via scipy.optimize.brentq on [-0.99, 5.0].

    PV = sum(CF_t * exp(-y * t)) is NOT used; use the market convention
    PV = sum(CF_t / (1 + y/f)^(f*t)) where f is frequency.
    """
    cp_dec = clean_price if isinstance(clean_price, Decimal) else Decimal(str(clean_price))
    if not cp_dec.is_finite():
        raise PricingError(f"clean_price must be finite, got {clean_price!r}")

    comp_freq = _effective_compounding(bond, compounding_frequency)
    cfs, ai = generate_cashflows_and_accrued(bond, settlement, calendar=calendar)
    target_dirty_f = float(DECIMAL_CTX.add(cp_dec, ai))
    if target_dirty_f <= 0.0:
        raise PricingError(f"Target dirty price must be positive, got {target_dirty_f}")

    amounts, times = _extract_float_cashflows(cfs)
    ytm_f = _solve_ytm_brentq(amounts, times, target_dirty_f, comp_freq)
    return _to_dec(ytm_f)


def yield_from_price(
    bond: BondSpec,
    settlement_date: date,
    clean_price: Decimal | str | None = None,
    dirty_price: Decimal | str | None = None,
    calendar: HolidayCalendar | None = None,
    compounding_frequency: int | None = None,
) -> PriceResult:
    """Invert clean or dirty bond price to PriceResult using scipy.optimize.brentq.

    PV = sum(CF_t * exp(-y * t)) is NOT used; use the market convention
    PV = sum(CF_t / (1 + y/f)^(f*t)) where f is frequency.
    """
    if (clean_price is None) == (dirty_price is None):
        raise PricingError("Specify exactly one of clean_price or dirty_price")

    comp_freq = _effective_compounding(bond, compounding_frequency)
    cfs, ai = generate_cashflows_and_accrued(bond, settlement_date, calendar=calendar)
    if dirty_price is not None:
        dp_dec = dirty_price if isinstance(dirty_price, Decimal) else Decimal(str(dirty_price))
        target_dirty_f = float(dp_dec)
    else:
        cp_dec = clean_price if isinstance(clean_price, Decimal) else Decimal(str(clean_price))
        target_dirty_f = float(DECIMAL_CTX.add(cp_dec, ai))

    if not math.isfinite(target_dirty_f) or target_dirty_f <= 0.0:
        raise PricingError(f"Target dirty price must be positive, got {target_dirty_f}")

    amounts, times = _extract_float_cashflows(cfs)
    ytm_f = _solve_ytm_brentq(amounts, times, target_dirty_f, comp_freq)
    dirty_f, mac_f, mod_f, dv01_f, conv_f = _pv_sensitivities_float64(
        amounts, times, ytm_f, comp_freq
    )
    dirty_dec = _to_dec(dirty_f)
    clean_dec = DECIMAL_CTX.subtract(dirty_dec, ai)
    return PriceResult(
        dirty_price=dirty_dec,
        clean_price=clean_dec,
        accrued_interest=ai,
        yield_to_maturity=_to_dec(ytm_f),
        macaulay_duration=_to_dec(mac_f),
        modified_duration=_to_dec(mod_f),
        dv01=_to_dec(dv01_f),
        convexity=_to_dec(conv_f),
        remaining_cashflows=len(cfs),
    )


def macaulay_duration(
    bond: BondSpec,
    settlement: date,
    ytm: Decimal | float | str,
    calendar: HolidayCalendar | None = None,
) -> Decimal:
    """Compute Macaulay duration D_Mac = (1 / P_dirty) * sum(t * PV(CF_t))."""
    return price_from_yield(bond, settlement, ytm, calendar=calendar).macaulay_duration


def modified_duration(
    bond: BondSpec,
    settlement: date,
    ytm: Decimal | float | str,
    calendar: HolidayCalendar | None = None,
) -> Decimal:
    """Compute Modified duration D_Mod = D_Mac / (1 + y / f)."""
    return price_from_yield(bond, settlement, ytm, calendar=calendar).modified_duration


def duration(
    bond: BondSpec,
    settlement_date: date,
    ytm: Decimal | str,
    modified: bool = True,
    calendar: HolidayCalendar | None = None,
) -> Decimal:
    """Compute Modified or Macaulay duration at ytm."""
    res = price_from_yield(bond, settlement_date, ytm, calendar=calendar)
    return res.modified_duration if modified else res.macaulay_duration


def convexity(
    bond: BondSpec,
    settlement: date,
    ytm: Decimal | float | str,
    calendar: HolidayCalendar | None = None,
) -> Decimal:
    """Compute bond convexity C = (1 / P_dirty) * d^2(P_dirty) / dy^2."""
    return price_from_yield(bond, settlement, ytm, calendar=calendar).convexity


def dv01(
    bond: BondSpec,
    settlement: date,
    ytm: Decimal | float | str,
    calendar: HolidayCalendar | None = None,
) -> Decimal:
    """Compute dollar value of a 1bp (0.0001) yield move."""
    return price_from_yield(bond, settlement, ytm, calendar=calendar).dv01


def z_spread(
    bond: BondSpec,
    settlement: date,
    clean_price_quote: Decimal | float | str,
    curve: ZeroCurve,
    calendar: HolidayCalendar | None = None,
) -> Decimal:
    """Solve zero-volatility spread z over curve such that sum(CF_k * DF(t_k) * exp(-z*t_k)) == P_dirty."""
    cp_dec = clean_price_quote if isinstance(clean_price_quote, Decimal) else Decimal(str(clean_price_quote))
    if not cp_dec.is_finite():
        raise PricingError(f"clean_price_quote must be finite, got {clean_price_quote!r}")
    cfs, ai = generate_cashflows_and_accrued(bond, settlement, calendar=calendar)
    target_dirty_f = float(DECIMAL_CTX.add(cp_dec, ai))
    if target_dirty_f <= 0.0:
        raise PricingError(f"Target dirty price must be positive, got {target_dirty_f}")

    pv_base = tuple(
        float(cf.total_amount) * float(curve.discount_factor(cf.time_years))
        for cf in cfs
    )
    times = tuple(float(cf.time_years) for cf in cfs)

    def obj(z_val: float) -> float:
        return sum(pv_k * math.exp(-z_val * tau) for pv_k, tau in zip(pv_base, times)) - target_dirty_f

    low, high = -0.50, 2.00
    if obj(low) * obj(high) > 0.0:
        raise PricingError(f"z-spread not bracketed on [{low}, {high}] for dirty price {target_dirty_f}")
    z_f = float(brentq(obj, low, high, xtol=1e-12, maxiter=200))
    return _to_dec(z_f)


def brent_root_decimal(
    fn: Callable[[Decimal], Decimal],
    lower: Decimal,
    upper: Decimal,
    tol: Decimal = Decimal("1e-16"),
    max_iter: int = 200,
) -> Decimal:
    """Scalar Brent-Dekker wrapper for Decimal curve bootstrapping equations."""
    def _f_float(x: float) -> float:
        return float(fn(Decimal(repr(x))))

    root_f = float(brentq(_f_float, float(lower), float(upper), xtol=float(tol), maxiter=max_iter))
    return Decimal(repr(root_f))


def price_batch_numpy(
    cashflow_matrix: np.ndarray,
    time_matrix: np.ndarray,
    accrued_vec: np.ndarray,
    yield_vec: np.ndarray,
    freq_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized NumPy portfolio valuation using PV = sum(CF_t / (1 + y/f)^(f*t))."""
    base = 1.0 + (yield_vec / freq_vec)
    discount = np.power(base[:, None], -(freq_vec[:, None] * time_matrix))
    pv_mat = cashflow_matrix * discount
    dirty = pv_mat.sum(axis=1)
    clean = dirty - accrued_vec
    mod_dur = (pv_mat * time_matrix).sum(axis=1) / (dirty * base)
    return dirty, clean, mod_dur
