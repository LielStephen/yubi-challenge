from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum

import numpy as np
from scipy.optimize import curve_fit

from bond_engine.conventions.day_count import DECIMAL_CTX, ONE, ZERO
from bond_engine.market_data import CurveInstrument
from bond_engine.pricing import brent_root_decimal


class CurveError(ValueError):
    """Invalid curve knots, non-positive discount factors, or calibration failure."""


class InterpolationMethod(StrEnum):
    LINEAR_ZERO = "LINEAR_ZERO"
    LOG_LINEAR_DF = "LOG_LINEAR_DF"
    CUBIC_SPLINE = "CUBIC_SPLINE"


@dataclass(frozen=True, slots=True)
class NelsonSiegelParams:
    beta0: Decimal
    beta1: Decimal
    beta2: Decimal
    tau: Decimal


def _ns_model_np(t: np.ndarray, beta0: float, beta1: float, beta2: float, tau: float) -> np.ndarray:
    x = t / tau
    exp_neg_x = np.exp(-x)
    # Taylor approximation prevents 0/0 division near t = 0.
    l1 = np.where(x < 1e-8, 1.0 - 0.5 * x, (1.0 - exp_neg_x) / x)
    l2 = l1 - exp_neg_x
    return beta0 + beta1 * l1 + beta2 * l2


def nelson_siegel_yield(tenor_years: Decimal | float, params: NelsonSiegelParams) -> Decimal:
    """Evaluate Nelson-Siegel yield at tenor_years, returning beta0 + beta1 at t = 0."""
    t = tenor_years if isinstance(tenor_years, Decimal) else Decimal(str(tenor_years))
    if t < ZERO:
        raise CurveError(f"tenor_years must be non-negative, got {t}")
    if t == ZERO:
        return DECIMAL_CTX.add(params.beta0, params.beta1)

    x = DECIMAL_CTX.divide(t, params.tau)
    if x < Decimal("1e-10"):
        x2 = DECIMAL_CTX.multiply(x, x)
        l1 = DECIMAL_CTX.subtract(ONE, DECIMAL_CTX.divide(x, Decimal("2")))
        l2 = DECIMAL_CTX.subtract(DECIMAL_CTX.divide(x, Decimal("2")), DECIMAL_CTX.divide(x2, Decimal("3")))
    else:
        exp_neg_x = DECIMAL_CTX.exp(-x)
        l1 = DECIMAL_CTX.divide(DECIMAL_CTX.subtract(ONE, exp_neg_x), x)
        l2 = DECIMAL_CTX.subtract(l1, exp_neg_x)

    return DECIMAL_CTX.add(
        params.beta0,
        DECIMAL_CTX.add(DECIMAL_CTX.multiply(params.beta1, l1), DECIMAL_CTX.multiply(params.beta2, l2)),
    )


def fit_nelson_siegel(tenors: list[Decimal], zero_rates: list[Decimal]) -> NelsonSiegelParams:
    """Fit Nelson-Siegel parameters via scipy.optimize.curve_fit."""
    if len(tenors) != len(zero_rates) or len(tenors) < 3:
        raise CurveError("Nelson-Siegel fit requires at least 3 paired (tenor, rate) points")

    t_arr = np.array([float(t) for t in tenors], dtype=np.float64)
    y_arr = np.array([float(r) for r in zero_rates], dtype=np.float64)
    if np.any(t_arr <= 0.0):
        raise CurveError("Calibration tenors must be strictly positive")

    y_long, y_short = float(y_arr[-1]), float(y_arr[0])
    p0 = [y_long, y_short - y_long, 0.0, 2.0]
    bounds = ([-1.0, -2.0, -2.0, 0.05], [2.0, 2.0, 2.0, 30.0])

    # NOTE: Non-linear least squares via curve_fit can settle in local minima on flat
    # curves; revisit with tau-grid profiling if noisy quotes appear.
    popt, _ = curve_fit(_ns_model_np, t_arr, y_arr, p0=p0, bounds=bounds, maxfev=15000)
    return NelsonSiegelParams(
        beta0=Decimal(f"{popt[0]:.12f}"),
        beta1=Decimal(f"{popt[1]:.12f}"),
        beta2=Decimal(f"{popt[2]:.12f}"),
        tau=Decimal(f"{popt[3]:.12f}"),
    )


def _natural_cubic_spline(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(x)
    h = np.diff(x)
    alpha = np.zeros(n, dtype=np.float64)
    for i in range(1, n - 1):
        alpha[i] = (3.0 / h[i]) * (y[i + 1] - y[i]) - (3.0 / h[i - 1]) * (y[i] - y[i - 1])

    l = np.ones(n, dtype=np.float64)
    mu = np.zeros(n, dtype=np.float64)
    z = np.zeros(n, dtype=np.float64)
    for i in range(1, n - 1):
        l[i] = 2.0 * (x[i + 1] - x[i - 1]) - h[i - 1] * mu[i - 1]
        mu[i] = h[i] / l[i]
        z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i]

    c = np.zeros(n, dtype=np.float64)
    b = np.zeros(n - 1, dtype=np.float64)
    d = np.zeros(n - 1, dtype=np.float64)
    for j in range(n - 2, -1, -1):
        c[j] = z[j] - mu[j] * c[j + 1]
        b[j] = (y[j + 1] - y[j]) / h[j] - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0
        d[j] = (c[j + 1] - c[j]) / (3.0 * h[j])
    return y[:-1].copy(), b, c[:-1].copy(), d


class ZeroCurve:
    """Bootstrapped zero-coupon curve with flat extrapolation beyond outer knots."""

    def __init__(
        self,
        tenors: list[Decimal],
        discount_factors: list[Decimal],
        interpolation: InterpolationMethod = InterpolationMethod.LINEAR_ZERO,
    ) -> None:
        if len(tenors) != len(discount_factors) or not tenors:
            raise CurveError("tenors and discount_factors must be non-empty of equal length")
        pairs = sorted(zip(tenors, discount_factors), key=lambda p: p[0])
        for i, (t, df) in enumerate(pairs):
            if t <= ZERO or df <= ZERO:
                raise CurveError(f"Invalid knot (t={t}, df={df}); both must be > 0")
            if i > 0 and t == pairs[i - 1][0]:
                raise CurveError(f"Duplicate curve tenor {t}")

        self.tenors: tuple[Decimal, ...] = tuple(p[0] for p in pairs)
        self.discount_factors: tuple[Decimal, ...] = tuple(p[1] for p in pairs)
        self.zero_rates: tuple[Decimal, ...] = tuple(
            DECIMAL_CTX.divide(-DECIMAL_CTX.ln(df), t) for t, df in pairs
        )
        self.interpolation = interpolation
        self._spline_coeffs = (
            _natural_cubic_spline(
                np.array([float(t) for t in self.tenors], dtype=np.float64),
                np.array([float(r) for r in self.zero_rates], dtype=np.float64),
            )
            if interpolation == InterpolationMethod.CUBIC_SPLINE and len(pairs) >= 3
            else None
        )

    def discount_factor(self, t: Decimal | float) -> Decimal:
        tau = t if isinstance(t, Decimal) else Decimal(str(t))
        if tau < ZERO:
            raise CurveError(f"Tenor must be non-negative, got {tau}")
        if tau == ZERO:
            return ONE

        if self.interpolation == InterpolationMethod.LOG_LINEAR_DF:
            if tau <= self.tenors[0]:
                return DECIMAL_CTX.exp(DECIMAL_CTX.multiply(-self.zero_rates[0], tau))
            if tau >= self.tenors[-1]:
                return DECIMAL_CTX.exp(DECIMAL_CTX.multiply(-self.zero_rates[-1], tau))
            for i in range(len(self.tenors) - 1):
                t0, t1 = self.tenors[i], self.tenors[i + 1]
                if t0 <= tau <= t1:
                    if tau == t0:
                        return self.discount_factors[i]
                    if tau == t1:
                        return self.discount_factors[i + 1]
                    w = DECIMAL_CTX.divide(DECIMAL_CTX.subtract(tau, t0), DECIMAL_CTX.subtract(t1, t0))
                    ln0 = DECIMAL_CTX.ln(self.discount_factors[i])
                    ln1 = DECIMAL_CTX.ln(self.discount_factors[i + 1])
                    return DECIMAL_CTX.exp(
                        DECIMAL_CTX.add(ln0, DECIMAL_CTX.multiply(w, DECIMAL_CTX.subtract(ln1, ln0)))
                    )

        return DECIMAL_CTX.exp(DECIMAL_CTX.multiply(-self.zero_rate(tau), tau))

    def zero_rate(self, t: Decimal | float) -> Decimal:
        tau = t if isinstance(t, Decimal) else Decimal(str(t))
        if tau < ZERO:
            raise CurveError(f"Tenor must be non-negative, got {tau}")
        if tau == ZERO:
            return self.zero_rates[0]
        if self.interpolation == InterpolationMethod.LOG_LINEAR_DF:
            return DECIMAL_CTX.divide(-DECIMAL_CTX.ln(self.discount_factor(tau)), tau)
        if tau <= self.tenors[0]:
            return self.zero_rates[0]
        if tau >= self.tenors[-1]:
            return self.zero_rates[-1]

        if self.interpolation == InterpolationMethod.CUBIC_SPLINE and self._spline_coeffs is not None:
            a, b, c, d = self._spline_coeffs
            tf = float(tau)
            knots = [float(k) for k in self.tenors]
            idx = next(i for i in range(len(knots) - 1) if knots[i] <= tf <= knots[i + 1])
            dx = tf - knots[idx]
            val = float(a[idx] + b[idx] * dx + c[idx] * dx * dx + d[idx] * dx * dx * dx)
            return Decimal(f"{val:.12f}")

        for i in range(len(self.tenors) - 1):
            t0, t1 = self.tenors[i], self.tenors[i + 1]
            if t0 <= tau <= t1:
                w = DECIMAL_CTX.divide(DECIMAL_CTX.subtract(tau, t0), DECIMAL_CTX.subtract(t1, t0))
                r0, r1 = self.zero_rates[i], self.zero_rates[i + 1]
                return DECIMAL_CTX.add(r0, DECIMAL_CTX.multiply(w, DECIMAL_CTX.subtract(r1, r0)))
        return self.zero_rates[-1]

    def instantaneous_forward_rate(
        self,
        t: Decimal | float,
        dt: Decimal = Decimal("0.0001"),
    ) -> Decimal:
        """Approximate instantaneous forward rate f(t) = -d/dt ln DF(t)."""
        tau = t if isinstance(t, Decimal) else Decimal(str(t))
        if tau < ZERO or dt <= ZERO:
            raise CurveError(f"Expected tau >= 0 and dt > 0, got tau={tau}, dt={dt}")
        if tau > dt:
            t_lo = DECIMAL_CTX.subtract(tau, dt)
            t_hi = DECIMAL_CTX.add(tau, dt)
            span = DECIMAL_CTX.multiply(Decimal("2"), dt)
        else:
            t_lo = tau
            t_hi = DECIMAL_CTX.add(tau, dt)
            span = dt
        ln_lo = DECIMAL_CTX.ln(self.discount_factor(t_lo))
        ln_hi = DECIMAL_CTX.ln(self.discount_factor(t_hi))
        return DECIMAL_CTX.divide(DECIMAL_CTX.subtract(ln_lo, ln_hi), span)


def _coupon_times(maturity: Decimal, frequency: int) -> list[Decimal]:
    dt = DECIMAL_CTX.divide(ONE, Decimal(frequency))
    times: list[Decimal] = []
    cur = maturity
    while cur > Decimal("1e-9"):
        times.append(cur)
        cur = DECIMAL_CTX.subtract(cur, dt)
    times.reverse()
    return times


def _solve_first_par_bond(pay_times: list[Decimal], coupon: Decimal, t_mat: Decimal) -> Decimal:
    def err(r_flat: Decimal) -> Decimal:
        pv = ZERO
        for pt in pay_times:
            cf = coupon if pt < t_mat else DECIMAL_CTX.add(ONE, coupon)
            pv = DECIMAL_CTX.add(pv, DECIMAL_CTX.multiply(cf, DECIMAL_CTX.exp(DECIMAL_CTX.multiply(-r_flat, pt))))
        return DECIMAL_CTX.subtract(pv, ONE)

    r_opt = brent_root_decimal(err, Decimal("-0.20"), Decimal("1.50"))
    return DECIMAL_CTX.exp(DECIMAL_CTX.multiply(-r_opt, t_mat))


def _bootstrap_par_bond(
    inst: CurveInstrument,
    known_tenors: list[Decimal],
    known_dfs: list[Decimal],
    interpolation: InterpolationMethod,
) -> Decimal:
    t_mat = inst.maturity_years
    coupon = DECIMAL_CTX.divide(inst.rate, Decimal(inst.frequency))
    pay_times = _coupon_times(t_mat, inst.frequency)
    if not known_tenors:
        return _solve_first_par_bond(pay_times, coupon, t_mat)

    last_t = known_tenors[-1]
    base_curve = ZeroCurve(known_tenors, known_dfs, interpolation=interpolation)
    known_pv = ZERO
    unknown: list[Decimal] = []
    for pt in pay_times[:-1]:
        if pt <= last_t:
            known_pv = DECIMAL_CTX.add(known_pv, DECIMAL_CTX.multiply(coupon, base_curve.discount_factor(pt)))
        else:
            unknown.append(pt)

    if not unknown:
        df = DECIMAL_CTX.divide(DECIMAL_CTX.subtract(ONE, known_pv), DECIMAL_CTX.add(ONE, coupon))
        if df <= ZERO:
            raise CurveError(f"Non-positive bootstrapped DF at {t_mat}: {df}")
        return df

    # Intermediate coupons sit beyond last_t; solve DF(t_mat) implicitly so interpolation
    # stays consistent across the gap.
    def par_residual(df_cand: Decimal) -> Decimal:
        cand = ZeroCurve(known_tenors + [t_mat], known_dfs + [df_cand], interpolation=interpolation)
        pv = known_pv
        for pt in unknown:
            pv = DECIMAL_CTX.add(pv, DECIMAL_CTX.multiply(coupon, cand.discount_factor(pt)))
        pv = DECIMAL_CTX.add(pv, DECIMAL_CTX.multiply(DECIMAL_CTX.add(ONE, coupon), df_cand))
        return DECIMAL_CTX.subtract(pv, ONE)

    return brent_root_decimal(par_residual, Decimal("1e-6"), Decimal("1.50"), tol=Decimal("1e-14"))


def bootstrap_zero_curve(
    instruments: list[CurveInstrument],
    interpolation: InterpolationMethod = InterpolationMethod.LINEAR_ZERO,
) -> ZeroCurve:
    """Sequentially strip zero discount factors from money-market deposits and par bonds."""
    if not instruments:
        raise CurveError("Cannot bootstrap curve from empty instrument list")

    known_tenors: list[Decimal] = []
    known_dfs: list[Decimal] = []
    for inst in sorted(instruments, key=lambda x: x.maturity_years):
        t_mat = inst.maturity_years
        if inst.instrument_type == "DEPOSIT" or inst.frequency == 0:
            denom = DECIMAL_CTX.add(ONE, DECIMAL_CTX.multiply(inst.rate, t_mat))
            if denom <= ZERO:
                raise CurveError(f"Invalid deposit rate {inst.rate} at tenor {t_mat}")
            df = DECIMAL_CTX.divide(ONE, denom)
        else:
            df = _bootstrap_par_bond(inst, known_tenors, known_dfs, interpolation)
        known_tenors.append(t_mat)
        known_dfs.append(df)

    return ZeroCurve(known_tenors, known_dfs, interpolation=interpolation)
