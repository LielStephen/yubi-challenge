from __future__ import annotations

from datetime import date
from decimal import Decimal
import json
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import time

import numpy as np

from bond_engine.cashflows import Cashflow, accrued_interest, generate_cashflows
from bond_engine.conventions.business_day import BusinessDayConvention
from bond_engine.conventions.day_count import DECIMAL_CTX, ONE, ZERO, DayCountConvention
from bond_engine.conventions.schedule import StubType
from bond_engine.curve import InterpolationMethod, bootstrap_zero_curve, fit_nelson_siegel
from bond_engine.market_data import Bond, CurveInstrument
from bond_engine.pricing import clean_price, price_batch_numpy

CORE_CONVENTIONS: tuple[DayCountConvention, ...] = (
    DayCountConvention.ACT_ACT_ICMA,
    DayCountConvention.THIRTY_360,
    DayCountConvention.ACT_365,
    DayCountConvention.ACT_360,
)


def _naive_pure_python_clean_price(bond: Bond, settlement_date: date, ytm: Decimal) -> Decimal:
    """Naive pure-Python baseline (no numpy): duplicate schedule builds + pure Decimal.power."""
    cfs = generate_cashflows(bond, settlement_date)
    ai = accrued_interest(bond, settlement_date)
    f = Decimal(bond.frequency)
    base = DECIMAL_CTX.add(ONE, DECIMAL_CTX.divide(ytm, f))
    dirty = ZERO
    for cf in cfs:
        exponent = DECIMAL_CTX.multiply(-f, cf.time_years)
        df = DECIMAL_CTX.power(base, exponent)
        dirty = DECIMAL_CTX.add(dirty, DECIMAL_CTX.multiply(cf.total_amount, df))
    return DECIMAL_CTX.subtract(dirty, ai)


def generate_synthetic_portfolio(
    num_bonds: int = 100_000,
    seed: int = 20261204,
) -> tuple[list[Bond], list[Decimal], dict[str, int]]:
    """Generate 100,000 synthetic bonds evenly across the 4 core conventions."""
    rng = random.Random(seed)
    freqs = (1, 2, 4)
    issue_dates = (
        date(2023, 1, 15),
        date(2023, 7, 15),
        date(2024, 2, 29),
        date(2024, 6, 15),
        date(2025, 1, 31),
    )

    templates: list[Bond] = []
    for t_idx in range(1200):
        conv = CORE_CONVENTIONS[t_idx % len(CORE_CONVENTIONS)]
        freq = freqs[(t_idx // 4) % len(freqs)]
        issue = issue_dates[(t_idx // 12) % len(issue_dates)]
        term_years = 5 + (t_idx % 12)
        mat_year = issue.year + term_years
        mat_day = 28 if (issue.month == 2 and issue.day == 29 and mat_year % 4 != 0) else issue.day
        maturity = date(mat_year, issue.month, mat_day)
        cpn = (Decimal(rng.randint(250, 1150)) / Decimal(10000)).quantize(Decimal("0.0001"))
        templates.append(
            Bond(
                bond_id=f"TPL-{t_idx:04d}",
                issuer="Yubi Synthetic Benchmark",
                issue_date=issue,
                maturity_date=maturity,
                coupon_rate=cpn,
                face_value=Decimal("100.00"),
                frequency=freq,
                day_count=conv,
                business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
                stub_type=StubType.SHORT_FRONT,
                end_of_month=True,
            )
        )

    bonds: list[Bond] = []
    yields: list[Decimal] = []
    conv_counts: dict[str, int] = {c.value: 0 for c in CORE_CONVENTIONS}
    for i in range(num_bonds):
        b = templates[i % len(templates)]
        bonds.append(b)
        conv_counts[b.day_count.value] += 1
        y = (Decimal(rng.randint(150, 1350)) / Decimal(10000)).quantize(Decimal("0.0001"))
        yields.append(y)

    return bonds, yields, conv_counts


def _percentile_us(sorted_ns: list[int], q: float) -> float:
    n = len(sorted_ns)
    idx = min(n - 1, max(0, int(q * (n - 1))))
    return round(sorted_ns[idx] / 1000.0, 3)


def _compute_stats(latencies_ns: list[int], total_wall_ns: int, num_ops: int) -> dict[str, float]:
    sorted_ns = sorted(latencies_ns)
    wall_sec = total_wall_ns / 1e9
    return {
        "wall_time_sec": round(wall_sec, 4),
        "throughput_bonds_per_sec": round(num_ops / wall_sec, 2),
        "mean_us": round(statistics.mean(sorted_ns) / 1000.0, 3),
        "p50_us": _percentile_us(sorted_ns, 0.50),
        "p95_us": _percentile_us(sorted_ns, 0.95),
        "p99_us": _percentile_us(sorted_ns, 0.99),
    }


def _prepare_numpy_matrices(
    bonds: list[Bond],
    yields: list[Decimal],
    settlement_date: date,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    t0 = time.perf_counter_ns()
    cache: dict[str, tuple[list[Cashflow], Decimal]] = {}
    max_cfs = 0
    for b in bonds:
        if b.bond_id not in cache:
            cfs = generate_cashflows(b, settlement_date)
            ai = accrued_interest(b, settlement_date)
            cache[b.bond_id] = (cfs, ai)
            if len(cfs) > max_cfs:
                max_cfs = len(cfs)

    n = len(bonds)
    cf_mat = np.zeros((n, max_cfs), dtype=np.float64)
    t_mat = np.zeros((n, max_cfs), dtype=np.float64)
    ai_vec = np.zeros(n, dtype=np.float64)
    y_vec = np.array([float(y) for y in yields], dtype=np.float64)
    f_vec = np.empty(n, dtype=np.float64)

    tpl_arrays: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    for bid, (cfs, ai) in cache.items():
        m = len(cfs)
        c_row = np.zeros(max_cfs, dtype=np.float64)
        t_row = np.zeros(max_cfs, dtype=np.float64)
        c_row[:m] = [float(c.total_amount) for c in cfs]
        t_row[:m] = [float(c.time_years) for c in cfs]
        tpl_arrays[bid] = (c_row, t_row, float(ai))

    for i, b in enumerate(bonds):
        c_row, t_row, ai_f = tpl_arrays[b.bond_id]
        cf_mat[i] = c_row
        t_mat[i] = t_row
        ai_vec[i] = ai_f
        f_vec[i] = float(b.frequency)

    prep_ms = round((time.perf_counter_ns() - t0) / 1e6, 2)
    return cf_mat, t_mat, ai_vec, y_vec, f_vec, prep_ms


def _measure_curve_cold_start_ms() -> float:
    instruments = [
        CurveInstrument(instrument_id="D3M", instrument_type="DEPOSIT", maturity_years=Decimal("0.25"), rate=Decimal("0.0615"), frequency=0),
        CurveInstrument(instrument_id="D6M", instrument_type="DEPOSIT", maturity_years=Decimal("0.50"), rate=Decimal("0.0630"), frequency=0),
        CurveInstrument(instrument_id="D1Y", instrument_type="DEPOSIT", maturity_years=Decimal("1.00"), rate=Decimal("0.0645"), frequency=0),
        CurveInstrument(instrument_id="P2Y", instrument_type="PAR_BOND", maturity_years=Decimal("2.00"), rate=Decimal("0.0660"), frequency=2),
        CurveInstrument(instrument_id="P3Y", instrument_type="PAR_BOND", maturity_years=Decimal("3.00"), rate=Decimal("0.0672"), frequency=2),
        CurveInstrument(instrument_id="P5Y", instrument_type="PAR_BOND", maturity_years=Decimal("5.00"), rate=Decimal("0.0690"), frequency=2),
        CurveInstrument(instrument_id="P7Y", instrument_type="PAR_BOND", maturity_years=Decimal("7.00"), rate=Decimal("0.0705"), frequency=2),
        CurveInstrument(instrument_id="P10Y", instrument_type="PAR_BOND", maturity_years=Decimal("10.00"), rate=Decimal("0.0720"), frequency=2),
    ]
    t0 = time.perf_counter_ns()
    curve = bootstrap_zero_curve(instruments, interpolation=InterpolationMethod.LINEAR_ZERO)
    _ = fit_nelson_siegel(list(curve.tenors), list(curve.zero_rates))
    return round((time.perf_counter_ns() - t0) / 1e6, 3)


def run_benchmark(
    num_bonds: int = 100_000,
    settlement_date: date = date(2026, 6, 15),
    output_path: Path = Path("benchmarks/results.json"),
) -> dict[str, object]:
    """Benchmark clean_price over 100,000 bonds across 4 conventions vs naive pure-Python baseline."""
    bonds, yields, conv_counts = generate_synthetic_portfolio(num_bonds=num_bonds)
    curve_cold_start_ms = _measure_curve_cold_start_ms()

    # 1. Naive pure-Python baseline (no numpy) on a 10,000-bond stratified sample
    baseline_n = min(10_000, num_bonds)
    naive_lats: list[int] = []
    t_naive_start = time.perf_counter_ns()
    for i in range(baseline_n):
        t0 = time.perf_counter_ns()
        _naive_pure_python_clean_price(bonds[i], settlement_date, yields[i])
        naive_lats.append(time.perf_counter_ns() - t0)
    naive_wall_ns = time.perf_counter_ns() - t_naive_start
    naive_stats = _compute_stats(naive_lats, naive_wall_ns, baseline_n)

    # 2. Engine clean_price scalar loop across all 100,000 bonds
    eng_lats: list[int] = []
    sample_prices: list[Decimal] = []
    t_eng_start = time.perf_counter_ns()
    for i in range(num_bonds):
        t0 = time.perf_counter_ns()
        cp = clean_price(bonds[i], settlement_date, yields[i])
        eng_lats.append(time.perf_counter_ns() - t0)
        if i < 1000:
            sample_prices.append(cp)
    eng_wall_ns = time.perf_counter_ns() - t_eng_start
    eng_stats = _compute_stats(eng_lats, eng_wall_ns, num_bonds)

    # 3. Vectorized NumPy batch pricing across all 100,000 bonds
    cf_mat, t_mat, ai_vec, y_vec, f_vec, prep_ms = _prepare_numpy_matrices(
        bonds, yields, settlement_date
    )
    chunk = 1000
    vec_per_bond_ns: list[int] = []
    max_vs_scalar_err = 0.0
    t_vec_start = time.perf_counter_ns()
    for start in range(0, num_bonds, chunk):
        end = min(num_bonds, start + chunk)
        t0 = time.perf_counter_ns()
        _, clean_arr, _ = price_batch_numpy(
            cf_mat[start:end],
            t_mat[start:end],
            ai_vec[start:end],
            y_vec[start:end],
            f_vec[start:end],
        )
        dt_ns = time.perf_counter_ns() - t0
        per_bond = dt_ns // (end - start)
        vec_per_bond_ns.extend([per_bond] * (end - start))
        if start == 0:
            for j in range(end):
                err = abs(clean_arr[j] - float(sample_prices[j]))
                if err > max_vs_scalar_err:
                    max_vs_scalar_err = err
    vec_wall_ns = time.perf_counter_ns() - t_vec_start
    vec_stats = _compute_stats(vec_per_bond_ns, vec_wall_ns, num_bonds)

    naive_tps = naive_stats["throughput_bonds_per_sec"]
    eng_speedup = round(eng_stats["throughput_bonds_per_sec"] / naive_tps, 2)
    vec_speedup = round(vec_stats["throughput_bonds_per_sec"] / naive_tps, 2)

    results: dict[str, object] = {
        "metadata": {
            "num_bonds": num_bonds,
            "baseline_sample_size": baseline_n,
            "settlement_date": settlement_date.isoformat(),
            "conventions": conv_counts,
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count() or 1,
        },
        "curve_bootstrap_cold_start_ms": curve_cold_start_ms,
        "naive_pure_python_baseline": naive_stats,
        "clean_price_scalar_engine": {
            **eng_stats,
            "speedup_vs_naive": eng_speedup,
        },
        "vectorized_numpy_engine": {
            **vec_stats,
            "matrix_prep_ms": prep_ms,
            "speedup_vs_naive": vec_speedup,
            "max_abs_diff_vs_scalar": float(f"{max_vs_scalar_err:.3e}"),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    return results


def _print_markdown_table(results: dict[str, object]) -> None:
    meta = results["metadata"]
    naive = results["naive_pure_python_baseline"]
    eng = results["clean_price_scalar_engine"]
    vec = results["vectorized_numpy_engine"]
    cold_ms = results["curve_bootstrap_cold_start_ms"]

    assert isinstance(meta, dict)
    assert isinstance(naive, dict)
    assert isinstance(eng, dict)
    assert isinstance(vec, dict)

    print(
        f"\n### Bond Pricing Benchmark ({meta['num_bonds']:,} bonds across 4 conventions, Python {meta['python_version']})\n"
    )
    print(
        "Conventions: " + ", ".join(f"`{k}`={v}" for k, v in meta["conventions"].items()) + "\n"
    )
    print("| Engine | Bonds | Wall (s) | Throughput (bonds/s) | p50 (us) | p95 (us) | p99 (us) | Speedup |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    print(
        f"| Naive Pure-Python (Decimal) | {meta['baseline_sample_size']:,} | "
        f"{naive['wall_time_sec']:.4f} | {naive['throughput_bonds_per_sec']:,.2f} | "
        f"{naive['p50_us']:.2f} | {naive['p95_us']:.2f} | {naive['p99_us']:.2f} | 1.00x |"
    )
    print(
        f"| Engine Scalar `clean_price` | {meta['num_bonds']:,} | "
        f"{eng['wall_time_sec']:.4f} | {eng['throughput_bonds_per_sec']:,.2f} | "
        f"{eng['p50_us']:.2f} | {eng['p95_us']:.2f} | {eng['p99_us']:.2f} | "
        f"{eng['speedup_vs_naive']:.2f}x |"
    )
    print(
        f"| Engine Vectorized NumPy | {meta['num_bonds']:,} | "
        f"{vec['wall_time_sec']:.4f} | {vec['throughput_bonds_per_sec']:,.2f} | "
        f"{vec['p50_us']:.2f} | {vec['p95_us']:.2f} | {vec['p99_us']:.2f} | "
        f"{vec['speedup_vs_naive']:.2f}x |"
    )
    print(
        f"\n- Cold-start curve bootstrap + Nelson-Siegel fit (8 tenors): `{cold_ms} ms`"
    )
    print(
        f"- Vectorized matrix prep: `{vec['matrix_prep_ms']} ms` | "
        f"max `|clean_numpy - clean_scalar|`: `{vec['max_abs_diff_vs_scalar']:.3e}`"
    )
    print("- Results written to `benchmarks/results.json`")


def main() -> int:
    results = run_benchmark(num_bonds=100_000)
    _print_markdown_table(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
