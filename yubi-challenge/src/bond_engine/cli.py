from __future__ import annotations

import csv
from datetime import date
from decimal import Decimal
from pathlib import Path
import sys
import time
from typing import Optional

import typer

from bond_engine.curve import (
    CurveError,
    InterpolationMethod,
    bootstrap_zero_curve,
    fit_nelson_siegel,
    nelson_siegel_yield,
)
from bond_engine.market_data import (
    Bond,
    MarketDataError,
    MarketSnapshot,
    load_bonds_csv,
    load_curve_csv,
)
from bond_engine.pricing import PricingError, price_from_yield, yield_from_price

app = typer.Typer(help="High-precision fixed-income bond pricing and yield-curve CLI.")


@app.callback()
def _root() -> None:
    """Bond pricing engine CLI."""


@app.command("price")
def price_command(
    input_csv: Path = typer.Option(
        Path("data/sample/bonds.csv"),
        "--input",
        help="Path to input bonds CSV.",
    ),
    curve_csv: Optional[Path] = typer.Option(
        Path("data/sample/curve.csv"),
        "--curve",
        help="Optional path to curve instruments CSV.",
    ),
    output_csv: Optional[Path] = typer.Option(
        None,
        "--output",
        help="Optional path to write valued prices CSV.",
    ),
    settlement_date: str = typer.Option(
        "2026-06-15",
        "--settlement-date",
        help="Valuation settlement date (YYYY-MM-DD).",
    ),
) -> None:
    """Price bonds from CSV, verify round-trip accuracy, and optionally write output CSV."""
    t0 = time.perf_counter()
    try:
        settle = date.fromisoformat(settlement_date)
    except ValueError as exc:
        typer.echo(f"Error: invalid --settlement-date {settlement_date!r}: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    try:
        bond_rows = load_bonds_csv(input_csv, settlement_date=settle)
        curve_instruments = load_curve_csv(curve_csv) if curve_csv is not None else []
        MarketSnapshot(
            settlement_date=settle,
            bonds=[b for b, _ in bond_rows],
            curve_instruments=curve_instruments,
        )
    except (MarketDataError, ValueError) as exc:
        typer.echo(f"Input validation failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Settlement Date: {settle.isoformat()} | Bonds Loaded: {len(bond_rows)}")
    header = (
        f"{'BOND_ID':<18} {'CONVENTION':<13} {'YTM(%)':>8} {'CLEAN':>12} "
        f"{'ACCRUED':>10} {'DIRTY':>12} {'MOD_DUR':>9} {'DV01':>10} {'CONVEX':>9} {'RT_ERR':>11}"
    )
    typer.echo(header)
    typer.echo("-" * len(header))

    output_rows: list[dict[str, str]] = []
    max_rt_err = Decimal("0")
    try:
        for bond, ytm in bond_rows:
            res = price_from_yield(bond, settle, ytm)
            rt = yield_from_price(bond, settle, clean_price=res.clean_price)
            rt_err = abs(rt.clean_price - res.clean_price)
            if rt_err > max_rt_err:
                max_rt_err = rt_err

            typer.echo(
                f"{bond.bond_id:<18} {bond.day_count.value:<13} "
                f"{(ytm * Decimal('100')):>8.4f} {res.clean_price:>12.6f} "
                f"{res.accrued_interest:>10.6f} {res.dirty_price:>12.6f} "
                f"{res.modified_duration:>9.5f} {res.dv01:>10.6f} "
                f"{res.convexity:>9.4f} {rt_err:>11.2e}"
            )
            output_rows.append(
                {
                    "bond_id": bond.bond_id,
                    "day_count": bond.day_count.value,
                    "frequency": str(bond.frequency),
                    "ytm": f"{ytm:.8f}",
                    "clean_price": f"{res.clean_price:.8f}",
                    "accrued_interest": f"{res.accrued_interest:.8f}",
                    "dirty_price": f"{res.dirty_price:.8f}",
                    "macaulay_duration": f"{res.macaulay_duration:.8f}",
                    "modified_duration": f"{res.modified_duration:.8f}",
                    "dv01": f"{res.dv01:.8f}",
                    "convexity": f"{res.convexity:.8f}",
                    "round_trip_error": f"{rt_err:.2e}",
                }
            )
    except (PricingError, ValueError) as exc:
        typer.echo(f"Pricing failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if max_rt_err > Decimal("1e-10"):
        typer.echo(f"Round-trip tolerance exceeded: {max_rt_err}", err=True)
        raise typer.Exit(code=1)

    typer.echo(f"\nMax Round-Trip Error |P(y(P)) - P|: {max_rt_err:.2e} (threshold <= 1.00e-10)")

    if curve_instruments:
        try:
            curve = bootstrap_zero_curve(
                curve_instruments, interpolation=InterpolationMethod.LINEAR_ZERO
            )
            ns_params = fit_nelson_siegel(list(curve.tenors), list(curve.zero_rates))
            typer.echo(
                f"\nYield Curve ({len(curve_instruments)} instruments) | "
                f"Nelson-Siegel: beta0={ns_params.beta0:.6f}, beta1={ns_params.beta1:.6f}, "
                f"beta2={ns_params.beta2:.6f}, tau={ns_params.tau:.4f}"
            )
            typer.echo(f"{'TENOR(Y)':>8} {'BOOT_ZERO(%)':>14} {'NS_ZERO(%)':>12} {'DF(t)':>14}")
            for tenor in (Decimal("0.5"), Decimal("1"), Decimal("2"), Decimal("5"), Decimal("10")):
                zr = curve.zero_rate(tenor) * Decimal("100")
                ns_r = nelson_siegel_yield(tenor, ns_params) * Decimal("100")
                df = curve.discount_factor(tenor)
                typer.echo(f"{tenor:>8} {zr:>14.6f} {ns_r:>12.6f} {df:>14.10f}")
        except (CurveError, ValueError) as exc:
            typer.echo(f"Curve fitting failed: {exc}", err=True)
            raise typer.Exit(code=1) from exc

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(output_rows[0].keys())
        with output_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(output_rows)
        typer.echo(f"\nWrote {len(output_rows)} priced rows to {output_csv}")

    elapsed = time.perf_counter() - t0
    typer.echo(f"Completed in {elapsed:.4f}s")


def main() -> int:
    app()
    return 0


if __name__ == "__main__":
    sys.exit(main())
