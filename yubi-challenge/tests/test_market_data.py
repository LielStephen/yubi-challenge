from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

from pydantic import ValidationError
import pytest
from typer.testing import CliRunner

from bond_engine.cli import app
from bond_engine.market_data import (
    Bond,
    MarketDataError,
    MarketSnapshot,
    load_bonds_csv,
    load_curve_csv,
    load_market_snapshot,
)

HEADER = (
    "bond_id,issuer,issue_date,maturity_date,coupon_rate,face_value,"
    "frequency,day_count,business_day_convention,stub_type,end_of_month,market_yield\n"
)


def test_malformed_csv_row_names_row_and_column(tmp_path: Path) -> None:
    p = tmp_path / "malformed.csv"
    p.write_text(
        HEADER + "B1,Issuer,2024-01-15,2028-01-15,0.07\n",
        encoding="utf-8",
    )
    with pytest.raises(MarketDataError, match=r"Row 2, column 'face_value': malformed CSV row"):
        load_bonds_csv(p)


def test_nan_values_rejected_with_exact_location(tmp_path: Path) -> None:
    p_yield = tmp_path / "nan_yield.csv"
    p_yield.write_text(
        HEADER
        + "B1,Issuer,2024-01-15,2028-01-15,0.07,100.00,2,ACT/ACT_ICMA,MODIFIED_FOLLOWING,SHORT_FRONT,true,NaN\n",
        encoding="utf-8",
    )
    with pytest.raises(MarketDataError, match=r"Row 2, column 'market_yield': value must be finite"):
        load_bonds_csv(p_yield)

    p_cpn = tmp_path / "nan_cpn.csv"
    p_cpn.write_text(
        HEADER
        + "B1,Issuer,2024-01-15,2028-01-15,NaN,100.00,2,ACT/ACT_ICMA,MODIFIED_FOLLOWING,SHORT_FRONT,true,0.07\n",
        encoding="utf-8",
    )
    with pytest.raises(MarketDataError, match=r"Row 2, column 'coupon_rate': .*must be finite"):
        load_bonds_csv(p_cpn)


def test_negative_face_value_rejected(tmp_path: Path) -> None:
    p = tmp_path / "neg_face.csv"
    p.write_text(
        HEADER
        + "B1,Issuer,2024-01-15,2028-01-15,0.07,-100.00,2,ACT/ACT_ICMA,MODIFIED_FOLLOWING,SHORT_FRONT,true,0.07\n",
        encoding="utf-8",
    )
    with pytest.raises(MarketDataError, match=r"Row 2, column 'face_value': Input should be greater than 0"):
        load_bonds_csv(p)

    with pytest.raises(ValidationError, match="greater than 0"):
        Bond(
            bond_id="B-NEG",
            issue_date=date(2024, 1, 15),
            maturity_date=date(2028, 1, 15),
            coupon_rate=Decimal("0.07"),
            face_value=Decimal("-50"),
        )


def test_missing_required_column_rejected(tmp_path: Path) -> None:
    p = tmp_path / "missing_col.csv"
    p.write_text(
        "bond_id,issuer,issue_date,maturity_date\nB1,Issuer,2024-01-15,2028-01-15\n",
        encoding="utf-8",
    )
    with pytest.raises(MarketDataError, match=r"missing required column\(s\): coupon_rate"):
        load_bonds_csv(p)


def test_settlement_after_maturity_rejected(tmp_path: Path) -> None:
    p = tmp_path / "expired.csv"
    p.write_text(
        HEADER
        + "B-EXP,Issuer,2022-01-15,2025-01-15,0.07,100.00,2,ACT/ACT_ICMA,MODIFIED_FOLLOWING,SHORT_FRONT,true,0.07\n",
        encoding="utf-8",
    )
    with pytest.raises(
        MarketDataError,
        match=r"Row 2, column 'maturity_date': settlement_date 2026-06-15 must precede maturity_date 2025-01-15",
    ):
        load_bonds_csv(p, settlement_date=date(2026, 6, 15))

    bond = Bond(
        bond_id="B-EXP",
        issue_date=date(2022, 1, 15),
        maturity_date=date(2025, 1, 15),
        coupon_rate=Decimal("0.07"),
        face_value=Decimal("100.00"),
    )
    with pytest.raises(ValidationError, match="settlement_date 2026-06-15 must precede maturity_date 2025-01-15"):
        MarketSnapshot(settlement_date=date(2026, 6, 15), bonds=[bond])


def test_typer_cli_price_and_error_exit_code(tmp_path: Path) -> None:
    runner = CliRunner()
    out_csv = tmp_path / "prices.csv"
    res = runner.invoke(
        app,
        [
            "price",
            "--input",
            "data/sample/bonds.csv",
            "--curve",
            "data/sample/curve.csv",
            "--output",
            str(out_csv),
            "--settlement-date",
            "2026-06-15",
        ],
    )
    assert res.exit_code == 0, res.output
    assert out_csv.exists()
    lines = out_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 11  # header + 10 sample bonds

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text(HEADER + "B1,Issuer,2024-01-15,2028-01-15,0.07,-10,2,ACT/365,FOLLOWING,NONE,false,0.07\n", encoding="utf-8")
    res_err = runner.invoke(app, ["price", "--input", str(bad_csv)])
    assert res_err.exit_code != 0
    assert "Row 2, column 'face_value'" in res_err.output


def test_sample_csvs_load_cleanly() -> None:
    bonds = load_bonds_csv(Path("data/sample/bonds.csv"), settlement_date=date(2026, 6, 15))
    curve = load_curve_csv(Path("data/sample/curve.csv"))
    assert len(bonds) == 10
    assert len(curve) == 8


def test_load_market_snapshot_and_bad_curve_csv(tmp_path: Path) -> None:
    snap = load_market_snapshot(
        Path("data/sample/bonds.csv"),
        date(2026, 6, 15),
        Path("data/sample/curve.csv"),
    )
    assert len(snap.bonds) == 10
    assert len(snap.curve_instruments) == 8

    bad_curve = tmp_path / "bad_curve.csv"
    bad_curve.write_text("instrument_id,instrument_type\nD3M,DEPOSIT\n", encoding="utf-8")
    with pytest.raises(MarketDataError, match="missing required column"):
        load_curve_csv(bad_curve)
