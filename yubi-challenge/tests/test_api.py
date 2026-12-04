from __future__ import annotations

from decimal import Decimal
from fastapi.testclient import TestClient

from bond_engine.api import app

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "version": "1.0.0"}


def test_conventions_and_yield_out_of_bracket_422() -> None:
    conv_resp = client.get("/conventions")
    assert conv_resp.status_code == 200
    body = conv_resp.json()
    assert "ACT/ACT_ICMA" in body["day_count"]
    assert "MODIFIED_FOLLOWING" in body["business_day"]

    # Clean price far above undiscounted max exceeds [-0.99, 5.0] bracket -> 422 on clean_price
    bad_y = client.post(
        "/yield",
        json={
            "bond": {
                "bond_id": "BRACKET-ERR",
                "issue_date": "2024-01-15",
                "maturity_date": "2028-01-15",
                "coupon_rate": "0.05",
                "face_value": "100.00",
                "frequency": 2,
                "day_count": "ACT/ACT_ICMA",
            },
            "settlement": "2026-06-15",
            "clean_price": "9999999.00",
        },
    )
    assert bad_y.status_code == 422
    assert bad_y.json()["detail"][0]["field"] == "clean_price"


def test_price_and_yield_endpoints_round_trip() -> None:
    bond_payload = {
        "bond_id": "API-GSEC-2034",
        "issuer": "Government of India",
        "issue_date": "2024-04-15",
        "maturity_date": "2034-04-15",
        "coupon_rate": "0.0718",
        "face_value": "100.00",
        "frequency": 2,
        "day_count": "ACT/ACT_ICMA",
        "business_day_convention": "MODIFIED_FOLLOWING",
        "stub_type": "SHORT_FRONT",
        "end_of_month": True,
    }
    resp_price = client.post(
        "/price",
        json={
            "bond": bond_payload,
            "settlement": "2026-06-15",
            "ytm": "0.0685",
        },
    )
    assert resp_price.status_code == 200
    p_data = resp_price.json()
    assert Decimal(p_data["dirty_price"]) > Decimal(p_data["clean_price"])
    assert Decimal(p_data["accrued_interest"]) > Decimal("0")

    resp_yield = client.post(
        "/yield",
        json={
            "bond": bond_payload,
            "settlement": "2026-06-15",
            "clean_price": p_data["clean_price"],
        },
    )
    assert resp_yield.status_code == 200
    y_data = resp_yield.json()
    assert abs(Decimal(y_data["yield_to_maturity"]) - Decimal("0.0685")) < Decimal("1e-10")
    assert Decimal(y_data["macaulay_duration"]) > Decimal(y_data["modified_duration"]) > Decimal("0")
    assert Decimal(y_data["convexity"]) > Decimal("0")


def test_validation_422_returns_offending_field_name() -> None:
    bond_payload = {
        "bond_id": "API-BAD",
        "issue_date": "2024-04-15",
        "maturity_date": "2034-04-15",
        "coupon_rate": "0.0718",
        "face_value": "-100.00",
        "frequency": 2,
        "day_count": "ACT/ACT_ICMA",
    }
    resp_neg_face = client.post(
        "/price",
        json={"bond": bond_payload, "settlement": "2026-06-15", "ytm": "0.0685"},
    )
    assert resp_neg_face.status_code == 422
    assert any(err["field"] == "bond.face_value" for err in resp_neg_face.json()["detail"])

    bond_payload["face_value"] = "100.00"
    resp_bad_yield = client.post(
        "/yield",
        json={"bond": bond_payload, "settlement": "2026-06-15", "clean_price": "-5.00"},
    )
    assert resp_bad_yield.status_code == 422
    assert any(err["field"] == "clean_price" for err in resp_bad_yield.json()["detail"])

    resp_ambiguous = client.post(
        "/price",
        json={
            "bond": bond_payload,
            "settlement_date": "2026-06-15",
            "yield_to_maturity": "0.0685",
            "clean_price": "101.00",
        },
    )
    assert resp_ambiguous.status_code == 422


def test_curve_endpoint_bootstrap_and_nelson_siegel() -> None:
    instruments = [
        {"instrument_id": "D3M", "instrument_type": "DEPOSIT", "maturity_years": "0.25", "rate": "0.0615", "frequency": 0, "day_count": "ACT/365"},
        {"instrument_id": "D1Y", "instrument_type": "DEPOSIT", "maturity_years": "1.00", "rate": "0.0645", "frequency": 0, "day_count": "ACT/365"},
        {"instrument_id": "P2Y", "instrument_type": "PAR_BOND", "maturity_years": "2.00", "rate": "0.0660", "frequency": 2, "day_count": "ACT/ACT_ICMA"},
        {"instrument_id": "P5Y", "instrument_type": "PAR_BOND", "maturity_years": "5.00", "rate": "0.0690", "frequency": 2, "day_count": "ACT/ACT_ICMA"},
        {"instrument_id": "P10Y", "instrument_type": "PAR_BOND", "maturity_years": "10.00", "rate": "0.0720", "frequency": 2, "day_count": "ACT/ACT_ICMA"},
    ]

    r_boot = client.post(
        "/curve",
        json={
            "method": "BOOTSTRAP",
            "interpolation": "CUBIC_SPLINE",
            "instruments": instruments,
            "query_tenors": ["0.5", "2", "5", "10"],
        },
    )
    assert r_boot.status_code == 200
    assert r_boot.json()["nelson_siegel_params"] is None
    assert len(r_boot.json()["points"]) == 4

    r_ns = client.post(
        "/curve",
        json={
            "method": "NELSON_SIEGEL",
            "interpolation": "LOG_LINEAR_DF",
            "instruments": instruments,
            "query_tenors": ["1", "5", "10"],
        },
    )
    assert r_ns.status_code == 200
    ns_body = r_ns.json()
    assert ns_body["nelson_siegel_params"] is not None
    assert len(ns_body["points"]) == 3
