from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from bond_engine.conventions.business_day import BusinessDayConvention
from bond_engine.conventions.day_count import DECIMAL_CTX, DayCountConvention
from bond_engine.curve import (
    InterpolationMethod,
    ZeroCurve,
    bootstrap_zero_curve,
    fit_nelson_siegel,
    nelson_siegel_yield,
)
from bond_engine.market_data import (
    CurveFitRequest,
    CurvePoint,
    CurveResponse,
    HealthResponse,
    PriceRequest,
    PriceResponse,
    YieldRequest,
)
from bond_engine.pricing import PriceResult, price_from_yield, yield_from_price

app = FastAPI(
    title="Yubi High-Precision Bond Pricing Engine",
    version="1.0.0",
    description="Fixed-income valuation, YTM inversion, and yield-curve REST API.",
)


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(
    _request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Return HTTP 422 surfacing the offending field name for every validation failure."""
    formatted = []
    for err in exc.errors():
        loc = err.get("loc", ())
        field_parts = [str(part) for part in loc if part != "body"]
        field_name = ".".join(field_parts) if field_parts else "body"
        formatted.append(
            {
                "field": field_name,
                "loc": list(loc),
                "msg": err.get("msg", "Invalid value"),
                "type": err.get("type", "value_error"),
            }
        )
    return JSONResponse(status_code=422, content={"detail": formatted})


def _to_price_response(bond_id: str, settlement_date: object, res: PriceResult) -> PriceResponse:
    return PriceResponse(
        bond_id=bond_id,
        settlement_date=settlement_date,  # type: ignore[arg-type]
        dirty_price=f"{res.dirty_price:.10f}",
        clean_price=f"{res.clean_price:.10f}",
        accrued_interest=f"{res.accrued_interest:.10f}",
        yield_to_maturity=f"{res.yield_to_maturity:.12f}",
        macaulay_duration=f"{res.macaulay_duration:.10f}",
        modified_duration=f"{res.modified_duration:.10f}",
        dv01=f"{res.dv01:.10f}",
        convexity=f"{res.convexity:.10f}",
        remaining_cashflows=res.remaining_cashflows,
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service liveness status and engine version."""
    return HealthResponse(status="ok", version="1.0.0")


@app.get("/conventions")
def list_conventions() -> dict[str, list[str]]:
    """Return supported day-count and business-day conventions."""
    return {
        "day_count": [c.value for c in DayCountConvention],
        "business_day": [b.value for b in BusinessDayConvention],
    }


@app.post("/price", response_model=PriceResponse)
def price_bond(req: PriceRequest) -> PriceResponse:
    """Compute clean/dirty price, accrued interest, and Greeks from yield (or price quote)."""
    try:
        if req.yield_to_maturity is not None:
            res = price_from_yield(req.bond, req.settlement_date, req.yield_to_maturity)
        else:
            res = yield_from_price(
                req.bond,
                req.settlement_date,
                clean_price=req.clean_price,
                dirty_price=req.dirty_price,
            )
    except ValueError as exc:
        field_name = "yield_to_maturity" if req.yield_to_maturity is not None else "clean_price"
        raise HTTPException(
            status_code=422,
            detail=[{"field": field_name, "msg": str(exc)}],
        ) from exc

    return _to_price_response(req.bond.bond_id, req.settlement_date, res)


@app.post("/yield", response_model=PriceResponse)
def yield_bond(req: YieldRequest) -> PriceResponse:
    """Invert clean_price into yield-to-maturity, Macaulay/Modified duration, and convexity."""
    try:
        res = yield_from_price(req.bond, req.settlement_date, clean_price=req.clean_price)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=[{"field": "clean_price", "msg": str(exc)}],
        ) from exc

    return _to_price_response(req.bond.bond_id, req.settlement_date, res)


@app.post("/curve", response_model=CurveResponse)
def build_curve(req: CurveFitRequest) -> CurveResponse:
    """Bootstrap a zero-coupon curve or calibrate a Nelson-Siegel parametric curve."""
    try:
        interp = InterpolationMethod(req.interpolation)
        curve: ZeroCurve = bootstrap_zero_curve(req.instruments, interpolation=interp)

        if req.method == "BOOTSTRAP":
            points = [
                CurvePoint(
                    tenor_years=str(t),
                    zero_rate=f"{curve.zero_rate(t):.10f}",
                    discount_factor=f"{curve.discount_factor(t):.12f}",
                )
                for t in req.query_tenors
            ]
            return CurveResponse(
                method=req.method,
                interpolation=interp.value,
                nelson_siegel_params=None,
                points=points,
            )

        params = fit_nelson_siegel(list(curve.tenors), list(curve.zero_rates))
        points = []
        for t in req.query_tenors:
            yr = nelson_siegel_yield(t, params)
            df = DECIMAL_CTX.exp(DECIMAL_CTX.multiply(-yr, t))
            points.append(
                CurvePoint(
                    tenor_years=str(t),
                    zero_rate=f"{yr:.10f}",
                    discount_factor=f"{df:.12f}",
                )
            )
        return CurveResponse(
            method=req.method,
            interpolation=interp.value,
            nelson_siegel_params={
                "beta0": f"{params.beta0:.10f}",
                "beta1": f"{params.beta1:.10f}",
                "beta2": f"{params.beta2:.10f}",
                "tau": f"{params.tau:.10f}",
            },
            points=points,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=[{"field": "instruments", "msg": str(exc)}],
        ) from exc
