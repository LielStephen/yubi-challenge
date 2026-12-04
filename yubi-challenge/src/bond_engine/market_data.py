from __future__ import annotations

import csv
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from bond_engine.conventions.business_day import BusinessDayConvention
from bond_engine.conventions.day_count import DECIMAL_CTX, DayCountConvention
from bond_engine.conventions.schedule import StubType


class MarketDataError(ValueError):
    """Raised when market-data CSV rows, columns, or schemas fail validation."""


def _to_finite_decimal(value: Any, field_name: str) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be boolean")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid decimal for {field_name}: {value!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return DECIMAL_CTX.plus(dec)


class BondSpec(BaseModel):
    """Data-driven fixed-rate or zero-coupon bond specification."""

    model_config = ConfigDict(frozen=True)

    bond_id: str = Field(min_length=1)
    issuer: str = Field(default="UNKNOWN", min_length=1)
    issue_date: date
    maturity_date: date
    coupon_rate: Decimal = Field(ge=Decimal("0"))
    face_value: Decimal = Field(default=Decimal("100.00"), gt=Decimal("0"))
    frequency: int = Field(default=2)
    day_count: DayCountConvention = Field(default=DayCountConvention.ACT_ACT_ICMA)
    business_day_convention: BusinessDayConvention = Field(
        default=BusinessDayConvention.MODIFIED_FOLLOWING
    )
    stub_type: StubType = Field(default=StubType.SHORT_FRONT)
    end_of_month: bool = Field(default=True)
    ex_dividend_days: int = Field(default=0, ge=0)

    @field_validator("coupon_rate", "face_value", mode="before")
    @classmethod
    def _parse_dec(cls, v: Any, info: Any) -> Decimal:
        return _to_finite_decimal(v, info.field_name)

    @field_validator("frequency")
    @classmethod
    def _validate_freq(cls, v: int) -> int:
        if v not in (1, 2, 4, 12):
            raise ValueError(f"frequency must be in {{1, 2, 4, 12}}, got {v}")
        return v

    @model_validator(mode="after")
    def _validate_dates_and_coupon(self) -> BondSpec:
        if self.maturity_date <= self.issue_date:
            raise ValueError(
                f"maturity_date {self.maturity_date} must be after issue_date {self.issue_date}"
            )
        if (self.maturity_date - self.issue_date).days > 36600:
            raise ValueError(
                f"Bond maturity exceeds maximum supported tenor of 100 years: "
                f"{self.issue_date} -> {self.maturity_date}"
            )
        return self


Bond = BondSpec


class CurveInstrument(BaseModel):
    """Market instrument used to bootstrap a zero-coupon discount curve."""

    model_config = ConfigDict(frozen=True)

    instrument_id: str = Field(min_length=1)
    instrument_type: Literal["DEPOSIT", "PAR_BOND"]
    maturity_years: Decimal = Field(gt=Decimal("0"))
    rate: Decimal
    frequency: int = Field(default=2)
    day_count: DayCountConvention = Field(default=DayCountConvention.ACT_ACT_ICMA)

    @field_validator("maturity_years", "rate", mode="before")
    @classmethod
    def _parse_dec(cls, v: Any, info: Any) -> Decimal:
        return _to_finite_decimal(v, info.field_name)

    @field_validator("frequency")
    @classmethod
    def _validate_freq(cls, v: int) -> int:
        if v not in (0, 1, 2, 4, 12):
            raise ValueError(f"frequency must be in {{0, 1, 2, 4, 12}}, got {v}")
        return v


class CurvePoint(BaseModel):
    """Evaluated yield-curve point carrying tenor, zero rate, and discount factor."""

    model_config = ConfigDict(frozen=True)

    tenor_years: str
    zero_rate: str
    discount_factor: str


class MarketSnapshot(BaseModel):
    """Consistent valuation snapshot pairing settlement date, bonds, and curve instruments."""

    model_config = ConfigDict(frozen=True)

    settlement_date: date
    bonds: list[Bond] = Field(min_length=1)
    curve_instruments: list[CurveInstrument] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_settlement_bounds(self) -> MarketSnapshot:
        for bond in self.bonds:
            if self.settlement_date >= bond.maturity_date:
                raise ValueError(
                    f"Bond '{bond.bond_id}': settlement_date {self.settlement_date} "
                    f"must precede maturity_date {bond.maturity_date}"
                )
        return self


class PriceRequest(BaseModel):
    """API request payload for bond pricing or yield-to-maturity inversion."""

    model_config = ConfigDict(frozen=True, populate_by_name=True)

    bond: BondSpec
    settlement_date: date = Field(
        validation_alias=AliasChoices("settlement_date", "settlement")
    )
    yield_to_maturity: Decimal | None = Field(
        default=None,
        validation_alias=AliasChoices("yield_to_maturity", "ytm"),
    )
    clean_price: Decimal | None = None
    dirty_price: Decimal | None = None

    @field_validator("yield_to_maturity", "clean_price", "dirty_price", mode="before")
    @classmethod
    def _parse_opt_dec(cls, v: Any, info: Any) -> Decimal | None:
        if v is None:
            return None
        return _to_finite_decimal(v, info.field_name)

    @model_validator(mode="after")
    def _exactly_one_quote(self) -> PriceRequest:
        provided = sum(
            x is not None
            for x in (self.yield_to_maturity, self.clean_price, self.dirty_price)
        )
        if provided != 1:
            raise ValueError(
                "Provide exactly one of yield_to_maturity (ytm), clean_price, or dirty_price"
            )
        if self.settlement_date >= self.bond.maturity_date:
            raise ValueError(
                f"settlement_date {self.settlement_date} must precede bond.maturity_date {self.bond.maturity_date}"
            )
        return self


class YieldRequest(BaseModel):
    """API request payload for inverting clean_price into YTM and risk durations."""

    model_config = ConfigDict(frozen=True, populate_by_name=True)

    bond: BondSpec
    settlement_date: date = Field(
        validation_alias=AliasChoices("settlement_date", "settlement")
    )
    clean_price: Decimal = Field(gt=Decimal("0"))

    @field_validator("clean_price", mode="before")
    @classmethod
    def _parse_clean(cls, v: Any, info: Any) -> Decimal:
        return _to_finite_decimal(v, info.field_name)

    @model_validator(mode="after")
    def _validate_settlement(self) -> YieldRequest:
        if self.settlement_date >= self.bond.maturity_date:
            raise ValueError(
                f"settlement_date {self.settlement_date} must precede bond.maturity_date {self.bond.maturity_date}"
            )
        return self


class PriceResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    bond_id: str
    settlement_date: date
    dirty_price: str
    clean_price: str
    accrued_interest: str
    yield_to_maturity: str
    macaulay_duration: str
    modified_duration: str
    dv01: str
    convexity: str
    remaining_cashflows: int


class CurveFitRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    method: Literal["BOOTSTRAP", "NELSON_SIEGEL"] = "BOOTSTRAP"
    interpolation: Literal["LOG_LINEAR_DF", "LINEAR_ZERO", "CUBIC_SPLINE"] = "LOG_LINEAR_DF"
    instruments: list[CurveInstrument] = Field(min_length=1)
    query_tenors: list[Decimal] = Field(
        default_factory=lambda: [
            Decimal("0.5"),
            Decimal("1"),
            Decimal("2"),
            Decimal("5"),
            Decimal("10"),
            Decimal("20"),
            Decimal("30"),
        ]
    )

    @field_validator("query_tenors", mode="before")
    @classmethod
    def _parse_tenors(cls, v: list[Any]) -> list[Decimal]:
        return [_to_finite_decimal(item, "query_tenors") for item in v]


class CurveResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    method: str
    interpolation: str
    nelson_siegel_params: dict[str, str] | None = None
    points: list[CurvePoint]


class HealthResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: str
    version: str


_REQUIRED_BOND_COLUMNS = (
    "bond_id",
    "issuer",
    "issue_date",
    "maturity_date",
    "coupon_rate",
    "face_value",
    "frequency",
    "day_count",
    "business_day_convention",
    "stub_type",
    "end_of_month",
    "market_yield",
)

_REQUIRED_CURVE_COLUMNS = (
    "instrument_id",
    "instrument_type",
    "maturity_years",
    "rate",
    "frequency",
    "day_count",
)


def _require_columns(fieldnames: list[str] | None, required: tuple[str, ...], path: Path) -> None:
    if not fieldnames:
        raise MarketDataError(f"CSV '{path}' is empty or missing header row")
    missing = [col for col in required if col not in fieldnames]
    if missing:
        raise MarketDataError(
            f"CSV '{path}' missing required column(s): {', '.join(missing)}"
        )


def _parse_cell_str(row: dict[str, str], col: str, row_num: int) -> str:
    raw = row.get(col)
    if raw is None or not raw.strip():
        raise MarketDataError(f"Row {row_num}, column '{col}': missing or empty value")
    return raw.strip()


def load_bonds_csv(
    path: Path,
    settlement_date: date | None = None,
) -> list[tuple[Bond, Decimal]]:
    """Load and validate bond definitions and market yields with row/column error reporting."""
    if not path.exists():
        raise MarketDataError(f"Bonds CSV not found: '{path}'")

    rows: list[tuple[Bond, Decimal]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        _require_columns(list(reader.fieldnames or []), _REQUIRED_BOND_COLUMNS, path)

        for row_num, row in enumerate(reader, start=2):
            if None in row or any(v is None for v in row.values()):
                missing_cols = [k for k in _REQUIRED_BOND_COLUMNS if row.get(k) is None]
                col_name = missing_cols[0] if missing_cols else "row"
                raise MarketDataError(
                    f"Row {row_num}, column '{col_name}': malformed CSV row (missing or extra columns)"
                )

            parsed: dict[str, Any] = {}
            try:
                parsed["bond_id"] = _parse_cell_str(row, "bond_id", row_num)
                parsed["issuer"] = _parse_cell_str(row, "issuer", row_num)
                for d_col in ("issue_date", "maturity_date"):
                    val_s = _parse_cell_str(row, d_col, row_num)
                    try:
                        parsed[d_col] = date.fromisoformat(val_s)
                    except ValueError as exc:
                        raise MarketDataError(
                            f"Row {row_num}, column '{d_col}': invalid ISO date {val_s!r}"
                        ) from exc

                for dec_col in ("coupon_rate", "face_value"):
                    val_s = _parse_cell_str(row, dec_col, row_num)
                    try:
                        parsed[dec_col] = Decimal(val_s)
                    except InvalidOperation as exc:
                        raise MarketDataError(
                            f"Row {row_num}, column '{dec_col}': invalid decimal {val_s!r}"
                        ) from exc

                freq_s = _parse_cell_str(row, "frequency", row_num)
                try:
                    parsed["frequency"] = int(freq_s)
                except ValueError as exc:
                    raise MarketDataError(
                        f"Row {row_num}, column 'frequency': invalid integer {freq_s!r}"
                    ) from exc

                parsed["day_count"] = _parse_cell_str(row, "day_count", row_num)
                parsed["business_day_convention"] = _parse_cell_str(
                    row, "business_day_convention", row_num
                )
                parsed["stub_type"] = _parse_cell_str(row, "stub_type", row_num)
                eom_s = _parse_cell_str(row, "end_of_month", row_num).lower()
                if eom_s not in ("true", "false"):
                    raise MarketDataError(
                        f"Row {row_num}, column 'end_of_month': expected 'true' or 'false', got {eom_s!r}"
                    )
                parsed["end_of_month"] = eom_s == "true"

                bond = BondSpec(**parsed)
            except ValidationError as exc:
                first = exc.errors()[0]
                loc = ".".join(str(x) for x in first.get("loc", ())) or "bond"
                raise MarketDataError(
                    f"Row {row_num}, column '{loc}': {first['msg']}"
                ) from exc

            if settlement_date is not None and settlement_date >= bond.maturity_date:
                raise MarketDataError(
                    f"Row {row_num}, column 'maturity_date': settlement_date {settlement_date} "
                    f"must precede maturity_date {bond.maturity_date}"
                )

            ytm_s = _parse_cell_str(row, "market_yield", row_num)
            try:
                market_yield = Decimal(ytm_s)
            except InvalidOperation as exc:
                raise MarketDataError(
                    f"Row {row_num}, column 'market_yield': invalid decimal {ytm_s!r}"
                ) from exc
            if not market_yield.is_finite():
                raise MarketDataError(
                    f"Row {row_num}, column 'market_yield': value must be finite, got {ytm_s!r}"
                )

            rows.append((bond, market_yield))

    if not rows:
        raise MarketDataError(f"Bonds CSV '{path}' contains zero data rows")
    return rows


def load_curve_csv(path: Path) -> list[CurveInstrument]:
    """Load and validate curve instruments with row/column error reporting."""
    if not path.exists():
        raise MarketDataError(f"Curve CSV not found: '{path}'")

    instruments: list[CurveInstrument] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        _require_columns(list(reader.fieldnames or []), _REQUIRED_CURVE_COLUMNS, path)

        for row_num, row in enumerate(reader, start=2):
            if None in row or any(v is None for v in row.values()):
                raise MarketDataError(
                    f"Row {row_num}, column 'row': malformed CSV row (missing or extra columns)"
                )
            try:
                inst = CurveInstrument(
                    instrument_id=_parse_cell_str(row, "instrument_id", row_num),
                    instrument_type=_parse_cell_str(row, "instrument_type", row_num),  # type: ignore[arg-type]
                    maturity_years=_parse_cell_str(row, "maturity_years", row_num),
                    rate=_parse_cell_str(row, "rate", row_num),
                    frequency=int(_parse_cell_str(row, "frequency", row_num)),
                    day_count=_parse_cell_str(row, "day_count", row_num),  # type: ignore[arg-type]
                )
            except (ValidationError, ValueError) as exc:
                raise MarketDataError(f"Row {row_num}: {exc}") from exc
            instruments.append(inst)

    if not instruments:
        raise MarketDataError(f"Curve CSV '{path}' contains zero data rows")
    return instruments


def load_market_snapshot(
    bonds_path: Path,
    settlement_date: date,
    curve_path: Path | None = None,
) -> MarketSnapshot:
    """Load and validate a full MarketSnapshot from bonds and optional curve CSV files."""
    bond_rows = load_bonds_csv(bonds_path, settlement_date=settlement_date)
    curve_insts = load_curve_csv(curve_path) if curve_path is not None else []
    try:
        return MarketSnapshot(
            settlement_date=settlement_date,
            bonds=[b for b, _ in bond_rows],
            curve_instruments=curve_insts,
        )
    except ValidationError as exc:
        raise MarketDataError(str(exc)) from exc
