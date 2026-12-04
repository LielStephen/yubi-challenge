# High-Precision Bond Pricing Engine

**Yubi Engineering Campus Challenge — Problem 1**  
**Candidate:** Yamala Liel Stephen | **Institution:** VIT-AP University | **Roll:** `23BCE20073`  
**Baseline Commit:** `210fc9f` | **Project Directory:** `yubi-challenge/`

---

> Pricing a bond looks like evaluating a textbook geometric series until a stub period crosses February 29, a maturity lands on a market holiday, or an unconstrained solver diverges on a negative yield. This engine separates exact calendar accounting from fast numerical root-finding so every valuation round-trips within `1e-10` without sacrificing throughput.

### Empirical Performance (100k Synthetic Bonds)

| Metric | Scalar (`clean_price`) | Vectorized (`NumPy`) | Environment |
| :--- | :--- | :--- | :--- |
| **p50 Latency** | `218.80 us` | `0.89 us` | `Python 3.13.9 / Windows 11` |
| **p95 Latency** | `693.90 us` | `0.96 us` | `16 GB RAM / i7-12650H (16 CPUs)` |
| **p99 Latency** | `1140.70 us` | `0.97 us` | `4 Day-Count Conventions` |
| **Throughput** | `3,216.87 bonds/s` | `1,283,573.47 bonds/s` | `4.29x / 1,710.66x vs pure Python` |

*(Raw metrics in [yubi-challenge/benchmarks/results.json](yubi-challenge/benchmarks/results.json); cold-start 8-tenor curve bootstrap + Nelson-Siegel fit measured `12.508 ms`.)*

---

### One-Command Execution

Run the full containerized valuation pipeline against `data/sample/bonds.csv` and `data/sample/curve.csv` in under three minutes:

```bash
cd yubi-challenge && docker build -t yubi-bond . && docker run --rm yubi-bond
```

Or install locally, run the verification suite, and boot the FastAPI service on port `8000`:

```bash
cd yubi-challenge && make run
```

Sample CLI output (`python -m bond_engine.cli price --input data/sample/bonds.csv --curve data/sample/curve.csv --settlement-date 2026-06-15`):

```text
Settlement Date: 2026-06-15 | Bonds Loaded: 10
BOND_ID            CONVENTION      YTM(%)        CLEAN    ACCRUED        DIRTY   MOD_DUR       DV01    CONVEX      RT_ERR
-------------------------------------------------------------------------------------------------------------------------
IN-GSEC-2034       ACT/ACT_ICMA    6.8500   101.961679   1.196667   103.158345   5.87454   0.060601   43.3043    0.00e-29
CORP-AAA-2029      30/360          8.9000   989.248447  31.687500  1020.935947   2.23813   0.228498    6.4998    0.00e-11
ZERO-TBILL-2027    ACT/365         6.6500    93.269788   0.000000    93.269788   1.01471   0.009464    1.9811    0.00e-12
```

---

### System Architecture

Data flows strictly downstream across isolated boundaries inside `yubi-challenge/src/bond_engine/`. Lower layers (`conventions/`, `cashflows`) accept typed inputs and never import HTTP adapters, CLI parsers, or curve solvers, keeping financial math testable with raw `Decimal` literals.

```mermaid
graph TD
    A["CSV / JSON Input"] --> B["Market Data (Pydantic v2)"]
    B --> C["Convention Engine (6 Day-Count Rules & BDC)"]
    C -->|"Year Fractions & Schedules"| D["Cashflow Engine (Decimal Accrued & CFs)"]
    D --> F["Pricing Engine (Brentq YTM, Duration, Convexity)"]
    E["Curve Engine (Bootstrap & Nelson-Siegel)"] -->|"Discount Factors"| F
    F --> G["FastAPI REST (/price, /yield, /curve)"]
    F --> H["Typer CLI (price)"]

    classDef core fill:#111827,stroke:#2563eb,stroke-width:2px,color:#f9fafb;
    class C,D,E,F core;
```

| Module | Role |
| :--- | :--- |
| `conventions/` | `ACT/ACT_ICMA`, `ACT/ACT_ISDA`, `30/360`, `30E/360`, `ACT/365`, `ACT/360`, business-day rolling, stub schedules |
| `market_data.py` | Frozen Pydantic schemas (`Bond`, `MarketSnapshot`) and row/column CSV validation (`MarketDataError`) |
| `cashflows.py` | Coupon/redemption schedules and exact `Decimal` accrued interest |
| `pricing.py` | `dirty_price`, `clean_price`, `ytm_from_price` (`brentq`), `z_spread`, durations, `dv01`, convexity |
| `curve.py` | Sequential par-bond bootstrapping, `LINEAR_ZERO`/`LOG_LINEAR_DF`/`CUBIC_SPLINE` interpolation, Nelson-Siegel `curve_fit` |
| `cli.py` & `api.py` | Typer CLI (`price`) and FastAPI REST endpoints with field-level `422` diagnostics |

---

### Engineering Decisions

#### 1. Hybrid Precision: `Decimal` for Calendar Accruals, `float64` for Pricing Loops
Day-count fractions like `1/360`, `1/365`, and semi-annual coupon accruals suffer quiet base-2 representation drift in IEEE 754 `float64`. Keeping `conventions/` and `cashflows.py` inside a 34-digit `decimal.Decimal` (`ROUND_HALF_EVEN`) context guarantees exact accounting identities (`clean_price + accrued == dirty_price` to `1e-30`). Inside `pricing.py`, discounting loops convert cashflow tuples to `float64` because evaluating `(1 + y/f)^(-f*t)` in C is orders of magnitude faster than `Decimal.power` while preserving `< 1e-12` parity with `Decimal`—verified continuously by `ytm_from_price` (`scipy.optimize.brentq` on `[-0.99, 5.0]`, `xtol=1e-12`) plus a single guarded Newton polish step.

#### 2. Explicit Quasi-Coupon Splitting for `ACT/ACT_ICMA`
Using a fixed `365.25` denominator breaks any bond whose coupon period spans February 29. `ActActICMA` executes ICMA Rule 251 / ISDA 2006 Section 4.16(c) by decomposing arbitrary intervals `[start, end]` into notional quasi-coupon periods anchored at `(ref_start, ref_end)`, dividing each overlap by `frequency * actual_days_in_quasi_period`. A leap semi-annual period (`182` days) and a non-leap period (`181` days) naturally receive distinct exact denominators, including across long front and back stubs.

---

### Usage & REST API

#### CLI

```bash
cd yubi-challenge
python -m bond_engine.cli price --input data/sample/bonds.csv --output out.csv
```

`out.csv` emits 12 columns: `bond_id, day_count, frequency, ytm, clean_price, accrued_interest, dirty_price, macaulay_duration, modified_duration, dv01, convexity, round_trip_error`.

#### REST API

```bash
curl -s -X POST http://127.0.0.1:8000/price -H "Content-Type: application/json" \
  -d '{"bond":{"bond_id":"GSEC-34","issue_date":"2024-04-15","maturity_date":"2034-04-15","coupon_rate":"0.0718","face_value":"100.00","frequency":2,"day_count":"ACT/ACT_ICMA"},"settlement":"2026-06-15","ytm":"0.0685"}'

curl -s -X POST http://127.0.0.1:8000/yield -H "Content-Type: application/json" \
  -d '{"bond":{"bond_id":"GSEC-34","issue_date":"2024-04-15","maturity_date":"2034-04-15","coupon_rate":"0.0718","face_value":"100.00","frequency":2,"day_count":"ACT/ACT_ICMA"},"settlement":"2026-06-15","clean_price":"101.961679"}'
```

---

### Quickstart & Testing

Run the full unit, adversarial, API, and `hypothesis` property-based suite:

```bash
cd yubi-challenge && make test
```

- **Property Invariants (`tests/test_invariants.py`)**: Fuzzes coupons, tenors, frequencies, and yields to prove strict price monotonicity, `< 1e-10` price-to-yield round-trip inversion, disjoint cashflow additivity, bounded non-negative accruals, schedule uniqueness, and Jensen's convexity lower bound (`convexity > modified_duration^2`).
- **Adversarial Suite (`tests/test_adversarial.py` & `tests/test_market_data.py`)**: Asserts exact typed exceptions on `settlement >= maturity`, `frequency = 0`, `face_value = 0`, `NaN`/`inf`/empty CSV cells, holiday maturities, `Feb 29` settlements, and `10,000`-year maturity caps.
- **Benchmarking (`make bench`)**: Generates `100,000` synthetic bonds and records `p50`/`p95`/`p99` quantiles and throughput to `yubi-challenge/benchmarks/results.json`.

---

### Known Limitations

- `fit_nelson_siegel` relies on `scipy.optimize.curve_fit` and can settle in local minima on flat or noisy sparse curves without multi-start `tau` profiling.
- Ex-dividend pricing uses a calendar-day offset (`ex_dividend_days`) rather than exchange-specific business-day shut-period calendars.
- `bootstrap_zero_curve` strips a single discount curve and does not model dual-curve OIS/IBOR basis spreads.
