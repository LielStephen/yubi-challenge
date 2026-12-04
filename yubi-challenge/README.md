# Bond Pricing Engine

Prices fixed-rate and zero-coupon bonds from CSV or HTTP JSON across six day-count conventions, with Brent-Dekker yield inversion and zero-curve fitting. It does not handle floating-rate resets, inflation indexation, or embedded call and put options.

## Quickstart

Run the containerized CLI end-to-end on the sample bond and curve CSVs in under 3 minutes:

```bash
docker build -t yubi-bond . && docker run --rm yubi-bond
```

Or run locally with Python 3.11+ and `make`:

```bash
make setup && python -m bond_engine.cli price --input data/sample/bonds.csv --curve data/sample/curve.csv --settlement-date 2026-06-15
```

To install, run tests, and start the HTTP API on port 8000:

```bash
make run
```

Sample CLI output:

```text
Settlement Date: 2026-06-15 | Bonds Loaded: 10
BOND_ID            CONVENTION      YTM(%)        CLEAN    ACCRUED        DIRTY   MOD_DUR       DV01    CONVEX      RT_ERR
-------------------------------------------------------------------------------------------------------------------------
IN-GSEC-2034       ACT/ACT_ICMA    6.8500   101.961679   1.196667   103.158345   5.87454   0.060601   43.3043    0.00e-29
CORP-AAA-2029      30/360          8.9000   989.248447  31.687500  1020.935947   2.23813   0.228498    6.4998    0.00e-11
ZERO-TBILL-2027    ACT/365         6.6500    93.269788   0.000000    93.269788   1.01471   0.009464    1.9811    0.00e-12
```

## Architecture

A valuation request enters through `cli.py` or `api.py`, gets parsed into frozen Pydantic models by `market_data.py`, and flows into `cashflows.py` (which queries `conventions/` for schedules and `Decimal` year fractions) before reaching `pricing.py` (which discounts in `float64` or reads discount factors from `curve.py`). Dependencies strictly point downstream: `pricing.py` never imports `market_data.py` parsers, and `cashflows.py` never imports `pricing.py`.

```text
┌───────────┐    ┌─────────────┐    ┌───────────┐    ┌─────────┐
│ CSV / API │───▶│ market_data │───▶│ cashflows │───▶│ pricing │───▶ output
└───────────┘    └─────────────┘    └───────────┘    └─────────┘
                                          │               ▲
                                          ▼               │
                                    ┌─────────────┐  ┌─────────┐
                                    │ conventions │  │  curve  │
                                    └─────────────┘  └─────────┘
```

| Module | Responsibility | Depends on |
| :--- | :--- | :--- |
| `conventions/` | Day-count fractions, business-day rolling, stub schedules | - |
| `market_data` | CSV row/column validation, Pydantic schemas (`Bond`, `MarketSnapshot`) | `conventions/` |
| `cashflows` | Coupon/redemption schedules, `Decimal` accrued interest | `conventions/`, `market_data` |
| `pricing` | `dirty_price`, `clean_price`, `brentq` YTM, `z_spread`, Greeks | `conventions/`, `cashflows`, `market_data` |
| `curve` | Par-bond bootstrapping, interpolation, Nelson-Siegel `curve_fit` | `conventions/`, `market_data`, `pricing` |
| `cli` / `api` | Typer CLI and FastAPI HTTP boundary adapters | all of the above |

Keeping lower layers ignorant of `cli`, `api`, and `curve` lets me test `conventions/` and `cashflows` with plain `Bond` objects and `Decimal` literals without CSV fixtures or mock HTTP clients. If `cashflows` or `conventions` imported `pricing` or `api`, schedule arithmetic would tangle with root-finding tolerances and circular imports would block swapping the curve solver independently.

## Usage

### CLI

```bash
python -m bond_engine.cli price --input data/sample/bonds.csv --output out.csv
```

`out.csv` contains 12 columns: `bond_id, day_count, frequency, ytm, clean_price, accrued_interest, dirty_price, macaulay_duration, modified_duration, dv01, convexity, round_trip_error`.

### REST API

```bash
curl -s -X POST http://127.0.0.1:8000/price -H "Content-Type: application/json" \
  -d '{"bond":{"bond_id":"GSEC-34","issue_date":"2024-04-15","maturity_date":"2034-04-15","coupon_rate":"0.0718","face_value":"100.00","frequency":2,"day_count":"ACT/ACT_ICMA"},"settlement":"2026-06-15","ytm":"0.0685"}'

curl -s -X POST http://127.0.0.1:8000/yield -H "Content-Type: application/json" \
  -d '{"bond":{"bond_id":"GSEC-34","issue_date":"2024-04-15","maturity_date":"2034-04-15","coupon_rate":"0.0718","face_value":"100.00","frequency":2,"day_count":"ACT/ACT_ICMA"},"settlement":"2026-06-15","clean_price":"101.961679"}'
```

## Testing

`make test` runs `pytest` and `hypothesis` across day-count, schedule, cashflow, pricing, market-data, adversarial, and API suites.

Property tests prove price monotonicity (`dirty_price` strictly decreases as `ytm` rises), `ytm_from_price(dirty_price(y) - accrued)` round-tripping within `1e-10`, and Jensen's convexity bound (`convexity > modified_duration^2`). Adversarial tests assert exact `MarketDataError`, `ScheduleError`, `CashflowError`, and `ValidationError` failures on `settlement >= maturity`, `frequency = 0`, `face_value = 0`, `NaN`/`inf`/empty CSV fields, and 10,000-year maturities.

## Benchmarks

Run `make bench` to time 100,000 synthetic bonds across four conventions and write raw metrics to [benchmarks/results.json](benchmarks/results.json).

Environment: CPU `12th Gen Intel Core i7-12650H (16 CPUs)`, RAM `16 GB`, Python `3.13.9`, OS `Windows 11`.

| Engine | Bonds | Wall (s) | Throughput (bonds/s) | p50 (us) | p95 (us) | p99 (us) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Pure-Python (Decimal) | 10,000 | 13.3273 | 750.34 | 966.10 | 3289.40 | 3694.20 | 1.00x |
| Engine Scalar `clean_price` | 100,000 | 31.0861 | 3,216.87 | 218.80 | 693.90 | 1140.70 | 4.29x |
| Engine Vectorized NumPy | 100,000 | 0.0779 | 1,283,573.47 | 0.89 | 0.96 | 0.97 | 1710.66x |

Cold-start curve bootstrapping plus Nelson-Siegel `curve_fit` over 8 tenors took `12.508 ms` (`879.84 ms` batch matrix prep).

## Known limitations

- `fit_nelson_siegel` relies on `scipy.optimize.curve_fit` and can land in local minima on flat or noisy sparse curves without multi-start `tau` profiling.
- Ex-dividend pricing uses a raw calendar-day offset (`ex_dividend_days`) rather than exchange-specific business-day shut-period calendars.
- `bootstrap_zero_curve` strips a single discount curve and does not model dual-curve OIS/IBOR basis spreads.

## TODO

Vectorize `ytm_from_price` root-finding with a NumPy bracketed solver plus a single `Decimal` polish step for batch `/yield` requests.
