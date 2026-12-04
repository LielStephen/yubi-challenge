# High-Precision Bond Pricing Engine

A deterministic, data-driven fixed-income valuation and yield-curve analytics engine built with 34-digit `decimal.Decimal` arithmetic, Brent-Dekker YTM inversion, and FastAPI endpoints. It implements six market day-count conventions (`ACT/ACT_ICMA`, `ACT/ACT_ISDA`, `30/360`, `30E/360`, `ACT/365`, `ACT/360`), business-day schedule adjustment, zero-curve bootstrapping, and Nelson-Siegel parametric calibration with round-trip accuracy within `1e-10`.

## Quickstart

Build the container and run the CLI end-to-end against `data/sample/bonds.csv` and `data/sample/curve.csv` in under 3 minutes using one command:

```bash
docker build -t yubi-bond . && docker run --rm yubi-bond
```

To install dependencies, run the test suite, and start the FastAPI server (`http://127.0.0.1:8000`) locally:

```bash
make run
```

## Architecture

```text
+-----------------------+     +----------------------------------------+
|  data/sample/*.csv    | --> | market_data.py (Pydantic v2 Schemas)   |
+-----------------------+     +----------------------------------------+
                                                  |
                                                  v
+----------------------------------------------------------------------+
| conventions/                                                         |
|   day_count.py (6 conventions) + business_day.py + schedule.py       |
+----------------------------------------------------------------------+
         |                                        |
         v                                        v
+-----------------------+              +-------------------------------+
| cashflows.py          |              | curve.py                      |
| (AI + CF generation)  |              | (Bootstrap, Spline, N-S fit)  |
+-----------------------+              +-------------------------------+
         |                                        |
         v                                        v
+----------------------------------------------------------------------+
| pricing.py (Decimal Brent YTM, Duration, DV01, Convexity, NumPy)     |
+----------------------------------------------------------------------+
         |                                        |
         v                                        v
+-----------------------+              +-------------------------------+
| cli.py (make run)     |              | api.py (/price /curve /health)|
+-----------------------+              +-------------------------------+
```

## Testing

Run the full unit, adversarial, API, and Hypothesis property-based suite with:

```bash
make test
```

The invariants in `tests/test_invariants.py` prove:
- **Monotonicity**: Dirty and clean bond prices strictly decrease as yield increases, with strictly positive modified duration and convexity.
- **Round-trip accuracy**: `yield_from_price(price_from_yield(y)) == y` within `1e-10` for yields across `[0.0001, 0.5]`.
- **Cashflow additivity**: Present value of combined disjoint-schedule or co-scheduled bonds equals the sum of individual bond values.
- **Day-count bounds**: Every computed year fraction over `[0, 720]`-day intervals remains bounded in `[0, 2]`.
- **Schedule invariants**: Generated coupon and payment dates are duplicate-free, strictly increasing, and compliant with the configured business-day convention and holiday calendar.

## Benchmarks

Run the 100,000-bond benchmark across all six conventions with:

```bash
make bench
```

Measured outputs are persisted to [benchmarks/results.json](benchmarks/results.json):
- **Naive pure-Python baseline** (10,000-bond sample): `750.34 bonds/s` (`p50 = 966.10 us`, `p95 = 3289.40 us`, `p99 = 3694.20 us`).
- **Engine scalar `clean_price`** (100,000 bonds): `3,216.87 bonds/s` (`p50 = 218.80 us`, `p95 = 693.90 us`, `p99 = 1140.70 us`, `4.29x` speedup).
- **Engine vectorized NumPy** (100,000 bonds): `1,283,573.47 bonds/s` (`p50 = 0.89 us`, `p95 = 0.96 us`, `p99 = 0.97 us`, `1,710.66x` speedup, `8.527e-14` max deviation vs scalar).
- **Cold-start curve bootstrap + Nelson-Siegel fit** (8 tenors): `12.508 ms`.

## Known limitations

- **Instrument scope**: Supports fixed-rate bullet and zero-coupon bonds (including ex-dividend windows and front/back stubs); floating-rate coupons, inflation indexation, amortizing schedules, and embedded call/put options are not implemented.
- **GIL contention on scalar Decimal**: Single-process scalar `Decimal` pricing (~`584 us` p50) is CPU-bound under CPython's GIL, requiring `price_batch_numpy` or multi-worker processes (`uvicorn` / `ProcessPoolExecutor`) for 1M+ bond daily throughput.
- **Single-curve bootstrapping**: `bootstrap_zero_curve` constructs one sequential discount curve per instrument set and does not model dual-curve OIS discounting vs. IBOR/MIBOR projection spreads.
