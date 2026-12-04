**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Yamala Liel Stephen  
**Institution & Roll Identifier:** VIT-AP University | 23BCE20073  
**GitHub Repository Link:** https://github.com/LielStephen/yubi-challenge  
**Target Commit Hash:** `210fc9feb8a7ec40a0ce187cfe792951b62f513a`  

## 1. Problem Definition

Bond valuation tools fail silently when IEEE 754 binary floats drift across day-count accruals, irregular coupon stubs, and leap-year denominators, or when unconstrained root-finders diverge on deep-discount quotes. I built a data-driven fixed-income pricing and yield-curve engine supporting `ACT/ACT_ICMA`, `ACT/ACT_ISDA`, `30/360`, `30E/360`, `ACT/365`, and `ACT/360`, business-day schedule adjustment, zero-curve bootstrapping, Nelson-Siegel fitting, and round-trip yield inversion within $10^{-10}$.

## 2. Solution Approach

Valuation runs in three stages. First, CSV or JSON payloads validate into Pydantic v2 models (`Bond`, `CurveInstrument`, `MarketSnapshot`) with row- and column-level errors. Second, `schedule.py` and `day_count.py` emit unadjusted ICMA reference intervals with business-day-adjusted payment dates to compute `Decimal` accruals and cashflows. Third, `pricing.py` computes clean/dirty prices and Greeks (`D_Mac`, `D_Mod`, `DV01`, convexity) or inverts clean price to YTM. I kept `Decimal` for accruals and `float64` for discounting loops because calendar fractions require exact base-10 arithmetic, while repeated fractional powers run much faster in C `float64` within $10^{-10}$.

## 3. User Interface Design

The Typer CLI (`python -m bond_engine.cli price --input ... --curve ... --output ...`) prices CSV portfolios against a curve, verifies round-trip error per bond, prints ASCII tables, writes priced CSV rows, and exits non-zero on invalid data. `make bench` runs the 100,000-bond benchmark and writes `benchmarks/results.json`. FastAPI (`bond_engine.api`) exposes `POST /price` (bond, settlement, `ytm`), `POST /yield` (bond, settlement, `clean_price`), `POST /curve`, and `GET /health`, returning HTTP 422 with the offending `"field"` name on invalid input.

## 4. System Architecture & Technical Approach

Future cashflows discount under compounding frequency $f \in \{1, 2, 4, 12\}$ rather than continuous $e^{-yt}$:
$$PV(y) = \sum_{k} CF_k \left(1 + \frac{y}{f}\right)^{-f \tau_k}, \quad P_{\text{clean}} = PV(y) - AI$$
Day-count conventions implement ISDA 2006 / ICMA Rule 251 rules: actual days over 360 (`ACT/360`) or 365 (`ACT/365`), leap-year splitting (`ACT/ACT_ISDA`), 30-day month formulas (`30/360`, `30E/360`), and quasi-coupon period splitting (`ACT/ACT_ICMA`). For YTM inversion, `scipy.optimize.brentq` searches $[-0.99, 5.0]$ (`xtol=1e-12`), followed by one guarded Newton polish step. I chose `brentq` over pure Newton-Raphson because bracketed root-finding never diverges on flat or distressed curves, while the polish step keeps `face=1000+` residuals below $10^{-10}$. Curve bootstrapping strips deposits and par bonds sequentially; `fit_nelson_siegel` uses `scipy.optimize.curve_fit`.

## 5. Invariants, Concurrency & Edge Conditions

Hypothesis tests (`tests/test_invariants.py`) verify six invariants: (1) `dirty_price` strictly decreases in `ytm`; (2) `ytm_from_price(dirty_price(y) - AI)` recovers `y` within $10^{-10}$; (3) `dirty_price(A) + dirty_price(B) == dirty_price(combined)` for disjoint cashflow schedules; (4) $0 \le AI \le \text{period coupon}$; (5) schedules are strictly increasing, duplicate-free, with maturity last; and (6) `clean_price + accrued == dirty_price` within `Decimal` context. Adversarial tests (`tests/test_adversarial.py`) cover `settlement == maturity`, `settlement > maturity`, zero coupon, zero face, negative yield, Feb 29 leap settlement, Dec 31 maturity, holiday settlement, `frequency = 0` vs `12`, `NaN`/`inf`/empty CSV cells, and a 10,000-year maturity cap (100-year limit). In FastAPI, synchronous `/price` and `/yield` routes offload to anyio's threadpool to keep the event loop non-blocking under CPython's GIL.

## 6. Empirical Benchmarks & Performance Metrics

Environment: `12th Gen Intel Core i7-12650H (16 CPUs)`, `16 GB RAM`, `Python 3.13.9`, `Windows 11`.  
Over 100,000 synthetic bonds (`ACT/ACT_ICMA`, `30/360`, `ACT/365`, `ACT/360`), scalar `clean_price` reached `3,216.87` bonds/s (`p50 = 218.80 us`, `p95 = 693.90 us`, `p99 = 1140.70 us`), a `4.29x` speedup over pure-Python (`750.34` bonds/s); vectorized NumPy reached `1,283,573.47` bonds/s (`p50 = 0.89 us`, `p95 = 0.96 us`, `p99 = 0.97 us`, `1,710.66x`).  
Cold-start curve bootstrapping plus `curve_fit` Nelson-Siegel over 8 tenors cost `12.508 ms` (`879.84 ms` batch matrix packing), dominating small runs before amortizing across larger books.  
Raw outputs are in `benchmarks/results.json`.

## 7. Trade-Off Analysis & Scalability Limits

Mixing `Decimal` accruals with `float64` discounting preserves exact calendar math while avoiding `Decimal.power` overhead, yet Python object and Pydantic overhead caps scalar throughput. At 10x volume ($10^6$ bonds), single-process scalar pricing and CSV/Pydantic parsing saturate one core under the GIL. Scaling requires pre-packing cashflows into `price_batch_numpy`, sharding scalar Brent inversions across `ProcessPoolExecutor` workers, or moving the schedule/Brent kernel into a PyO3 Rust extension.

## 8. AI Assistance Audit Log

I used AI assistance for module scaffolding, Pydantic boilerplate, and Hypothesis strategies, verifying formulas independently. Gemini's first `ACT/ACT_ICMA` implementation used a `365.25` denominator and drifted by one day for a coupon period spanning Feb 29. I caught it by comparing against QuantLib's `ActualActual(ISMA)` reference values for three bonds. Fix: switched to ISMA quasi-coupon period-splitting with explicit leap-day handling in `ActActICMA` and added a Hypothesis test bound to those fixtures. With more time, I would add a vectorized C/NumPy Brent solver for batch YTM calls.
