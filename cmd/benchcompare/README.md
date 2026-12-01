# Benchmark Regression Detector (Simplified)

A minimal regression detector for comparing benchmark results.

## Features

- **Explicit file inputs**: Provide baseline and candidate JSON files directly
- **Configuration validation**: Verifies matching workload parameters
- **Multi-run baseline support**: Baseline can be a single result or list of results (uses median)
- **Configurable thresholds**: Latency margin (ms), throughput margin (%)
- **Simple output**: PASS/FAIL only, no warnings or elaborate reporting
- **Exit codes**: 0 on pass, 1 on fail (CI-ready)

## Usage

```bash
python3 compare.py <baseline.json> <candidate.json> \
  [--latency-margin 5.0] \
  [--throughput-margin 0.05]
```

**Arguments:**
- `baseline.json`: Historical baseline results (single result or JSON array)
- `candidate.json`: New result to validate (single result only)
- `--latency-margin`: Acceptable latency increase in ms (default: 5.0)
- `--throughput-margin`: Acceptable throughput degradation as fraction (default: 0.05 = 5%)

## Checks Performed

| Metric | Type | Threshold |
|--------|------|-----------|
| p95 inter-token latency | Latency (ms) | baseline + margin |
| p95 time-to-first-token | Latency (ms) | baseline + margin |
| generated tokens/sec | Throughput | baseline * (1 - margin) |
| requests failed | Count | 0 (any = FAIL) |
| requests dropped | Count | 0 (any = FAIL) |

## Examples

**Single-file baseline:**
```bash
python3 compare.py run1.json run2.json
# Both run1.json and run2.json contain single results with matching config
```

**Multi-run baseline:**
```bash
python3 compare.py baseline_runs.json candidate.json
# baseline_runs.json is a JSON array of multiple results with same config
# candidate.json is a single result
```

**Adjust thresholds:**
```bash
python3 compare.py baseline.json candidate.json \
  --latency-margin 3.0 \
  --throughput-margin 0.10
```

## Exit Codes

- `0`: All checks passed
- `1`: Regression detected or error occurred

## Output Examples

**PASS:**
```
PASS: p95_itl 142.40ms
PASS: p95_ttft 504.11ms
PASS: generated_tps 20.07

PASS: All checks passed
```

**FAIL:**
```
FAIL: p95_itl 160.00ms > threshold 147.40ms (baseline 142.40ms)
PASS: p95_ttft 504.11ms
PASS: generated_tps 20.07

FAIL: Regression detected
```

## Testing

```bash
python3 compare_test.py -v
```

Runs 12 tests covering:
- Median computation
- Configuration matching
- Baseline aggregation
- Latency checks
- Throughput checks
- Failure/drop detection

## Implementation Notes

- **No dataclasses or elaborate abstractions**: Plain dicts and functions
- **No directory scanning**: Explicit file inputs only
- **No warnings or verbose modes**: Just PASS or FAIL
- **Simple median calculation**: Uses index-based approach (deterministic)
- **No unused statistics**: Only tracks metrics that are checked

## Code Size

- Implementation: 169 lines (compare.py)
- Tests: 213 lines (compare_test.py)
- Total: 382 lines (~50% reduction from original 735)
