#!/usr/bin/env python3
"""Benchmark regression detector: compare candidate against baseline."""

import json
import sys
from pathlib import Path
from statistics import median


def load_json(path):
    """Load JSON file, exit on error."""
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        print(f"Error loading {path}: {e}", file=sys.stderr)
        sys.exit(1)


def config_matches(baseline, candidate):
    """Verify candidate and baseline have matching configurations."""
    config_fields = ['mode', 'scheduler_mode', 'batch_size', 'batch_wait', 
                     'model', 'gpu', 'arrival_rate_rps', 'measurement_seconds']
    for field in config_fields:
        if baseline.get(field) != candidate.get(field):
            print(f"Config mismatch: {field} - baseline={baseline.get(field)}, "
                  f"candidate={candidate.get(field)}", file=sys.stderr)
            return False
    return True


def compute_median(values):
    """Compute median of a sorted list."""
    if not values:
        return None
    idx = len(values) // 2
    return sorted(values)[idx]


def load_baseline_runs(baseline_file):
    """Load baseline results. File can contain single result or list of results."""
    data = load_json(baseline_file)
    if isinstance(data, list):
        return data
    return [data]


def load_candidate_runs(candidate_file):
    """Load candidate results. File can contain single result or list of results."""
    data = load_json(candidate_file)
    if isinstance(data, list):
        return data
    return [data]


def aggregate_baseline(runs):
    """Aggregate baseline runs: return dict of metric -> median value."""
    metrics = {}
    metric_specs = [
        ('p95_itl', 'inter_token_latency_ms', 'p95'),
        ('p95_ttft', 'ttft_ms', 'p95'),
        ('p50_ttft', 'ttft_ms', 'p50'),
        ('p50_e2e', 'end_to_end_latency_ms', 'p50'),
        ('generated_tps', None, None),  # top-level metric
    ]
    
    for metric_key, field_name, percentile in metric_specs:
        values = []
        for run in runs:
            if metric_key == 'generated_tps':
                val = run.get('generated_tokens_per_second')
            else:
                val = run.get(field_name, {}).get(percentile)
            if val is not None:
                values.append(val)
        if values:
            metrics[metric_key] = median(values)
    return metrics


def compare(baseline_file, candidate_file, 
            itl_margin=5.0, ttft_margin=5.0, 
            ttft_p50_margin=50.0, e2e_margin=50.0, 
            throughput_margin=0.05):
    """
    Compare candidate against baseline.
    Returns True if passed, False if regression detected.
    
    Args:
        baseline_file: Baseline results (single result or JSON array)
        candidate_file: Candidate results (single result or JSON array)
        itl_margin: Acceptable p95 ITL increase in ms
        ttft_margin: Acceptable p95 TTFT increase in ms
        ttft_p50_margin: Acceptable p50 TTFT increase in ms
        e2e_margin: Acceptable p50 E2E increase in ms
        throughput_margin: Acceptable throughput degradation as fraction
    """
    baseline_runs = load_baseline_runs(baseline_file)
    candidate_runs = load_candidate_runs(candidate_file)
    
    if not baseline_runs:
        print("Error: baseline is empty", file=sys.stderr)
        return False
    if not candidate_runs:
        print("Error: candidate is empty", file=sys.stderr)
        return False
    
    # Validate config match (use first run of each)
    if not config_matches(baseline_runs[0], candidate_runs[0]):
        return False
    
    # Aggregate metrics
    baseline_metrics = aggregate_baseline(baseline_runs)
    candidate_metrics = aggregate_baseline(candidate_runs)
    
    # Check regressions
    passed = True
    
    # Check latency metrics with their specific margins
    latency_checks = [
        ('p95_itl', 'inter_token_latency_ms', 'p95', itl_margin),
        ('p95_ttft', 'ttft_ms', 'p95', ttft_margin),
        ('p50_ttft', 'ttft_ms', 'p50', ttft_p50_margin),
        ('p50_e2e', 'end_to_end_latency_ms', 'p50', e2e_margin),
    ]
    
    for metric_key, field_name, percentile, margin in latency_checks:
        if metric_key not in baseline_metrics:
            continue
        
        baseline_val = baseline_metrics[metric_key]
        candidate_val = candidate_metrics.get(metric_key)
        
        if candidate_val is None:
            continue
        
        threshold = baseline_val + margin
        if candidate_val > threshold:
            print(f"FAIL: {metric_key} {candidate_val:.2f}ms > threshold {threshold:.2f}ms "
                  f"(baseline {baseline_val:.2f}ms)", file=sys.stderr)
            passed = False
        else:
            print(f"PASS: {metric_key} {candidate_val:.2f}ms", file=sys.stdout)
    
    # Check throughput
    if 'generated_tps' in baseline_metrics:
        baseline_tps = baseline_metrics['generated_tps']
        candidate_tps = candidate_metrics.get('generated_tps')
        if candidate_tps is not None:
            min_tps = baseline_tps * (1.0 - throughput_margin)
            if candidate_tps < min_tps:
                print(f"FAIL: generated_tps {candidate_tps:.2f} < threshold {min_tps:.2f} "
                      f"(baseline {baseline_tps:.2f}, {throughput_margin*100:.0f}% margin)", 
                      file=sys.stderr)
                passed = False
            else:
                print(f"PASS: generated_tps {candidate_tps:.2f}", file=sys.stdout)
    
    # Check failures and drops
    failures = candidate_runs[-1].get('requests_failed', 0)  # Check last candidate run
    drops = candidate_runs[-1].get('requests_dropped_at_inflight_limit', 0)
    if failures > 0:
        print(f"FAIL: {failures} requests failed", file=sys.stderr)
        passed = False
    if drops > 0:
        print(f"FAIL: {drops} requests dropped at inflight limit", file=sys.stderr)
        passed = False
    
    return passed


def main():
    if len(sys.argv) < 3:
        print("Usage: compare.py <baseline.json> <candidate.json> "
              "[--itl-margin 5.0] [--ttft-margin 5.0] "
              "[--ttft-p50-margin 50.0] [--e2e-margin 50.0] "
              "[--throughput-margin 0.05]", file=sys.stderr)
        sys.exit(1)
    
    baseline_file = sys.argv[1]
    candidate_file = sys.argv[2]
    
    # Default thresholds
    itl_margin = 5.0
    ttft_margin = 5.0
    ttft_p50_margin = 50.0
    e2e_margin = 50.0
    throughput_margin = 0.05
    
    # Parse optional flags
    i = 3
    while i < len(sys.argv):
        if sys.argv[i] == '--itl-margin' and i + 1 < len(sys.argv):
            itl_margin = float(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == '--ttft-margin' and i + 1 < len(sys.argv):
            ttft_margin = float(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == '--ttft-p50-margin' and i + 1 < len(sys.argv):
            ttft_p50_margin = float(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == '--e2e-margin' and i + 1 < len(sys.argv):
            e2e_margin = float(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == '--throughput-margin' and i + 1 < len(sys.argv):
            throughput_margin = float(sys.argv[i + 1])
            i += 2
        else:
            i += 1
    
    if compare(baseline_file, candidate_file, itl_margin, ttft_margin, 
               ttft_p50_margin, e2e_margin, throughput_margin):
        print("\nPASS: All checks passed")
        sys.exit(0)
    else:
        print("\nFAIL: Regression detected")
        sys.exit(1)


if __name__ == '__main__':
    main()
