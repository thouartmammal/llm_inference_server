#!/usr/bin/env python3
"""Compare new benchmark results against historical baseline."""

import json
import sys
from pathlib import Path
from statistics import mean, median

def compute_stats(values):
    """Return dict with min, median, mean, max, count."""
    if not values:
        return None
    vals = sorted(values)
    return {
        'count': len(vals),
        'min': vals[0],
        'median': median(vals),
        'mean': mean(vals),
        'max': vals[-1],
    }

def extract_metrics(results):
    """Extract all metrics from a list of benchmark results."""
    metrics = {}
    
    for result in results:
        for key in ['p95_itl', 'p95_ttft', 'p50_ttft', 'p50_e2e', 'generated_tps']:
            if key not in metrics:
                metrics[key] = []
            
            if key == 'generated_tps':
                val = result.get('generated_tokens_per_second')
            elif key == 'p50_e2e':
                val = result.get('end_to_end_latency_ms', {}).get('p50')
            else:
                percentile = key.split('_')[0]
                field = 'inter_token_latency_ms' if 'itl' in key else 'ttft_ms'
                val = result.get(field, {}).get(percentile)
            
            if val is not None:
                metrics[key].append(val)
    
    # Compute statistics for each metric
    return {key: compute_stats(vals) for key, vals in metrics.items() if vals}

def main():
    # Load historical baseline (5 continuous batching Poisson 0.2 runs)
    baseline_path = Path('benchmark-results/baseline')
    historical = []
    for f in sorted(baseline_path.glob('summary-*.json')):
        with open(f) as file:
            data = json.load(file)
            if (data.get('mode') == 'poisson' and 
                data.get('scheduler_mode') == 'continuous' and 
                abs(data.get('arrival_rate_rps', 0) - 0.2) < 0.01):
                historical.append(data)
    
    # Load new results
    new_path = Path('benchmark-results/new_runs.json')
    if not new_path.exists():
        print(f"Error: {new_path} not found", file=sys.stderr)
        print("Run: python3 collect_new_runs.py", file=sys.stderr)
        sys.exit(1)
    
    with open(new_path) as f:
        new_results = json.load(f)
    
    if not isinstance(new_results, list):
        new_results = [new_results]
    
    # Compute statistics
    historical_stats = extract_metrics(historical)
    new_stats = extract_metrics(new_results)
    
    # Print comparison
    print("\n" + "="*80)
    print("PERFORMANCE COMPARISON: Historical vs New Benchmarks")
    print("="*80)
    
    print(f"\nHistorical: {len(historical)} runs")
    print(f"New:        {len(new_results)} runs\n")
    
    has_regression = False
    
    for metric_key in ['p95_itl', 'p95_ttft', 'p50_ttft', 'p50_e2e', 'generated_tps']:
        if metric_key not in historical_stats or metric_key not in new_stats:
            continue
        
        h = historical_stats[metric_key]
        n = new_stats[metric_key]
        unit = 'ms' if metric_key != 'generated_tps' else 'tokens/sec'
        
        print(f"\n{metric_key} ({unit}):")
        print(f"  Historical: min={h['min']:.2f}, median={h['median']:.2f}, mean={h['mean']:.2f}, max={h['max']:.2f}")
        print(f"  New:        min={n['min']:.2f}, median={n['median']:.2f}, mean={n['mean']:.2f}, max={n['max']:.2f}")
        
        # Check for regression (new median worse than historical median)
        if metric_key == 'generated_tps':
            # For throughput, lower is worse
            if n['median'] < h['median'] * 0.95:
                print(f"  ⚠️  REGRESSION: {(1 - n['median']/h['median'])*100:.1f}% throughput degradation")
                has_regression = True
            else:
                print(f"  ✓ OK")
        else:
            # For latency, higher is worse
            if n['median'] > h['median'] * 1.05:
                print(f"  ⚠️  REGRESSION: {(n['median']/h['median'] - 1)*100:.1f}% latency increase")
                has_regression = True
            else:
                print(f"  ✓ OK")
    
    print("\n" + "="*80)
    if has_regression:
        print("❌ REGRESSIONS DETECTED")
        sys.exit(1)
    else:
        print("✅ NO REGRESSIONS - Performance maintained")
        sys.exit(0)

if __name__ == '__main__':
    main()
