#!/usr/bin/env python3
"""Unit tests for benchmark regression detector."""

import json
import tempfile
import unittest
from pathlib import Path

from compare import config_matches, aggregate_baseline, compare


class TestConfigMatches(unittest.TestCase):
    """Test configuration matching."""
    
    def test_matching_configs(self):
        cfg1 = {
            'mode': 'poisson', 'scheduler_mode': 'continuous',
            'batch_size': 4, 'batch_wait': '50ms',
            'model': 'Qwen', 'gpu': 'T4',
            'arrival_rate_rps': 0.2, 'measurement_seconds': 60,
        }
        cfg2 = cfg1.copy()
        self.assertTrue(config_matches(cfg1, cfg2))
    
    def test_mismatched_scheduler(self):
        cfg1 = {
            'mode': 'poisson', 'scheduler_mode': 'continuous',
            'batch_size': 4, 'batch_wait': '50ms',
            'model': 'Qwen', 'gpu': 'T4',
            'arrival_rate_rps': 0.2, 'measurement_seconds': 60,
        }
        cfg2 = cfg1.copy()
        cfg2['scheduler_mode'] = 'static'
        self.assertFalse(config_matches(cfg1, cfg2))


class TestAggregateBaseline(unittest.TestCase):
    """Test baseline aggregation."""
    
    def test_aggregate_single_run(self):
        runs = [{
            'inter_token_latency_ms': {'p95': 140.0, 'p50': 90.0},
            'ttft_ms': {'p95': 500.0, 'p50': 200.0},
            'end_to_end_latency_ms': {'p50': 5000.0},
            'generated_tokens_per_second': 20.0,
        }]
        metrics = aggregate_baseline(runs)
        self.assertEqual(metrics['p95_itl'], 140.0)
        self.assertEqual(metrics['p95_ttft'], 500.0)
        self.assertEqual(metrics['p50_ttft'], 200.0)
        self.assertEqual(metrics['p50_e2e'], 5000.0)
        self.assertEqual(metrics['generated_tps'], 20.0)
    
    def test_aggregate_multiple_runs(self):
        runs = [
            {
                'inter_token_latency_ms': {'p95': 140.0},
                'ttft_ms': {'p95': 500.0, 'p50': 200.0},
                'end_to_end_latency_ms': {'p50': 5000.0},
                'generated_tokens_per_second': 20.0,
            },
            {
                'inter_token_latency_ms': {'p95': 142.0},
                'ttft_ms': {'p95': 510.0, 'p50': 210.0},
                'end_to_end_latency_ms': {'p50': 5200.0},
                'generated_tokens_per_second': 20.2,
            },
            {
                'inter_token_latency_ms': {'p95': 139.0},
                'ttft_ms': {'p95': 490.0, 'p50': 190.0},
                'end_to_end_latency_ms': {'p50': 4800.0},
                'generated_tokens_per_second': 19.8,
            },
        ]
        metrics = aggregate_baseline(runs)
        self.assertEqual(metrics['p95_itl'], 140.0)  # median
        self.assertEqual(metrics['p95_ttft'], 500.0)  # median
        self.assertEqual(metrics['p50_ttft'], 200.0)  # median
        self.assertEqual(metrics['p50_e2e'], 5000.0)  # median
        self.assertEqual(metrics['generated_tps'], 20.0)  # median


class TestCompare(unittest.TestCase):
    """Test regression comparison."""
    
    def _make_result(self, itl=140.0, ttft_p95=500.0, ttft_p50=200.0, e2e=5000.0, tps=20.0):
        return {
            'mode': 'poisson', 'scheduler_mode': 'continuous',
            'batch_size': 4, 'batch_wait': '50ms',
            'model': 'Qwen', 'gpu': 'T4',
            'arrival_rate_rps': 0.2, 'measurement_seconds': 60,
            'inter_token_latency_ms': {'p95': itl},
            'ttft_ms': {'p95': ttft_p95, 'p50': ttft_p50},
            'end_to_end_latency_ms': {'p50': e2e},
            'generated_tokens_per_second': tps,
            'requests_failed': 0,
            'requests_dropped_at_inflight_limit': 0,
        }
    
    def test_pass_all_metrics_within_thresholds(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            baseline_file = Path(tmpdir) / 'baseline.json'
            candidate_file = Path(tmpdir) / 'candidate.json'
            
            baseline_data = self._make_result()
            candidate_data = self._make_result()
            
            baseline_file.write_text(json.dumps(baseline_data))
            candidate_file.write_text(json.dumps(candidate_data))
            
            self.assertTrue(compare(str(baseline_file), str(candidate_file)))
    
    def test_fail_itl_exceeds_threshold(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            baseline_file = Path(tmpdir) / 'baseline.json'
            candidate_file = Path(tmpdir) / 'candidate.json'
            
            baseline_data = self._make_result()
            candidate_data = self._make_result(itl=160.0)
            
            baseline_file.write_text(json.dumps(baseline_data))
            candidate_file.write_text(json.dumps(candidate_data))
            
            self.assertFalse(compare(str(baseline_file), str(candidate_file), itl_margin=5.0))
    
    def test_fail_ttft_p50_exceeds_threshold(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            baseline_file = Path(tmpdir) / 'baseline.json'
            candidate_file = Path(tmpdir) / 'candidate.json'
            
            baseline_data = self._make_result()
            candidate_data = self._make_result(ttft_p50=270.0)
            
            baseline_file.write_text(json.dumps(baseline_data))
            candidate_file.write_text(json.dumps(candidate_data))
            
            self.assertFalse(compare(str(baseline_file), str(candidate_file), ttft_p50_margin=50.0))
    
    def test_fail_e2e_exceeds_threshold(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            baseline_file = Path(tmpdir) / 'baseline.json'
            candidate_file = Path(tmpdir) / 'candidate.json'
            
            baseline_data = self._make_result()
            candidate_data = self._make_result(e2e=5100.0)
            
            baseline_file.write_text(json.dumps(baseline_data))
            candidate_file.write_text(json.dumps(candidate_data))
            
            self.assertFalse(compare(str(baseline_file), str(candidate_file), e2e_margin=50.0))
    
    def test_pass_throughput_acceptable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            baseline_file = Path(tmpdir) / 'baseline.json'
            candidate_file = Path(tmpdir) / 'candidate.json'
            
            baseline_data = self._make_result()
            candidate_data = self._make_result(tps=19.5)
            
            baseline_file.write_text(json.dumps(baseline_data))
            candidate_file.write_text(json.dumps(candidate_data))
            
            self.assertTrue(compare(str(baseline_file), str(candidate_file), throughput_margin=0.05))
    
    def test_fail_throughput_degradation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            baseline_file = Path(tmpdir) / 'baseline.json'
            candidate_file = Path(tmpdir) / 'candidate.json'
            
            baseline_data = self._make_result()
            candidate_data = self._make_result(tps=18.5)
            
            baseline_file.write_text(json.dumps(baseline_data))
            candidate_file.write_text(json.dumps(candidate_data))
            
            self.assertFalse(compare(str(baseline_file), str(candidate_file), throughput_margin=0.05))
    
    def test_fail_on_request_failures(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            baseline_file = Path(tmpdir) / 'baseline.json'
            candidate_file = Path(tmpdir) / 'candidate.json'
            
            baseline_data = self._make_result()
            candidate_data = self._make_result()
            candidate_data['requests_failed'] = 5
            
            baseline_file.write_text(json.dumps(baseline_data))
            candidate_file.write_text(json.dumps(candidate_data))
            
            self.assertFalse(compare(str(baseline_file), str(candidate_file)))
    
    def test_pass_multi_candidate_runs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            baseline_file = Path(tmpdir) / 'baseline.json'
            candidate_file = Path(tmpdir) / 'candidate.json'
            
            baseline_data = [
                self._make_result(itl=140.0),
                self._make_result(itl=142.0),
                self._make_result(itl=139.0),
            ]
            candidate_data = [
                self._make_result(itl=142.0),
                self._make_result(itl=143.0),
                self._make_result(itl=141.0),
            ]
            
            baseline_file.write_text(json.dumps(baseline_data))
            candidate_file.write_text(json.dumps(candidate_data))
            
            self.assertTrue(compare(str(baseline_file), str(candidate_file)))


if __name__ == '__main__':
    unittest.main()

