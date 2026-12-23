"""Checks for sampled-energy integration and request-level aggregation."""
import json
from pathlib import Path
import tempfile
import unittest
from energy import integrate, decode_energy

class EnergyTests(unittest.TestCase):
    def test_ramp_and_boundaries(self):
        self.assertAlmostEqual(integrate([(0, 10), (1, 20)], .25, .75), 7.5)
        self.assertEqual(integrate([(0, 10), (1, 20)], 0, 1), 15)

    def test_missing_coverage_and_large_gap(self):
        self.assertIsNone(integrate([(0, 10), (1, 20)], -.1, .5))
        self.assertIsNone(integrate([(0, 10), (1, 20)], .5, 1.1))
        self.assertIsNone(integrate([(0, 10), (2, 20)], .25, .75))
        self.assertIsNone(integrate([], 0, 1))

    def test_sum_tokens_over_sum_energy_without_fallback(self):
        def record(start, end, tokens, ttft=100):
            return dict(metadata=dict(request_start_ns=start*1e9,
                        request_end_ns=end*1e9), metrics=dict(
                        time_to_first_token=dict(value=ttft, unit='ms'),
                        output_sequence_length=dict(value=tokens, unit='tokens')))
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/'profile_export.jsonl'
            p.write_text('\n'.join(map(json.dumps, [record(0, 1, 10), record(1, 3, 40)])))
            rows = [(i/10, 10, 0, 0, 0) for i in range(31)]
            result = decode_energy(folder, rows)
            self.assertAlmostEqual(result['energy_j'], 28)
            self.assertAlmostEqual(result['tok_j'], 50/28)
            self.assertEqual(result['matched_requests'], 2)
            self.assertAlmostEqual(result['power_w'], 10)
            p.write_text(json.dumps(record(0, 1, 10, ttft=None)))
            self.assertIsNone(decode_energy(folder, rows)['tok_j'])
            p.write_text(json.dumps(record(0, 1, 10)))
            self.assertIsNone(decode_energy(folder, [])['tok_j'])

if __name__ == '__main__':
    unittest.main()
