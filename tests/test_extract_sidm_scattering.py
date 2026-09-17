from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from extract_sidm_scattering import completed_counts, sample_boundaries


class ExtractionTests(unittest.TestCase):
    def test_integer_decimal_exponent_times_and_completed_counts(self):
        log = """READIC: Total number of particles : 10000
Sync-Point 0, Time: 0, Systemstep: 0, Nsync-grv: 10000
SIDM: whole step, total scattering number: 3
Sync-Point 1, Time: 1e-2, Systemstep: .01, Nsync-grv: 10000
SIDM: whole step, total scattering number: 5
Sync-Point 2, Time: .02, Systemstep: .01, Nsync-grv: 10000
"""
        records, pending = completed_counts(log.splitlines(), 0.5)
        self.assertEqual(records, [(0, 0), (.005, 3), (.01, 8)])
        self.assertEqual(pending, 0)

    def test_actual_times_are_retained_and_last_count_is_included(self):
        records = [(0, 0), (.0244, 0), (.0488, 25), (.0732, 48), (.0976, 69)]
        self.assertEqual(sample_boundaries(records, .05), [(0, 0), (.0732, 48), (.0976, 69)])

    def test_no_multiple_nominal_bins_with_identical_future_count(self):
        records = [(0, 0), (.2, 7), (.4, 10)]
        self.assertEqual(sample_boundaries(records, .05), records)

    def test_unclosed_final_interval_is_reported(self):
        log = """READIC: Total number of particles : 10000
Sync-Point 0, Time: 0, Systemstep: 0, Nsync-grv: 10000
SIDM: whole step, total scattering number: 7
"""
        records, pending = completed_counts(log.splitlines(), 1)
        self.assertEqual(records, [(0, 0)])
        self.assertEqual(pending, 7)

    def test_individual_timesteps_and_restarted_segments_rejected(self):
        for second in ("Sync-Point 1, Time: 1, Nsync-grv: 100", "Sync-Point 0, Time: 0, Nsync-grv: 10000"):
            log = ["READIC: Total number of particles : 10000", "Sync-Point 0, Time: 0, Nsync-grv: 10000", second]
            with self.subTest(second=second), self.assertRaises(ValueError):
                completed_counts(log, 1)


if __name__ == "__main__":
    unittest.main()
