import importlib.util
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("benchmark", ROOT / "tools/analyze_sidm_scattering.py")
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


class ScatteringBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.parameters = benchmark.read_parameters(ROOT / "param1.txt")
        self.rate = benchmark.analytical_rate_per_gyr(10000, 1e7, 10, 3.54)

    def test_appendix_a_units_and_rate(self):
        self.assertAlmostEqual(benchmark.code_time_in_gyr(self.parameters), 0.9777923542981722, places=12)
        self.assertAlmostEqual(self.rate, 853.3854995142993, places=9)
        self.assertAlmostEqual(self.rate * benchmark.code_time_in_gyr(self.parameters), 834.4338166940086, places=9)

    def test_reproduces_and_removes_apparent_two_percent_deficit(self):
        # Independent cgs calculation for the Appendix A exposure: 50 code units.
        events = 41721.69083470043
        wrong_ratio = events / (853.3854995142993 * 50)
        self.assertAlmostEqual(wrong_ratio, 0.9777923542981722, places=12)
        row = list(benchmark.compare_rows([(50, events)], self.parameters, "code", self.rate))[0]
        self.assertAlmostEqual(row[0], 48.88961771490861, places=11)
        self.assertAlmostEqual(row[3], 1.0, places=12)

    def test_already_converted_time_is_not_converted_twice(self):
        row = list(benchmark.compare_rows([(48.88961771490861, 41721.69083470043)],
                                         self.parameters, "gyr", self.rate))[0]
        self.assertAlmostEqual(row[3], 1.0, places=12)

    def test_physical_prediction_invariant_under_changed_code_units(self):
        parameters = dict(self.parameters, UnitVelocity_in_cm_per_s=2e5)
        row = list(benchmark.compare_rows([(100, 41721.69083470043)], parameters, "code", self.rate))[0]
        self.assertAlmostEqual(row[3], 1.0, places=12)

    def test_nonzero_time_begin_and_restart_count_origin(self):
        parameters = dict(self.parameters, TimeBegin=20)
        row = list(benchmark.compare_rows([(70, 41721.69083470043)], parameters, "code", self.rate))[0]
        self.assertAlmostEqual(row[3], 1.0, places=12)
        row = list(benchmark.compare_rows([(90, 42721.69083470043)], parameters, "code", self.rate,
                                         count_start_time=40, initial_count=1000))[0]
        self.assertAlmostEqual(row[3], 1.0, places=12)
        row = list(benchmark.compare_rows([(68.44546480087205, 41721.69083470043)],
                                         parameters, "gyr", self.rate))[0]
        self.assertAlmostEqual(row[3], 1.0, places=12)

    def test_invalid_exposures_and_counts(self):
        for rows in ([(0, 1)], [(-1, 0)], [(2, 3), (1, 4)], [(1, 3), (2, 2)], [(math.nan, 0)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                list(benchmark.compare_rows(rows, self.parameters, "code", self.rate))
        row = list(benchmark.compare_rows([(0, 0)], self.parameters, "code", self.rate))[0]
        self.assertTrue(math.isnan(row[3]))

    def test_comoving_and_invalid_units_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "parameters.txt"
            for field, value in (("ComovingIntegrationOn", 1), ("UnitLength_in_cm", 0),
                                 ("UnitVelocity_in_cm_per_s", math.nan)):
                parameters = dict(self.parameters, **{field: value})
                path.write_text("\n".join("%s %s %% comment" % item for item in parameters.items()))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    benchmark.read_parameters(path)

    def test_cli_requires_time_unit_and_outputs_correct_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "counts.txt"
            path.write_text("# time cumulative events\n0 0\n50 41721.69083470043\n")
            command = [sys.executable, str(ROOT / "tools/analyze_sidm_scattering.py"), str(path),
                       "--parameters", str(ROOT / "param1.txt"), "--particles", "10000",
                       "--density-msun-kpc3", "1e7", "--cross-section-cm2-g", "10", "--sigma1d-km-s", "3.54"]
            missing_unit = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(missing_unit.returncode, 0)
            self.assertIn("--time-unit", missing_unit.stderr)
            result = subprocess.run(command + ["--time-unit", "code"], capture_output=True, text=True, check=True)
            self.assertIn("0.977792354298 Gyr", result.stderr)
            self.assertAlmostEqual(float(result.stdout.splitlines()[-1].split(",")[-1]), 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
