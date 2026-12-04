"""Regression tests for the cmp_nc command-line interface."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import netCDF4 as nc


TOOL = Path(__file__).resolve().parents[1] / "tools/cmp_nc.py"


class InterfaceTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.a = self.root / "a.nc"
        self.b = self.root / "b.nc"

        for path in (self.a, self.b):
            with nc.Dataset(path, "w") as ds:
                ds.createDimension("time", 1)
                v = ds.createVariable("value", "i8", ("time",))
                v[:] = 2**62

    def compare(self, *args):
        return subprocess.run(
            [sys.executable, str(TOOL),
             str(self.a), str(self.b), *map(str, args)],
            capture_output=True,
            text=True,
            timeout=30,
        )

    def hashes(self):
        return tuple(
            hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (self.a, self.b)
        )

    def check_protected(self, output):
        before = self.hashes()
        result = self.compare("--json", output)
        self.assertEqual(self.hashes(), before)
        self.assertEqual(result.returncode, 2)

    def test_input_a_protected(self):
        self.check_protected(self.a)

    def test_input_b_protected(self):
        self.check_protected(self.b)

    def test_symlink_protected(self):
        output = self.root / "report.json"
        output.symlink_to(self.a)
        self.check_protected(output)

    def test_hardlink_protected(self):
        output = self.root / "report.json"
        output.hardlink_to(self.a)
        self.check_protected(output)

    def test_existing_report_protected(self):
        output = self.root / "report.json"
        output.write_bytes(b"existing report")
        self.check_protected(output)
        self.assertEqual(output.read_bytes(), b"existing report")

    def test_identical_json(self):
        output = self.root / "report.json"
        before = self.hashes()
        result = self.compare("--json", output)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.hashes(), before)
        data = json.loads(output.read_text())
        self.assertEqual(data["result"], "bit-identical")
        self.assertEqual(data["differences"], [])

    def test_integer_difference_json(self):
        with nc.Dataset(self.b, "a") as ds:
            ds["value"][:] = 2**62 + 1

        output = self.root / "report.json"
        result = self.compare("--json", output)
        self.assertEqual(result.returncode, 1, result.stderr)
        data = json.loads(output.read_text())
        self.assertEqual(data["result"], "differ")
        self.assertIn(
            "value(max diff 1.000e+00)",
            data["differences"],
        )

    def test_unknown_option(self):
        result = self.compare("--invalid-option")
        self.assertEqual(result.returncode, 2)

    def test_missing_json_argument(self):
        result = self.compare("--json")
        self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
