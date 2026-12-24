"""Part 6: Relay-Race verification trials and the benchmark runner.

The release binaries are built on demand when missing, so the tests do not
depend on a separate build step. Everything runs headless; no adb device is
needed (the runner treats an absent device as a normal result).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = REPO_ROOT / "omnivoice-core"
RELEASE_DIR = CORE_DIR / "target" / "release"
RELAY_BIN = RELEASE_DIR / ("relay_benchmark.exe" if os.name == "nt" else "relay_benchmark")
CLI_BIN = RELEASE_DIR / ("omnivoice_cli.exe" if os.name == "nt" else "omnivoice_cli")


def _build_if_missing(binary: Path) -> bool:
    """Build the crate if the release binary is absent; True when it exists."""
    if binary.is_file():
        return True
    cargo = shutil.which("cargo")
    if cargo is None:
        return False
    subprocess.run(
        [cargo, "build", "--release"],
        cwd=CORE_DIR,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    return binary.is_file()


class RelayTrialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.available = _build_if_missing(RELAY_BIN)

    def test_all_trials_report_passed(self) -> None:
        if not self.available:
            self.skipTest("relay_benchmark release binary unavailable (cargo build failed or no cargo)")

        proc = subprocess.run(
            [str(RELAY_BIN), "--all"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

        data = json.loads(proc.stdout)
        self.assertTrue(data.get("all"), data)
        self.assertTrue(data.get("passed"), data)

        trials = data.get("trials", {})
        for name in ("C", "D", "E"):
            self.assertIn(name, trials, data)
            self.assertTrue(trials[name].get("passed"), trials[name])
            self.assertEqual(trials[name].get("trial"), name)

        trial_c = trials["C"]
        for key in ("stage1_majflt", "stage2_majflt", "elapsed_ms"):
            self.assertIn(key, trial_c, trial_c)
        self.assertGreater(trial_c["combined_mb"], trial_c["budget_mb"])

        self.assertEqual(trials["D"]["error"], "BudgetExceeded")

        self.assertEqual(
            (trials["E"]["k_before"], trials["E"]["k_mid"], trials["E"]["k_after"]),
            (3, 1, 1),
        )


class BenchmarkRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.relay_ok = _build_if_missing(RELAY_BIN)
        cls.cli_ok = _build_if_missing(CLI_BIN)
        cls.available = cls.relay_ok and cls.cli_ok
        cls._tmp = tempfile.TemporaryDirectory(prefix="omnivoice-test6-")
        cls.report = Path(cls._tmp.name) / "report.json"

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_runner_writes_valid_report(self) -> None:
        if not self.available:
            self.skipTest("release binaries unavailable (cargo build failed or no cargo)")

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "omnivoice_py.bench.run_trials",
                "--output",
                str(self.report),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertTrue(self.report.is_file(), proc.stdout)

        data = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertTrue(data.get("trials_passed"), data.get("trials"))
        self.assertIn("p50_ms", data)
        self.assertIn("p95_ms", data)
        self.assertIsInstance(data["p50_ms"], (int, float))
        self.assertIsInstance(data["p95_ms"], (int, float))
        self.assertLessEqual(data["p50_ms"], data["p95_ms"])

        latency = data["parse_latency"]
        self.assertTrue(latency.get("available"), latency)
        self.assertEqual(latency.get("count"), 5)
        self.assertEqual(data.get("scale_mb"), 32)


if __name__ == "__main__":
    unittest.main()