"""Relay-Race v1.1 benchmark runner.

Three things happen, in order:

1. ``relay_benchmark --all`` runs Trials C, D and E (the memory-relay checks).
2. Five consecutive ``omnivoice_cli --parse`` calls are timed and summarised
   as p50/p95 wall-clock latency.
3. ``adb devices`` is checked non-blockingly. If a phone is attached the model
   and ``MemAvailable`` are recorded; if it is not, the report says so and the
   run continues (an offline demo does not need a device).

Results land in ``omnivoice_py/bench/latest_report.json`` by default.

Usage::

    python3 -m omnivoice_py.bench.run_trials
    python3 -m omnivoice_py.bench.run_trials --output /tmp/report.json --scale-mb 64
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = REPO_ROOT / "omnivoice-core"
RELEASE_DIR = CORE_DIR / "target" / "release"
BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_REPORT = BENCH_DIR / "latest_report.json"

DEFAULT_SAMPLES = 5
DEFAULT_SCALE_MB = 32
COMMAND_TIMEOUT_S = 30
TRIAL_TIMEOUT_S = 120
ADB_TIMEOUT_S = 5

DEFAULT_UTTERANCES: tuple[str, ...] = (
    "char sau bees ka udhaar likho",
    "mujhe kal ki news batao",
    "notes app kholo",
    "is screen mein kya likha hai samjhao",
    "100 rupya ka udhaar likho",
)


def find_binary(name: str) -> Path | None:
    """Locate a built binary: the release dir first, then PATH."""
    exe = ".exe" if os.name == "nt" else ""
    candidate = RELEASE_DIR / f"{name}{exe}"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return candidate
    found = shutil.which(name)
    return Path(found) if found else None


def _run(cmd: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile (1..100) of a non-empty sample."""
    if not values:
        raise ValueError("percentile of an empty sample")
    ordered = sorted(values)
    rank = math.ceil(pct / 100.0 * len(ordered))
    return ordered[max(1, rank) - 1]


def run_trials(relay_bin: Path | None, scale_mb: int) -> dict[str, Any]:
    """Run the Rust relay trials; never raise, always return a JSON-safe dict."""
    if relay_bin is None:
        return {"available": False, "passed": False, "error": "relay_benchmark not found"}

    try:
        proc = _run(
            [str(relay_bin), "--all", "--scale-mb", str(scale_mb)],
            TRIAL_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "passed": False, "error": str(exc)}

    if proc.returncode != 0:
        return {
            "available": False,
            "passed": False,
            "exit_code": proc.returncode,
            "error": proc.stderr.strip()[:500] or f"relay_benchmark exited {proc.returncode}",
        }

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return {"available": False, "passed": False, "error": f"invalid JSON: {exc}"}

    data["available"] = True
    return data


def benchmark_parse(cli_bin: Path | None, utterances: list[str]) -> dict[str, Any]:
    """Time consecutive parses of the Rust CLI and return p50/p95 in milliseconds."""
    if cli_bin is None:
        return {
            "available": False,
            "count": 0,
            "samples_ms": [],
            "p50_ms": None,
            "p95_ms": None,
            "error": "omnivoice_cli not found",
        }

    samples: list[float] = []
    with tempfile.TemporaryDirectory(prefix="omnivoice-bench-") as tmp:
        db_path = Path(tmp) / "bench.db"
        # One unmeasured warm-up: the first run pays SQLite schema creation and
        # page-cache costs that are not steady-state parse latency.
        try:
            _run([str(cli_bin), "--db", str(db_path), "--parse", utterances[0]], COMMAND_TIMEOUT_S)
        except (OSError, subprocess.SubprocessError):
            pass

        for utterance in utterances:
            started = time.perf_counter()
            try:
                proc = _run([str(cli_bin), "--db", str(db_path), "--parse", utterance], COMMAND_TIMEOUT_S)
            except (OSError, subprocess.SubprocessError):
                continue
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if proc.returncode != 0:
                continue
            samples.append(elapsed_ms)

    if not samples:
        return {
            "available": False,
            "count": 0,
            "samples_ms": [],
            "p50_ms": None,
            "p95_ms": None,
            "error": "no successful parses",
        }

    return {
        "available": True,
        "warmup": True,
        "count": len(samples),
        "samples_ms": [round(sample, 3) for sample in samples],
        "p50_ms": round(percentile(samples, 50), 3),
        "p95_ms": round(percentile(samples, 95), 3),
        "min_ms": round(min(samples), 3),
        "max_ms": round(max(samples), 3),
    }


def _parse_adb_devices(stdout: str) -> list[str]:
    devices: list[str] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line or line.startswith(("List of devices attached", "*")):
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            devices.append(parts[0])
    return devices


def _read_mem_available(adb: str, serial: str) -> int | None:
    try:
        proc = _run([adb, "-s", serial, "shell", "cat", "/proc/meminfo"], ADB_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        if line.lower().startswith("memavailable:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    # /proc/meminfo is in kB; the report is in MiB.
                    return int(parts[1]) // 1024
                except ValueError:
                    return None
    return None


def check_adb() -> dict[str, Any]:
    """Non-blocking Android probe: never raises, always returns a dict."""
    adb = shutil.which("adb")
    if adb is None:
        return {"available": False, "reason": "adb not found on PATH", "devices": []}

    try:
        proc = _run([adb, "devices"], ADB_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "reason": f"adb could not run: {exc}", "devices": []}

    if proc.returncode != 0:
        return {
            "available": False,
            "reason": f"adb devices exited {proc.returncode}",
            "devices": [],
        }

    devices = _parse_adb_devices(proc.stdout)
    if not devices:
        return {"available": False, "reason": "no device in 'device' state", "devices": []}

    info: dict[str, Any] = {
        "available": True,
        "serial": devices[0],
        "device_count": len(devices),
        "model": None,
        "android_version": None,
        "mem_available_mb": None,
    }

    for key, shell_args in (
        ("model", ["shell", "getprop", "ro.product.model"]),
        ("android_version", ["shell", "getprop", "ro.build.version.release"]),
    ):
        try:
            result = _run([adb, "-s", devices[0], *shell_args], ADB_TIMEOUT_S)
            if result.returncode == 0 and result.stdout.strip():
                info[key] = result.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass

    info["mem_available_mb"] = _read_mem_available(adb, devices[0])
    return info


def build_report(scale_mb: int, utterances: list[str]) -> dict[str, Any]:
    relay_bin = find_binary("relay_benchmark")
    cli_bin = find_binary("omnivoice_cli")

    trials = run_trials(relay_bin, scale_mb)
    latency = benchmark_parse(cli_bin, utterances)
    android = check_adb()

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),  # noqa: UP017 - py39 target
        "host": platform.platform(),
        "scale_mb": scale_mb,
        "trials": trials,
        "trials_passed": bool(trials.get("available")) and bool(trials.get("passed")),
        "parse_latency": latency,
        "p50_ms": latency.get("p50_ms"),
        "p95_ms": latency.get("p95_ms"),
        "android": android,
    }


def _print_summary(report: dict[str, Any], report_path: Path) -> None:
    generated = report.get("generated_at", "unknown time")
    print(f"OmniVoice benchmark — {generated}")
    print(f"host: {report.get('host', 'unknown')}")
    print()

    trials = report.get("trials") or {}
    if not trials.get("available"):
        print("Relay trials: UNAVAILABLE — " + str(trials.get("error", "unknown error")))
    else:
        print(f"Relay trials: {'PASS' if trials.get('passed') else 'FAIL'}")
        for name in ("C", "D", "E"):
            trial = trials.get("trials", {}).get(name, {})
            if trial.get("passed"):
                detail = {
                    "C": f"two-stage relay {trial.get('combined_mb')}MB vs {trial.get('budget_mb')}MB cap",
                    "D": f"{trial.get('need_mb')}MB stage refused with {trial.get('error')}",
                    "E": f"compute_k {trial.get('k_before')} → {trial.get('k_mid')} → {trial.get('k_after')}",
                }.get(name, "passed")
                print(f"  {name}  PASS  {detail}")
            else:
                print(f"  {name}  FAIL  {trial.get('error', 'trial failed')}")
    print()

    latency = report.get("parse_latency") or {}
    if latency.get("available"):
        print(
            f"Parse latency ({latency.get('count')} samples): "
            f"p50 {latency.get('p50_ms')}ms  p95 {latency.get('p95_ms')}ms  "
            f"min {latency.get('min_ms')}ms  max {latency.get('max_ms')}ms"
        )
    else:
        print(f"Parse latency: UNAVAILABLE — {latency.get('error', 'unknown error')}")
    print()

    android = report.get("android") or {}
    if android.get("available"):
        print(
            f"Android: {android.get('model') or 'device'} (serial {android.get('serial')}, "
            f"Android {android.get('android_version') or '?'}, "
            f"MemAvailable {android.get('mem_available_mb')} MiB)"
        )
    else:
        print(f"Android: no device — {android.get('reason', 'not connected')}")
    print()
    print(f"Report: {report_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Relay-Race trials and parse-latency benchmarks, then write a JSON report."
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_REPORT),
        help=f"report path (default: {DEFAULT_REPORT})",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_SAMPLES,
        help=f"consecutive parse samples (default: {DEFAULT_SAMPLES})",
    )
    parser.add_argument(
        "--scale-mb",
        type=int,
        default=DEFAULT_SCALE_MB,
        help=f"working set per relay trial stage (default: {DEFAULT_SCALE_MB})",
    )
    args = parser.parse_args(argv)

    samples = max(1, args.samples)
    utterances = [DEFAULT_UTTERANCES[index % len(DEFAULT_UTTERANCES)] for index in range(samples)]
    report = build_report(max(1, args.scale_mb), utterances)

    report_path = Path(args.output).expanduser()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    _print_summary(report, report_path)

    if not report.get("trials_passed"):
        return 1
    if not (report.get("parse_latency") or {}).get("available"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())