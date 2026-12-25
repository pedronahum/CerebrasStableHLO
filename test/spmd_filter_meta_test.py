#!/usr/bin/env python3
"""SPMD test filter meta-test (commit 43c70ce regression).

Verifies that the spmd_simulator_test.py filter validation works:
- A bogus filter name causes the test to FAIL ("requested but not executed")
- A valid filter name causes the test to PASS
- This prevents silently running zero tests when a filter has a typo.

Requires the Lima VM (simulator backend).

Run: CEREBRASSTABLEHLO_BACKEND=simulator .venv/bin/python test/spmd_filter_meta_test.py
"""

import os
import subprocess
import sys


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    spmd_test = os.path.join(here, "spmd_simulator_test.py")
    python = sys.executable

    env = os.environ.copy()
    env["CEREBRASSTABLEHLO_BACKEND"] = "simulator"
    if "CEREBRASSTABLEHLO_SIM_SERVER" not in env:
        env["CEREBRASSTABLEHLO_SIM_SERVER"] = "47110"

    failures = []

    # Test 1: bogus filter should FAIL
    print("case: bogus filter name should fail")
    r = subprocess.run(
        [python, spmd_test, "nonexistent_test_name_xyz"],
        capture_output=True, text=True, env=env, timeout=120,
    )
    output = r.stdout + r.stderr
    if r.returncode != 0 and "requested but not executed" in output:
        print("  OK  bogus filter rejected")
    elif r.returncode != 0:
        # Failed but not for the right reason — check output
        if "not executed" in output or "zero tests" in output:
            print("  OK  bogus filter rejected (zero tests matched)")
        else:
            failures.append(f"bogus filter failed for wrong reason: {output[-200:]}")
            print(f"  BAD bogus filter wrong reason: {output[-200:]}")
    else:
        failures.append("bogus filter passed (should have failed)")
        print("  BAD bogus filter passed (should have failed)")

    # Test 2: valid filter should PASS
    print("case: valid filter name should pass")
    valid_name = "elementwise"
    r = subprocess.run(
        [python, spmd_test, valid_name],
        capture_output=True, text=True, env=env, timeout=300,
    )
    if r.returncode == 0:
        print(f"  OK  valid filter '{valid_name}' passed")
    else:
        output = r.stdout + r.stderr
        failures.append(f"valid filter failed: {output[-200:]}")
        print(f"  BAD valid filter failed: {output[-200:]}")

    print()
    if failures:
        print(f"FAILED: {len(failures)} checks:")
        for f in failures:
            print(f"  {f}")
        return 1
    print("ALL OK — SPMD filter validation works correctly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
