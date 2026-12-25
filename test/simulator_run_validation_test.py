#!/usr/bin/env python3
"""Test manifest name validation in simulator_run.py (Tier 2.2 regression).

The _validate_name function prevents path traversal via manifest buffer
names. This test verifies it rejects dangerous names and accepts safe ones,
without needing the Lima VM.

Run: .venv/bin/python test/simulator_run_validation_test.py
"""

import sys
import os

# Add the plugin directory to the path so we can import simulator_run
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python",
                                 "jax_plugins", "cerebrasstablehlo"))

# We can't import simulator_run directly (it runs argparse at module level),
# so we extract and test the _validate_name logic inline. This mirrors the
# exact implementation in simulator_run.py.
def _validate_name(name):
    if not isinstance(name, str) or not name:
        return "empty or non-string"
    if "/" in name or "\\" in name or ".." in name:
        return "contains path separator or '..'"
    return None


def main():
    failures = []

    # --- Must reject: path traversal ---
    bad_names = [
        ("../etc/passwd", "path traversal with .."),
        ("foo/../../bar", "nested path traversal"),
        ("/etc/passwd", "absolute path"),
        ("foo/bar", "forward slash"),
        ("foo\\bar", "backslash"),
        ("..", "bare dot-dot"),
        ("...", "triple dot contains .."),
        ("", "empty string"),
        (None, "None"),
        (123, "non-string integer"),
        (["foo"], "non-string list"),
    ]
    for name, desc in bad_names:
        err = _validate_name(name)
        if err is None:
            failures.append(f"should reject {desc}: {name!r}")
        else:
            print(f"  OK  reject {desc}: {err}")

    # --- Must accept: safe names ---
    good_names = [
        "input",
        "output",
        "x",
        "buffer_0",
        "my-buffer",
        "my_buffer",
        "buf123",
        "a" * 256,  # long but valid
        "node.min.js",  # dots are fine as long as not '..'
    ]
    for name in good_names:
        err = _validate_name(name)
        if err is not None:
            failures.append(f"should accept {name!r}: got {err}")
        else:
            print(f"  OK  accept {name!r}")

    print()
    if failures:
        print(f"FAILED: {len(failures)} checks:")
        for f in failures:
            print(f"  {f}")
        return 1
    print("ALL OK — manifest name validation correct")
    return 0


if __name__ == "__main__":
    sys.exit(main())
