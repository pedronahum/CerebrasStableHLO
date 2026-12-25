#!/usr/bin/env python3
"""Test func.call inlining depth limit (Tier 1.3 regression).

The host interpreter bounds recursive func.call inlining at kMaxInlineDepth=64
(Plugin.cpp). This test verifies:
- A chain of 64 nested func.calls compiles successfully
- A chain of 65 nested func.calls fails with "inlining depth exceeds 64"

Run: env -u CEREBRASSTABLEHLO_BACKEND .venv/bin/python test/func_call_depth_test.py
"""

import os
import sys
import ctypes
import array

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from jax_plugins.cerebrasstablehlo import initialize  # noqa: E402

# We need the raw PJRT API — reuse the ctypes definitions from the elementwise test
sys.path.insert(0, os.path.dirname(__file__))
from pjrt_elementwise_test import (  # noqa: E402
    PJRT_Api, PJRT_Client_Create_Args, assert_no_error,
    compile_program, make_buffer, execute_one_output, buffer_to_array,
)


def make_nested_call_mlir(depth: int) -> bytes:
    """Generate MLIR with `depth` levels of nested func.call.

    f0(x) = x + 1
    f1(x) = f0(x) + 1
    f2(x) = f1(x) + 1
    ...
    main(x) = f{depth-1}(x)
    """
    lines = ["module {"]
    # Generate callee functions f0 through f{depth-1}
    for i in range(depth):
        if i == 0:
            # f0(x) = x + 1
            lines.append(f'  func.func @f{i}(%x: tensor<f32>) -> tensor<f32> {{')
            lines.append('    %one = "stablehlo.constant"() <{value = dense<1.0> : tensor<f32>}> : () -> tensor<f32>')
            lines.append('    %r = "stablehlo.add"(%x, %one) : (tensor<f32>, tensor<f32>) -> tensor<f32>')
            lines.append('    return %r : tensor<f32>')
            lines.append('  }')
        else:
            # fi(x) = f{i-1}(x) + 1
            lines.append(f'  func.func @f{i}(%x: tensor<f32>) -> tensor<f32> {{')
            lines.append(f'    %c = "func.call"(%x) {{callee = @f{i-1}}} : (tensor<f32>) -> tensor<f32>')
            lines.append('    %one = "stablehlo.constant"() <{value = dense<1.0> : tensor<f32>}> : () -> tensor<f32>')
            lines.append('    %r = "stablehlo.add"(%c, %one) : (tensor<f32>, tensor<f32>) -> tensor<f32>')
            lines.append('    return %r : tensor<f32>')
            lines.append('  }')
    # main calls the deepest function
    lines.append('  func.func @main(%x: tensor<f32>) -> tensor<f32> {')
    if depth > 0:
        lines.append(f'    %r = "func.call"(%x) {{callee = @f{depth-1}}} : (tensor<f32>) -> tensor<f32>')
    else:
        lines.append('    return %x : tensor<f32>')
    if depth > 0:
        lines.append('    return %r : tensor<f32>')
    lines.append('  }')
    lines.append('}')
    return "\n".join(lines).encode()


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    default = os.path.join(here, "..", "build", "lib", "PJRT",
                           "libPJRTCerebrasStableHLO.dylib")
    plugin_path = sys.argv[1] if len(sys.argv) > 1 else default

    print(f"loading {plugin_path}")
    lib = ctypes.CDLL(plugin_path)
    lib.GetPjrtApi.restype = ctypes.POINTER(PJRT_Api)
    api = lib.GetPjrtApi().contents

    create_args = PJRT_Client_Create_Args(
        struct_size=ctypes.sizeof(PJRT_Client_Create_Args)
    )
    assert_no_error(api, api.PJRT_Client_Create(ctypes.byref(create_args)))
    client = create_args.client

    failures = []

    # Test 1: depth 64 should compile and run correctly
    print("case: func.call depth 64 (at limit — should succeed)")
    mlir64 = make_nested_call_mlir(64)
    try:
        exe = compile_program(api, client, mlir64)
        in_buf = make_buffer(api, client, array.array("f", [0.0]), ())
        out_buf = execute_one_output(api, exe, [in_buf])
        out = buffer_to_array(api, out_buf, 1)
        # f0 adds 1, each subsequent fi adds another 1, so f63(0) = 64.0
        expected = 64.0
        if abs(out[0] - expected) < 1e-6:
            print(f"  OK  depth 64: got {out[0]}, expected {expected}")
        else:
            failures.append(f"depth 64: got {out[0]}, expected {expected}")
            print(f"  BAD depth 64: got {out[0]}, expected {expected}")
    except Exception as e:
        failures.append(f"depth 64 should succeed: {e}")
        print(f"  BAD depth 64 raised: {e}")

    # Test 2: depth 65 should fail with depth exceeded error
    print("case: func.call depth 65 (over limit — should fail)")
    mlir65 = make_nested_call_mlir(65)
    try:
        exe = compile_program(api, client, mlir65)
        failures.append("depth 65 should have failed but compiled")
        print("  BAD depth 65 compiled (should have failed)")
    except Exception as e:
        err_str = str(e)
        if "depth exceeds 64" in err_str or "inlining depth" in err_str:
            print(f"  OK  depth 65 rejected: {err_str[:80]}...")
        else:
            failures.append(f"depth 65 wrong error: {err_str[:100]}")
            print(f"  BAD depth 65 wrong error: {err_str[:100]}")

    # Test 3: depth 1 (sanity — single call works)
    print("case: func.call depth 1 (sanity)")
    mlir1 = make_nested_call_mlir(1)
    try:
        exe = compile_program(api, client, mlir1)
        in_buf = make_buffer(api, client, array.array("f", [5.0]), ())
        out_buf = execute_one_output(api, exe, [in_buf])
        out = buffer_to_array(api, out_buf, 1)
        # f0(5) = 5 + 1 = 6
        if abs(out[0] - 6.0) < 1e-6:
            print(f"  OK  depth 1: got {out[0]}, expected 6.0")
        else:
            failures.append(f"depth 1: got {out[0]}, expected 6.0")
            print(f"  BAD depth 1: got {out[0]}, expected 6.0")
    except Exception as e:
        failures.append(f"depth 1 should succeed: {e}")
        print(f"  BAD depth 1 raised: {e}")

    print()
    if failures:
        print(f"FAILED: {len(failures)} checks:")
        for f in failures:
            print(f"  {f}")
        return 1
    print("ALL OK — func.call depth limit enforced correctly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
