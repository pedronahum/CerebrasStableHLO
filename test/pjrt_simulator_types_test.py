#!/usr/bin/env python3
"""Simulator-backend PJRT type declarations and execute input validation.

Raw-API (ctypes) checks against the simulator backend — the jax-level
suites cannot see these because JAX re-wraps buffers with its own traced
dtypes:

1. Output dtype declaration (Batch G): an i32 identity program compiled
   through the legacy artifact path (no jax_inputs/jax_outputs in
   jax_meta.json) must declare its output buffer as S32, not the
   historical hardcoded F32 — pre-fix the buffer came back element_type
   F32 while holding i32 bytes (verified via stash cycle).
2. Execute input validation (Batch E): wrong-dtype and wrong-shape input
   buffers must be rejected with a typed INVALID_ARGUMENT before any
   simulator run — pre-fix both executed silently on reinterpreted bytes
   (verified via stash cycle).

Run: CEREBRASSTABLEHLO_BACKEND=simulator .venv/bin/python test/pjrt_simulator_types_test.py
(needs the cs_sdk VM; also runs in tools/tlaloc_lane/regress.sh's
simulator loop, which sets the backend itself.)
"""
from __future__ import annotations

import array
import ctypes
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# The backend is read at compile time via getenv, so setting it here (before
# any compile) is enough even when the parent env does not have it.
os.environ.setdefault("CEREBRASSTABLEHLO_BACKEND", "simulator")

from pjrt_roundtrip_test import (  # noqa: E402
    PJRT_Api,
    PJRT_Buffer_ToHostBuffer_Args,
    PJRT_Client_Create_Args,
    assert_no_error,
)
from pjrt_elementwise_test import (  # noqa: E402
    compile_program,
    execute_one_output,
    make_buffer,
)

PJRT_Buffer_Type_S32 = 4
PJRT_Buffer_Type_F32 = 11

FAILED: list[str] = []


def check(name: str, cond: bool, extra: str = "") -> None:
    print(("  OK  " if cond else "  BAD ") + name + ("" if cond else f" | {extra}"))
    if not cond:
        FAILED.append(name)


class ElementTypeArgs(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("buffer", ctypes.c_void_p),
        ("type", ctypes.c_int),
    ]


def main() -> int:
    plugin = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..",
                     "build/lib/PJRT/libPJRTCerebrasStableHLO.dylib"))
    lib = ctypes.CDLL(plugin)
    lib.GetPjrtApi.restype = ctypes.POINTER(PJRT_Api)
    api = lib.GetPjrtApi().contents

    create_args = PJRT_Client_Create_Args(
        struct_size=ctypes.sizeof(PJRT_Client_Create_Args))
    assert_no_error(api, api.PJRT_Client_Create(ctypes.byref(create_args)))
    client = create_args.client

    def buffer_element_type(buf) -> int:
        args = ElementTypeArgs(struct_size=ctypes.sizeof(ElementTypeArgs),
                               buffer=buf)
        assert_no_error(api, api.PJRT_Buffer_ElementType(ctypes.byref(args)))
        return args.type

    def buffer_to_array_typed(buf, n_elem: int, typecode: str) -> list:
        """Read a buffer with the element type it declares — pjrt_elementwise_test's
        buffer_to_array is f32-hardcoded, which reinterprets i32 bytes as
        f32 bit patterns (exactly the hazard the dtype declaration fixes)."""
        out = array.array(typecode, [0] * n_elem)
        addr, _ = out.buffer_info()
        args = PJRT_Buffer_ToHostBuffer_Args(
            struct_size=ctypes.sizeof(PJRT_Buffer_ToHostBuffer_Args),
            src=buf,
            dst=addr,
            dst_size=n_elem * out.itemsize,
        )
        assert_no_error(api, api.PJRT_Buffer_ToHostBuffer(ctypes.byref(args)))
        return list(out)

    def expect_execute_error(name: str, exe, inputs) -> None:
        try:
            execute_one_output(api, exe, inputs)
        except (AssertionError, RuntimeError) as e:
            msg = str(e)
            check(name, "type/shape mismatch" in msg, msg[:160])
            return
        check(name, False, "execute succeeded; expected a typed mismatch error")

    # i32 identity — the shape of the one known legacy-path i32-output
    # artifact (no jax_inputs/jax_outputs recorded for identity programs).
    IDENTITY_I32_MLIR = (
        b"module {\n"
        b"  func.func @main(%a: tensor<4xi32>) -> tensor<4xi32> {\n"
        b"    return %a : tensor<4xi32>\n"
        b"  }\n"
        b"}\n"
    )
    # f32 add — for the input-validation checks.
    ADD_F32_MLIR = (
        b"module {\n"
        b"  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n"
        b"    %0 = stablehlo.add %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>\n"
        b"    return %0 : tensor<4xf32>\n"
        b"  }\n"
        b"}\n"
    )

    print("compiling i32 identity (simulator backend, ~2-3 min first time)...")
    exe_id = compile_program(api, client, IDENTITY_I32_MLIR)
    print("compiling f32 add...")
    exe_add = compile_program(api, client, ADD_F32_MLIR)

    # 1. Output dtype declaration.
    a = array.array("i", [1, -2, 3, -4])
    a_buf = make_buffer(api, client, a, (4,), pjrt_type=PJRT_Buffer_Type_S32)
    out = execute_one_output(api, exe_id, [a_buf])
    t = buffer_element_type(out)
    check("i32 identity output declares S32", t == PJRT_Buffer_Type_S32,
          f"element_type={t} (want {PJRT_Buffer_Type_S32})")
    got = buffer_to_array_typed(out, 4, "i")
    check("i32 identity values round-trip", got == [1, -2, 3, -4], str(got))

    # 2. Execute input validation on the simulator path.
    f = array.array("f", [1.0, 2.0, 3.0, 4.0])
    g = array.array("f", [10.0, 20.0, 30.0, 40.0])
    f_buf = make_buffer(api, client, f, (4,))
    g_buf = make_buffer(api, client, g, (4,))
    out = execute_one_output(api, exe_add, [f_buf, g_buf])
    check("f32 add still executes",
          buffer_to_array_typed(out, 4, "f") == [11.0, 22.0, 33.0, 44.0])

    i_buf = make_buffer(api, client, a, (4,), pjrt_type=PJRT_Buffer_Type_S32)
    expect_execute_error("wrong-dtype input rejected", exe_add, [i_buf, g_buf])

    f8 = array.array("f", [1.0] * 8)
    f8_buf = make_buffer(api, client, f8, (8,))
    expect_execute_error("wrong-shape input rejected", exe_add, [f8_buf, g_buf])

    print()
    if FAILED:
        print(f"FAILED: {len(FAILED)} checks: {FAILED}")
        return 1
    print("ALL OK — simulator type declarations and input validation")
    return 0


if __name__ == "__main__":
    sys.exit(main())
