#!/usr/bin/env python3
"""S1c — numeric correctness for stablehlo.add and stablehlo.multiply
on the host-interpreter path.

Three programs, each end-to-end:
  1. `f(a, b) = a + b`        — single binary op
  2. `f(a, b) = a * b`        — different op kind
  3. `f(a, b, c) = (a + b) * c` — exercises SSA tracking across ops

JAX-free; ctypes + array.
"""
from __future__ import annotations
import array
import ctypes
import math
import os
import random
import sys

# ---- Reuse the round-trip test's struct definitions by importing it -----
# Avoid duplicating 200+ lines of PJRT_Api fields.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pjrt_roundtrip_test import (  # noqa: E402
    PJRT_Api,
    PJRT_Buffer_Type_F32,
    PJRT_HostBufferSemantics_kImmutableOnlyDuringCall,
    PJRT_Program,
    PJRT_Client_Create_Args,
    PJRT_Client_BufferFromHostBuffer_Args,
    PJRT_Client_Compile_Args,
    PJRT_LoadedExecutable_Execute_Args,
    PJRT_Buffer_ToHostBuffer_Args,
    assert_no_error,
)

# PJRT_Buffer_Type enum values. See third_party/pjrt_c_api.h.
PJRT_Buffer_Type_PRED = 1
PJRT_Buffer_Type_S32 = 4
PJRT_Buffer_Type_S64 = 5
PJRT_Buffer_Type_F16 = 10
PJRT_Buffer_Type_BF16 = 13


# ---- helpers -------------------------------------------------------------


def make_buffer(api, client, host_array, shape, pjrt_type=PJRT_Buffer_Type_F32):
    n_elem = 1
    for d in shape:
        n_elem *= d
    assert len(host_array) == n_elem
    addr, _ = host_array.buffer_info()
    # Rank-0 scalars use a 1-element ctypes array (unused by the plugin since
    # num_dims=0). ctypes refuses a zero-length array constructor on macOS.
    n_dims_for_alloc = max(len(shape), 1)
    dims = (ctypes.c_int64 * n_dims_for_alloc)(*shape) if shape else \
        (ctypes.c_int64 * 1)(0)
    args = PJRT_Client_BufferFromHostBuffer_Args(
        struct_size=ctypes.sizeof(PJRT_Client_BufferFromHostBuffer_Args),
        client=client,
        data=addr,
        type=pjrt_type,
        dims=dims,
        num_dims=len(shape),
        host_buffer_semantics=PJRT_HostBufferSemantics_kImmutableOnlyDuringCall,
    )
    assert_no_error(api, api.PJRT_Client_BufferFromHostBuffer(ctypes.byref(args)))
    return args.buffer


def buffer_to_pred_array(api, buffer, n_elem):
    """ToHost into a uint8 (PRED) buffer."""
    out = array.array("B", [0] * n_elem)
    addr, _ = out.buffer_info()
    args = PJRT_Buffer_ToHostBuffer_Args(
        struct_size=ctypes.sizeof(PJRT_Buffer_ToHostBuffer_Args),
        src=buffer,
        dst=addr,
        dst_size=n_elem,
    )
    assert_no_error(api, api.PJRT_Buffer_ToHostBuffer(ctypes.byref(args)))
    return out


def buffer_to_int32_array(api, buffer, n_elem):
    out = array.array("i", [0] * n_elem)
    assert out.itemsize == 4, f"expected i to be 4 bytes, got {out.itemsize}"
    addr, _ = out.buffer_info()
    args = PJRT_Buffer_ToHostBuffer_Args(
        struct_size=ctypes.sizeof(PJRT_Buffer_ToHostBuffer_Args),
        src=buffer,
        dst=addr,
        dst_size=n_elem * 4,
    )
    assert_no_error(api, api.PJRT_Buffer_ToHostBuffer(ctypes.byref(args)))
    return out


def buffer_to_u16_array(api, buffer, n_elem):
    """ToHost into a 2-byte/elem buffer (BF16 / F16 raw bits)."""
    import struct
    out = bytearray(n_elem * 2)
    addr = (ctypes.c_uint16 * n_elem).from_buffer(out)
    args = PJRT_Buffer_ToHostBuffer_Args(
        struct_size=ctypes.sizeof(PJRT_Buffer_ToHostBuffer_Args),
        src=buffer,
        dst=ctypes.cast(addr, ctypes.c_void_p),
        dst_size=n_elem * 2,
    )
    assert_no_error(api, api.PJRT_Buffer_ToHostBuffer(ctypes.byref(args)))
    return struct.unpack(f"<{n_elem}H", bytes(out))


def f32_to_bf16(f):
    """Round-to-nearest-even f32 -> bf16 bit pattern (uint16)."""
    import struct
    bits = struct.unpack("<I", struct.pack("<f", f))[0]
    # Round-to-nearest-even: add 0x7FFF + (low bit of upper 16)
    bias = 0x7FFF + ((bits >> 16) & 1)
    bits = (bits + bias) & 0xFFFFFFFF
    return (bits >> 16) & 0xFFFF


def bf16_to_f32(b):
    import struct
    return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]


def f32_to_f16(f):
    """Use struct 'e' format (IEEE 754 half-precision)."""
    import struct
    return struct.unpack("<H", struct.pack("<e", f))[0]


def f16_to_f32(b):
    import struct
    return struct.unpack("<e", struct.pack("<H", b))[0]


def compile_program(api, client, mlir_text: bytes):
    program = PJRT_Program(
        struct_size=ctypes.sizeof(PJRT_Program),
        code=ctypes.c_char_p(mlir_text),
        code_size=len(mlir_text),
        format=ctypes.c_char_p(b"mlir"),
        format_size=len(b"mlir"),
    )
    args = PJRT_Client_Compile_Args(
        struct_size=ctypes.sizeof(PJRT_Client_Compile_Args),
        client=client,
        program=ctypes.pointer(program),
    )
    assert_no_error(api, api.PJRT_Client_Compile(ctypes.byref(args)))
    return args.executable


def execute_outputs(api, executable, inputs, num_outputs):
    """Execute a multi-output program; returns a list of PJRT_Buffer pointers."""
    n_in = len(inputs)
    in_buf_ptrs = (ctypes.c_void_p * max(n_in, 1))(*(inputs or [0]))
    in_dev_ptrs = (ctypes.POINTER(ctypes.c_void_p) * 1)(in_buf_ptrs)
    out_buf_ptrs = (ctypes.c_void_p * num_outputs)(*([0] * num_outputs))
    out_dev_ptrs = (ctypes.POINTER(ctypes.c_void_p) * 1)(out_buf_ptrs)
    complete_events = (ctypes.c_void_p * 1)(0)
    args = PJRT_LoadedExecutable_Execute_Args(
        struct_size=ctypes.sizeof(PJRT_LoadedExecutable_Execute_Args),
        executable=executable,
        argument_lists=in_dev_ptrs,
        num_devices=1,
        num_args=n_in,
        output_lists=out_dev_ptrs,
        device_complete_events=complete_events,
    )
    assert_no_error(api, api.PJRT_LoadedExecutable_Execute(ctypes.byref(args)))
    return [out_buf_ptrs[i] for i in range(num_outputs)]


def execute_one_output(api, executable, inputs):
    # PJRT expects argument_lists to be a non-null pointer even when num_args
    # is zero — pass a 1-slot inner array (unused) and num_args=0.
    n_in = len(inputs)
    in_buf_ptrs = (ctypes.c_void_p * max(n_in, 1))(*(inputs or [0]))
    in_dev_ptrs = (ctypes.POINTER(ctypes.c_void_p) * 1)(in_buf_ptrs)
    out_buf_ptrs = (ctypes.c_void_p * 1)(0)
    out_dev_ptrs = (ctypes.POINTER(ctypes.c_void_p) * 1)(out_buf_ptrs)
    complete_events = (ctypes.c_void_p * 1)(0)
    args = PJRT_LoadedExecutable_Execute_Args(
        struct_size=ctypes.sizeof(PJRT_LoadedExecutable_Execute_Args),
        executable=executable,
        argument_lists=in_dev_ptrs,
        num_devices=1,
        num_args=n_in,
        output_lists=out_dev_ptrs,
        device_complete_events=complete_events,
    )
    assert_no_error(api, api.PJRT_LoadedExecutable_Execute(ctypes.byref(args)))
    return out_buf_ptrs[0]


def buffer_to_array(api, buffer, n_elem):
    out = array.array("f", [0.0] * n_elem)
    addr, _ = out.buffer_info()
    args = PJRT_Buffer_ToHostBuffer_Args(
        struct_size=ctypes.sizeof(PJRT_Buffer_ToHostBuffer_Args),
        src=buffer,
        dst=addr,
        dst_size=n_elem * 4,
    )
    assert_no_error(api, api.PJRT_Buffer_ToHostBuffer(ctypes.byref(args)))
    return out


def approx_equal(xs, ys, *, atol=1e-6) -> bool:
    if len(xs) != len(ys):
        return False
    return all(math.isclose(x, y, rel_tol=0, abs_tol=atol) for x, y in zip(xs, ys))


# ---- programs ------------------------------------------------------------


ADD_MLIR = b"""\
module {
  func.func @main(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xf32> {
    %0 = "stablehlo.add"(%a, %b) : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
"""

MUL_MLIR = b"""\
module {
  func.func @main(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xf32> {
    %0 = "stablehlo.multiply"(%a, %b) : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
"""

# (a + b) * c — exercises SSA tracking: the multiply consumes the add's result,
# not a function argument.
CHAINED_MLIR = b"""\
module {
  func.func @main(%a: tensor<6xf32>, %b: tensor<6xf32>, %c: tensor<6xf32>) -> tensor<6xf32> {
    %sum = "stablehlo.add"(%a, %b) : (tensor<6xf32>, tensor<6xf32>) -> tensor<6xf32>
    %out = "stablehlo.multiply"(%sum, %c) : (tensor<6xf32>, tensor<6xf32>) -> tensor<6xf32>
    return %out : tensor<6xf32>
  }
}
"""

SUB_MLIR = b"""\
module {
  func.func @main(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xf32> {
    %0 = "stablehlo.subtract"(%a, %b) : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
"""

NEGATE_MLIR = b"""\
module {
  func.func @main(%a: tensor<8xf32>) -> tensor<8xf32> {
    %0 = "stablehlo.negate"(%a) : (tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
"""

COMPARE_LT_MLIR = b"""\
module {
  func.func @main(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xi1> {
    %0 = "stablehlo.compare"(%a, %b) {comparison_direction = "LT"} :
        (tensor<8xf32>, tensor<8xf32>) -> tensor<8xi1>
    return %0 : tensor<8xi1>
  }
}
"""

SELECT_MLIR = b"""\
module {
  func.func @main(%p: tensor<8xi1>, %t: tensor<8xf32>, %f: tensor<8xf32>) -> tensor<8xf32> {
    %0 = "stablehlo.select"(%p, %t, %f) :
        (tensor<8xi1>, tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
"""

# abs(a) = select(a < 0, -a, a). Exercises compare + negate + select chained
# together via SSA — the abs idiom JAX produces for `jnp.abs`.
ABS_VIA_SELECT_MLIR = b"""\
module {
  func.func @main(%a: tensor<8xf32>, %zero: tensor<8xf32>) -> tensor<8xf32> {
    %lt = "stablehlo.compare"(%a, %zero) {comparison_direction = "LT"} :
        (tensor<8xf32>, tensor<8xf32>) -> tensor<8xi1>
    %neg = "stablehlo.negate"(%a) : (tensor<8xf32>) -> tensor<8xf32>
    %out = "stablehlo.select"(%lt, %neg, %a) :
        (tensor<8xi1>, tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
    return %out : tensor<8xf32>
  }
}
"""


def unary_mlir(op: str) -> bytes:
    """Build a single-op unary stablehlo program: f(a) = op(a)."""
    return (
        b"module {\n"
        b"  func.func @main(%a: tensor<8xf32>) -> tensor<8xf32> {\n"
        b"    %0 = \"stablehlo." + op.encode() + b"\"(%a) : (tensor<8xf32>) -> tensor<8xf32>\n"
        b"    return %0 : tensor<8xf32>\n"
        b"  }\n"
        b"}\n"
    )


def binary_mlir(op: str) -> bytes:
    """Build a single-op binary stablehlo program: f(a, b) = op(a, b)."""
    return (
        b"module {\n"
        b"  func.func @main(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xf32> {\n"
        b"    %0 = \"stablehlo." + op.encode() + b"\"(%a, %b) : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>\n"
        b"    return %0 : tensor<8xf32>\n"
        b"  }\n"
        b"}\n"
    )


# x * rsqrt(x*x + eps) — the inner kernel of an RMSNorm-style normalization,
# minus the reduce step. Exercises {multiply, add, rsqrt} chained through SSA.
RSQRT_CHAIN_MLIR = b"""\
module {
  func.func @main(%x: tensor<8xf32>, %eps: tensor<8xf32>) -> tensor<8xf32> {
    %sq  = "stablehlo.multiply"(%x, %x)   : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
    %adj = "stablehlo.add"(%sq, %eps)     : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
    %r   = "stablehlo.rsqrt"(%adj)        : (tensor<8xf32>) -> tensor<8xf32>
    %y   = "stablehlo.multiply"(%x, %r)   : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
    return %y : tensor<8xf32>
  }
}
"""

# Pure constant: f() = [10.0, 20.0, 30.0, 40.0]. No inputs.
PURE_CONSTANT_MLIR = b"""\
module {
  func.func @main() -> tensor<4xf32> {
    %0 = "stablehlo.constant"() {
      value = dense<[10.0, 20.0, 30.0, 40.0]> : tensor<4xf32>
    } : () -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
"""

# Constant as an operand of compute: f(x) = x + [1, 2, 3, 4, 5, 6, 7, 8].
CONSTANT_ADD_MLIR = b"""\
module {
  func.func @main(%x: tensor<8xf32>) -> tensor<8xf32> {
    %c = "stablehlo.constant"() {
      value = dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]> : tensor<8xf32>
    } : () -> tensor<8xf32>
    %0 = "stablehlo.add"(%x, %c) : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
"""

# Splat constant — a single value broadcast over the tensor shape.
SPLAT_CONSTANT_MLIR = b"""\
module {
  func.func @main(%x: tensor<8xf32>) -> tensor<8xf32> {
    %c = "stablehlo.constant"() {value = dense<2.5> : tensor<8xf32>} : () -> tensor<8xf32>
    %0 = "stablehlo.multiply"(%x, %c) : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
"""

# Pure scalar broadcast: f() = broadcast(3.14 : scalar) -> 4-vector
SCALAR_BROADCAST_MLIR = b"""\
module {
  func.func @main() -> tensor<4xf32> {
    %s = "stablehlo.constant"() {value = dense<3.14> : tensor<f32>} : () -> tensor<f32>
    %0 = "stablehlo.broadcast_in_dim"(%s) {broadcast_dimensions = array<i64>} :
        (tensor<f32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
"""

# JAX's `x + 1.0` idiom — a scalar constant broadcast to match the vector.
# This is what JAX emits for any scalar-with-tensor arithmetic.
JAX_SCALAR_ADD_MLIR = b"""\
module {
  func.func @main(%x: tensor<8xf32>) -> tensor<8xf32> {
    %s = "stablehlo.constant"() {value = dense<1.0> : tensor<f32>} : () -> tensor<f32>
    %b = "stablehlo.broadcast_in_dim"(%s) {broadcast_dimensions = array<i64>} :
        (tensor<f32>) -> tensor<8xf32>
    %0 = "stablehlo.add"(%x, %b) : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
"""

# Vector → matrix broadcast: broadcast a 4-vector across axis 1 of a 4x3 result.
# Each row of the output is one element of the input, repeated 3 times.
VEC_TO_MAT_AXIS0_MLIR = b"""\
module {
  func.func @main(%v: tensor<4xf32>) -> tensor<4x3xf32> {
    %0 = "stablehlo.broadcast_in_dim"(%v) {broadcast_dimensions = array<i64: 0>} :
        (tensor<4xf32>) -> tensor<4x3xf32>
    return %0 : tensor<4x3xf32>
  }
}
"""

# Vector → matrix broadcast along axis 1: broadcast a 3-vector across axis 0.
# Each column of the output is one element of the input, repeated 4 times.
VEC_TO_MAT_AXIS1_MLIR = b"""\
module {
  func.func @main(%v: tensor<3xf32>) -> tensor<4x3xf32> {
    %0 = "stablehlo.broadcast_in_dim"(%v) {broadcast_dimensions = array<i64: 1>} :
        (tensor<3xf32>) -> tensor<4x3xf32>
    return %0 : tensor<4x3xf32>
  }
}
"""

CONVERT_F32_TO_I32_MLIR = b"""\
module {
  func.func @main(%x: tensor<8xf32>) -> tensor<8xi32> {
    %0 = "stablehlo.convert"(%x) : (tensor<8xf32>) -> tensor<8xi32>
    return %0 : tensor<8xi32>
  }
}
"""

CONVERT_I32_TO_F32_MLIR = b"""\
module {
  func.func @main(%x: tensor<8xi32>) -> tensor<8xf32> {
    %0 = "stablehlo.convert"(%x) : (tensor<8xi32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
"""

CONVERT_PRED_TO_F32_MLIR = b"""\
module {
  func.func @main(%x: tensor<8xi1>) -> tensor<8xf32> {
    %0 = "stablehlo.convert"(%x) : (tensor<8xi1>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
"""

CONVERT_F32_TO_PRED_MLIR = b"""\
module {
  func.func @main(%x: tensor<8xf32>) -> tensor<8xi1> {
    %0 = "stablehlo.convert"(%x) : (tensor<8xf32>) -> tensor<8xi1>
    return %0 : tensor<8xi1>
  }
}
"""

CONVERT_F32_TO_BF16_MLIR = b"""\
module {
  func.func @main(%x: tensor<8xf32>) -> tensor<8xbf16> {
    %0 = "stablehlo.convert"(%x) : (tensor<8xf32>) -> tensor<8xbf16>
    return %0 : tensor<8xbf16>
  }
}
"""

CONVERT_BF16_TO_F32_MLIR = b"""\
module {
  func.func @main(%x: tensor<8xbf16>) -> tensor<8xf32> {
    %0 = "stablehlo.convert"(%x) : (tensor<8xbf16>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
"""

CONVERT_F32_TO_F16_MLIR = b"""\
module {
  func.func @main(%x: tensor<8xf32>) -> tensor<8xf16> {
    %0 = "stablehlo.convert"(%x) : (tensor<8xf32>) -> tensor<8xf16>
    return %0 : tensor<8xf16>
  }
}
"""

CONVERT_F16_TO_F32_MLIR = b"""\
module {
  func.func @main(%x: tensor<8xf16>) -> tensor<8xf32> {
    %0 = "stablehlo.convert"(%x) : (tensor<8xf16>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
"""

BF16_ADD_MLIR = b"""\
module {
  func.func @main(%a: tensor<4xbf16>, %b: tensor<4xbf16>) -> tensor<4xbf16> {
    %0 = "stablehlo.add"(%a, %b) : (tensor<4xbf16>, tensor<4xbf16>) -> tensor<4xbf16>
    return %0 : tensor<4xbf16>
  }
}
"""

F16_MUL_MLIR = b"""\
module {
  func.func @main(%a: tensor<4xf16>, %b: tensor<4xf16>) -> tensor<4xf16> {
    %0 = "stablehlo.multiply"(%a, %b) : (tensor<4xf16>, tensor<4xf16>) -> tensor<4xf16>
    return %0 : tensor<4xf16>
  }
}
"""

BF16_TANH_MLIR = b"""\
module {
  func.func @main(%a: tensor<4xbf16>) -> tensor<4xbf16> {
    %0 = "stablehlo.tanh"(%a) : (tensor<4xbf16>) -> tensor<4xbf16>
    return %0 : tensor<4xbf16>
  }
}
"""

# bf16 matmul: A[2,3] @ B[3,4] -> C[2,4], all in bf16. Compute happens in
# f32 (typical mixed-precision pattern) and the result is rounded to bf16.
BF16_MATMUL_MLIR = b"""\
module {
  func.func @main(%a: tensor<2x3xbf16>, %b: tensor<3x4xbf16>) -> tensor<2x4xbf16> {
    %0 = "stablehlo.dot_general"(%a, %b) {
      lhs_batching_dimensions = array<i64>,
      rhs_batching_dimensions = array<i64>,
      lhs_contracting_dimensions = array<i64: 1>,
      rhs_contracting_dimensions = array<i64: 0>
    } : (tensor<2x3xbf16>, tensor<3x4xbf16>) -> tensor<2x4xbf16>
    return %0 : tensor<2x4xbf16>
  }
}
"""

# Full single-head self-attention in bf16. Exercises: bf16 transpose,
# bf16 dot_general, bf16 reduce (max + sum), bf16 broadcast_in_dim, bf16
# subtract / exp / divide, bf16 constant. The complete softmax+@V pipeline
# in bf16 — the mixed-precision pattern JAX emits for fp16/bf16 training.
# bf16 layout ops + bf16 convolution. Tests slice/pad/concat/transpose/conv
# all running in bf16 in one shot.
BF16_CONV_MLIR = b"""\
module {
  func.func @main(%x: tensor<1x4x4x2xbf16>, %w: tensor<3x3x2x3xbf16>)
      -> tensor<1x2x2x3xbf16> {
    %0 = "stablehlo.convolution"(%x, %w) {
      window_strides                   = array<i64: 1, 1>,
      input_batch_dimension            = 0 : i64,
      input_feature_dimension          = 3 : i64,
      input_spatial_dimensions         = array<i64: 1, 2>,
      kernel_input_feature_dimension   = 2 : i64,
      kernel_output_feature_dimension  = 3 : i64,
      kernel_spatial_dimensions        = array<i64: 0, 1>,
      output_batch_dimension           = 0 : i64,
      output_feature_dimension         = 3 : i64,
      output_spatial_dimensions        = array<i64: 1, 2>
    } : (tensor<1x4x4x2xbf16>, tensor<3x3x2x3xbf16>) -> tensor<1x2x2x3xbf16>
    return %0 : tensor<1x2x2x3xbf16>
  }
}
"""

# bf16 max-pool: tests reduce_window in bf16.
BF16_MAX_POOL_MLIR = b"""\
module {
  func.func @main(%x: tensor<1x4x4x1xbf16>) -> tensor<1x2x2x1xbf16> {
    %init = "stablehlo.constant"() {value = dense<-3.0e38> : tensor<bf16>} : () -> tensor<bf16>
    %0 = "stablehlo.reduce_window"(%x, %init) ({
    ^bb0(%a: tensor<bf16>, %b: tensor<bf16>):
      %m = "stablehlo.maximum"(%a, %b) :
          (tensor<bf16>, tensor<bf16>) -> tensor<bf16>
      "stablehlo.return"(%m) : (tensor<bf16>) -> ()
    }) {
      window_dimensions = array<i64: 1, 2, 2, 1>,
      window_strides    = array<i64: 1, 2, 2, 1>
    } : (tensor<1x4x4x1xbf16>, tensor<bf16>) -> tensor<1x2x2x1xbf16>
    return %0 : tensor<1x2x2x1xbf16>
  }
}
"""

# bf16 gather (embedding lookup) — tests the byte-copy gather path.
BF16_GATHER_MLIR = b"""\
module {
  func.func @main(%emb: tensor<5x4xbf16>, %ix: tensor<3xi32>) -> tensor<3x4xbf16> {
    %0 = "stablehlo.gather"(%emb, %ix) {
      offset_dims            = array<i64: 1>,
      collapsed_slice_dims   = array<i64: 0>,
      start_index_map        = array<i64: 0>,
      slice_sizes            = array<i64: 1, 4>,
      index_vector_dim       = 1 : i64
    } : (tensor<5x4xbf16>, tensor<3xi32>) -> tensor<3x4xbf16>
    return %0 : tensor<3x4xbf16>
  }
}
"""

BF16_ATTENTION_MLIR = b"""\
module {
  func.func @main(%q: tensor<3x4xbf16>, %k: tensor<3x4xbf16>, %v: tensor<3x4xbf16>)
      -> tensor<3x4xbf16> {
    %kt = "stablehlo.transpose"(%k) {permutation = array<i64: 1, 0>} :
        (tensor<3x4xbf16>) -> tensor<4x3xbf16>
    %logits = "stablehlo.dot_general"(%q, %kt) {
      lhs_batching_dimensions = array<i64>,
      rhs_batching_dimensions = array<i64>,
      lhs_contracting_dimensions = array<i64: 1>,
      rhs_contracting_dimensions = array<i64: 0>
    } : (tensor<3x4xbf16>, tensor<4x3xbf16>) -> tensor<3x3xbf16>

    %ninf = "stablehlo.constant"() {value = dense<-3.0e38> : tensor<bf16>} :
        () -> tensor<bf16>
    %zero = "stablehlo.constant"() {value = dense<0.0> : tensor<bf16>} :
        () -> tensor<bf16>

    %maxr = "stablehlo.reduce"(%logits, %ninf) ({
    ^bb0(%a: tensor<bf16>, %b: tensor<bf16>):
      %m = "stablehlo.maximum"(%a, %b) :
          (tensor<bf16>, tensor<bf16>) -> tensor<bf16>
      "stablehlo.return"(%m) : (tensor<bf16>) -> ()
    }) {dimensions = array<i64: 1>} :
        (tensor<3x3xbf16>, tensor<bf16>) -> tensor<3xbf16>
    %max_bc = "stablehlo.broadcast_in_dim"(%maxr) {broadcast_dimensions = array<i64: 0>} :
        (tensor<3xbf16>) -> tensor<3x3xbf16>
    %sh = "stablehlo.subtract"(%logits, %max_bc) :
        (tensor<3x3xbf16>, tensor<3x3xbf16>) -> tensor<3x3xbf16>
    %e = "stablehlo.exponential"(%sh) :
        (tensor<3x3xbf16>) -> tensor<3x3xbf16>
    %sumr = "stablehlo.reduce"(%e, %zero) ({
    ^bb0(%a: tensor<bf16>, %b: tensor<bf16>):
      %s = "stablehlo.add"(%a, %b) :
          (tensor<bf16>, tensor<bf16>) -> tensor<bf16>
      "stablehlo.return"(%s) : (tensor<bf16>) -> ()
    }) {dimensions = array<i64: 1>} :
        (tensor<3x3xbf16>, tensor<bf16>) -> tensor<3xbf16>
    %sum_bc = "stablehlo.broadcast_in_dim"(%sumr) {broadcast_dimensions = array<i64: 0>} :
        (tensor<3xbf16>) -> tensor<3x3xbf16>
    %weights = "stablehlo.divide"(%e, %sum_bc) :
        (tensor<3x3xbf16>, tensor<3x3xbf16>) -> tensor<3x3xbf16>

    %out = "stablehlo.dot_general"(%weights, %v) {
      lhs_batching_dimensions = array<i64>,
      rhs_batching_dimensions = array<i64>,
      lhs_contracting_dimensions = array<i64: 1>,
      rhs_contracting_dimensions = array<i64: 0>
    } : (tensor<3x3xbf16>, tensor<3x4xbf16>) -> tensor<3x4xbf16>
    return %out : tensor<3x4xbf16>
  }
}
"""

# 1D -> 2D reshape: f32[8] -> f32[2,4]
RESHAPE_1D_TO_2D_MLIR = b"""\
module {
  func.func @main(%x: tensor<8xf32>) -> tensor<2x4xf32> {
    %0 = "stablehlo.reshape"(%x) : (tensor<8xf32>) -> tensor<2x4xf32>
    return %0 : tensor<2x4xf32>
  }
}
"""

# 2D -> 1D reshape: f32[2,4] -> f32[8]
RESHAPE_2D_TO_1D_MLIR = b"""\
module {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<8xf32> {
    %0 = "stablehlo.reshape"(%x) : (tensor<2x4xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
"""

# 3D -> 2D reshape: f32[2,3,4] -> f32[6,4]
RESHAPE_3D_TO_2D_MLIR = b"""\
module {
  func.func @main(%x: tensor<2x3x4xf32>) -> tensor<6x4xf32> {
    %0 = "stablehlo.reshape"(%x) : (tensor<2x3x4xf32>) -> tensor<6x4xf32>
    return %0 : tensor<6x4xf32>
  }
}
"""

# Matrix transpose: f32[2,3] -> f32[3,2] (perm = [1, 0])
TRANSPOSE_2D_MLIR = b"""\
module {
  func.func @main(%x: tensor<2x3xf32>) -> tensor<3x2xf32> {
    %0 = "stablehlo.transpose"(%x) {permutation = array<i64: 1, 0>} :
        (tensor<2x3xf32>) -> tensor<3x2xf32>
    return %0 : tensor<3x2xf32>
  }
}
"""

# 3D rotation: f32[2,3,4] -> f32[3,4,2] (perm = [1, 2, 0])
TRANSPOSE_3D_MLIR = b"""\
module {
  func.func @main(%x: tensor<2x3x4xf32>) -> tensor<3x4x2xf32> {
    %0 = "stablehlo.transpose"(%x) {permutation = array<i64: 1, 2, 0>} :
        (tensor<2x3x4xf32>) -> tensor<3x4x2xf32>
    return %0 : tensor<3x4x2xf32>
  }
}
"""

# Identity permutation: should be a no-op (output bytes == input bytes).
TRANSPOSE_IDENTITY_MLIR = b"""\
module {
  func.func @main(%x: tensor<3x4xf32>) -> tensor<3x4xf32> {
    %0 = "stablehlo.transpose"(%x) {permutation = array<i64: 0, 1>} :
        (tensor<3x4xf32>) -> tensor<3x4xf32>
    return %0 : tensor<3x4xf32>
  }
}
"""

# 1D dense slice: x[2:7] from f32[10]
SLICE_1D_DENSE_MLIR = b"""\
module {
  func.func @main(%x: tensor<10xf32>) -> tensor<5xf32> {
    %0 = "stablehlo.slice"(%x) {
      start_indices = array<i64: 2>,
      limit_indices = array<i64: 7>,
      strides = array<i64: 1>
    } : (tensor<10xf32>) -> tensor<5xf32>
    return %0 : tensor<5xf32>
  }
}
"""

# 1D strided slice: x[0:10:2] from f32[10] -> f32[5]
SLICE_1D_STRIDED_MLIR = b"""\
module {
  func.func @main(%x: tensor<10xf32>) -> tensor<5xf32> {
    %0 = "stablehlo.slice"(%x) {
      start_indices = array<i64: 0>,
      limit_indices = array<i64: 10>,
      strides = array<i64: 2>
    } : (tensor<10xf32>) -> tensor<5xf32>
    return %0 : tensor<5xf32>
  }
}
"""

# 2D top-left square: x[0:2, 0:2] from f32[4,4]
SLICE_2D_MLIR = b"""\
module {
  func.func @main(%x: tensor<4x4xf32>) -> tensor<2x2xf32> {
    %0 = "stablehlo.slice"(%x) {
      start_indices = array<i64: 0, 0>,
      limit_indices = array<i64: 2, 2>,
      strides = array<i64: 1, 1>
    } : (tensor<4x4xf32>) -> tensor<2x2xf32>
    return %0 : tensor<2x2xf32>
  }
}
"""

# Sum reduction along axis 0: f32[4,3] -> f32[3]
REDUCE_SUM_AXIS0_MLIR = b"""\
module {
  func.func @main(%x: tensor<4x3xf32>, %init: tensor<f32>) -> tensor<3xf32> {
    %0 = "stablehlo.reduce"(%x, %init) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%s) : (tensor<f32>) -> ()
    }) {dimensions = array<i64: 0>} :
        (tensor<4x3xf32>, tensor<f32>) -> tensor<3xf32>
    return %0 : tensor<3xf32>
  }
}
"""

# Sum reduction along axis 1: f32[2,4] -> f32[2]
REDUCE_SUM_AXIS1_MLIR = b"""\
module {
  func.func @main(%x: tensor<2x4xf32>, %init: tensor<f32>) -> tensor<2xf32> {
    %0 = "stablehlo.reduce"(%x, %init) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%s) : (tensor<f32>) -> ()
    }) {dimensions = array<i64: 1>} :
        (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>
    return %0 : tensor<2xf32>
  }
}
"""

# Full reduction to scalar: f32[2,3] -> f32 (sum)
REDUCE_SUM_ALL_MLIR = b"""\
module {
  func.func @main(%x: tensor<2x3xf32>, %init: tensor<f32>) -> tensor<f32> {
    %0 = "stablehlo.reduce"(%x, %init) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%s) : (tensor<f32>) -> ()
    }) {dimensions = array<i64: 0, 1>} :
        (tensor<2x3xf32>, tensor<f32>) -> tensor<f32>
    return %0 : tensor<f32>
  }
}
"""

# Max reduction along axis 0: f32[3,4] -> f32[4] (init = -1e38, ≈ -inf)
REDUCE_MAX_AXIS0_MLIR = b"""\
module {
  func.func @main(%x: tensor<3x4xf32>, %init: tensor<f32>) -> tensor<4xf32> {
    %0 = "stablehlo.reduce"(%x, %init) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %m = "stablehlo.maximum"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%m) : (tensor<f32>) -> ()
    }) {dimensions = array<i64: 0>} :
        (tensor<3x4xf32>, tensor<f32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
"""

# Row-wise softmax over f32[2,4]. Same lowering JAX emits for jnp.nn.softmax.
# Uses: stablehlo.{constant, reduce(max), broadcast_in_dim, subtract, exp,
#                  reduce(add), divide}.
SOFTMAX_MLIR = b"""\
module {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %ninf = "stablehlo.constant"() {value = dense<-3.4e38> : tensor<f32>} : () -> tensor<f32>
    %zero = "stablehlo.constant"() {value = dense<0.0> : tensor<f32>} : () -> tensor<f32>

    // row-wise max
    %max_r = "stablehlo.reduce"(%x, %ninf) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %m = "stablehlo.maximum"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%m) : (tensor<f32>) -> ()
    }) {dimensions = array<i64: 1>} : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>
    %max_bc = "stablehlo.broadcast_in_dim"(%max_r) {broadcast_dimensions = array<i64: 0>} :
        (tensor<2xf32>) -> tensor<2x4xf32>

    %shifted = "stablehlo.subtract"(%x, %max_bc) :
        (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
    %e = "stablehlo.exponential"(%shifted) : (tensor<2x4xf32>) -> tensor<2x4xf32>

    %sum_r = "stablehlo.reduce"(%e, %zero) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%s) : (tensor<f32>) -> ()
    }) {dimensions = array<i64: 1>} : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>
    %sum_bc = "stablehlo.broadcast_in_dim"(%sum_r) {broadcast_dimensions = array<i64: 0>} :
        (tensor<2xf32>) -> tensor<2x4xf32>
    %out = "stablehlo.divide"(%e, %sum_bc) :
        (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
    return %out : tensor<2x4xf32>
  }
}
"""

IOTA_1D_MLIR = b"""\
module {
  func.func @main() -> tensor<6xf32> {
    %0 = "stablehlo.iota"() {iota_dimension = 0 : i64} : () -> tensor<6xf32>
    return %0 : tensor<6xf32>
  }
}
"""

IOTA_2D_AXIS0_MLIR = b"""\
module {
  func.func @main() -> tensor<3x4xf32> {
    %0 = "stablehlo.iota"() {iota_dimension = 0 : i64} : () -> tensor<3x4xf32>
    return %0 : tensor<3x4xf32>
  }
}
"""

IOTA_2D_AXIS1_MLIR = b"""\
module {
  func.func @main() -> tensor<3x4xf32> {
    %0 = "stablehlo.iota"() {iota_dimension = 1 : i64} : () -> tensor<3x4xf32>
    return %0 : tensor<3x4xf32>
  }
}
"""

CONCAT_1D_MLIR = b"""\
module {
  func.func @main(%a: tensor<3xf32>, %b: tensor<2xf32>) -> tensor<5xf32> {
    %0 = "stablehlo.concatenate"(%a, %b) {dimension = 0 : i64} :
        (tensor<3xf32>, tensor<2xf32>) -> tensor<5xf32>
    return %0 : tensor<5xf32>
  }
}
"""

CONCAT_2D_AXIS0_MLIR = b"""\
module {
  func.func @main(%a: tensor<2x4xf32>, %b: tensor<3x4xf32>) -> tensor<5x4xf32> {
    %0 = "stablehlo.concatenate"(%a, %b) {dimension = 0 : i64} :
        (tensor<2x4xf32>, tensor<3x4xf32>) -> tensor<5x4xf32>
    return %0 : tensor<5x4xf32>
  }
}
"""

CONCAT_2D_AXIS1_MLIR = b"""\
module {
  func.func @main(%a: tensor<3x2xf32>, %b: tensor<3x4xf32>) -> tensor<3x6xf32> {
    %0 = "stablehlo.concatenate"(%a, %b) {dimension = 1 : i64} :
        (tensor<3x2xf32>, tensor<3x4xf32>) -> tensor<3x6xf32>
    return %0 : tensor<3x6xf32>
  }
}
"""

PAD_1D_MLIR = b"""\
module {
  func.func @main(%x: tensor<3xf32>, %pv: tensor<f32>) -> tensor<7xf32> {
    %0 = "stablehlo.pad"(%x, %pv) {
      edge_padding_low = array<i64: 2>,
      edge_padding_high = array<i64: 2>,
      interior_padding = array<i64: 0>
    } : (tensor<3xf32>, tensor<f32>) -> tensor<7xf32>
    return %0 : tensor<7xf32>
  }
}
"""

PAD_2D_MLIR = b"""\
module {
  func.func @main(%x: tensor<2x3xf32>, %pv: tensor<f32>) -> tensor<4x5xf32> {
    %0 = "stablehlo.pad"(%x, %pv) {
      edge_padding_low = array<i64: 1, 1>,
      edge_padding_high = array<i64: 1, 1>,
      interior_padding = array<i64: 0, 0>
    } : (tensor<2x3xf32>, tensor<f32>) -> tensor<4x5xf32>
    return %0 : tensor<4x5xf32>
  }
}
"""

DYNAMIC_SLICE_1D_MLIR = b"""\
module {
  func.func @main(%x: tensor<10xf32>, %s: tensor<i32>) -> tensor<4xf32> {
    %0 = "stablehlo.dynamic_slice"(%x, %s) {slice_sizes = array<i64: 4>} :
        (tensor<10xf32>, tensor<i32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
"""

DYNAMIC_SLICE_2D_MLIR = b"""\
module {
  func.func @main(%x: tensor<4x6xf32>, %r: tensor<i32>, %c: tensor<i32>)
      -> tensor<2x3xf32> {
    %0 = "stablehlo.dynamic_slice"(%x, %r, %c) {slice_sizes = array<i64: 2, 3>} :
        (tensor<4x6xf32>, tensor<i32>, tensor<i32>) -> tensor<2x3xf32>
    return %0 : tensor<2x3xf32>
  }
}
"""

DUS_1D_MLIR = b"""\
module {
  func.func @main(%x: tensor<10xf32>, %u: tensor<3xf32>, %s: tensor<i32>)
      -> tensor<10xf32> {
    %0 = "stablehlo.dynamic_update_slice"(%x, %u, %s) :
        (tensor<10xf32>, tensor<3xf32>, tensor<i32>) -> tensor<10xf32>
    return %0 : tensor<10xf32>
  }
}
"""

DUS_2D_MLIR = b"""\
module {
  func.func @main(%x: tensor<4x6xf32>, %u: tensor<2x3xf32>,
                  %r: tensor<i32>, %c: tensor<i32>) -> tensor<4x6xf32> {
    %0 = "stablehlo.dynamic_update_slice"(%x, %u, %r, %c) :
        (tensor<4x6xf32>, tensor<2x3xf32>, tensor<i32>, tensor<i32>) ->
        tensor<4x6xf32>
    return %0 : tensor<4x6xf32>
  }
}
"""

# Embedding lookup: gather(embeddings[V=5, D=4], indices[T=3]) -> [T=3, D=4]
# This is JAX's canonical embedding lookup pattern.
GATHER_EMBEDDING_MLIR = b"""\
module {
  func.func @main(%emb: tensor<5x4xf32>, %ix: tensor<3xi32>) -> tensor<3x4xf32> {
    %0 = "stablehlo.gather"(%emb, %ix) {
      offset_dims            = array<i64: 1>,
      collapsed_slice_dims   = array<i64: 0>,
      start_index_map        = array<i64: 0>,
      slice_sizes            = array<i64: 1, 4>,
      index_vector_dim       = 1 : i64
    } : (tensor<5x4xf32>, tensor<3xi32>) -> tensor<3x4xf32>
    return %0 : tensor<3x4xf32>
  }
}
"""

# Batched embedding lookup: gather(emb[V=5, D=4], indices[B=2, T=3]) -> [2,3,4]
GATHER_EMBEDDING_BATCHED_MLIR = b"""\
module {
  func.func @main(%emb: tensor<5x4xf32>, %ix: tensor<2x3xi32>)
      -> tensor<2x3x4xf32> {
    %0 = "stablehlo.gather"(%emb, %ix) {
      offset_dims            = array<i64: 2>,
      collapsed_slice_dims   = array<i64: 0>,
      start_index_map        = array<i64: 0>,
      slice_sizes            = array<i64: 1, 4>,
      index_vector_dim       = 2 : i64
    } : (tensor<5x4xf32>, tensor<2x3xi32>) -> tensor<2x3x4xf32>
    return %0 : tensor<2x3x4xf32>
  }
}
"""

SORT_1D_ASC_MLIR = b"""\
module {
  func.func @main(%x: tensor<8xf32>) -> tensor<8xf32> {
    %0 = "stablehlo.sort"(%x) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %c = "stablehlo.compare"(%a, %b) {comparison_direction = "LT"} :
          (tensor<f32>, tensor<f32>) -> tensor<i1>
      "stablehlo.return"(%c) : (tensor<i1>) -> ()
    }) {dimension = 0 : i64} : (tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
"""

SORT_1D_DESC_MLIR = b"""\
module {
  func.func @main(%x: tensor<8xf32>) -> tensor<8xf32> {
    %0 = "stablehlo.sort"(%x) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %c = "stablehlo.compare"(%a, %b) {comparison_direction = "GT"} :
          (tensor<f32>, tensor<f32>) -> tensor<i1>
      "stablehlo.return"(%c) : (tensor<i1>) -> ()
    }) {dimension = 0 : i64} : (tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
"""

SORT_2D_AXIS1_MLIR = b"""\
module {
  func.func @main(%x: tensor<3x4xf32>) -> tensor<3x4xf32> {
    %0 = "stablehlo.sort"(%x) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %c = "stablehlo.compare"(%a, %b) {comparison_direction = "LT"} :
          (tensor<f32>, tensor<f32>) -> tensor<i1>
      "stablehlo.return"(%c) : (tensor<i1>) -> ()
    }) {dimension = 1 : i64} : (tensor<3x4xf32>) -> tensor<3x4xf32>
    return %0 : tensor<3x4xf32>
  }
}
"""

# Index-update scatter: result = input; for t in 0..T: result[ix[t], :] = up[t, :]
# Mirror of the gather embedding lookup.
# Case op: f(x, y, idx) = idx==0 ? x+y : x-y. Branches reference %x, %y from
# the outer scope — exercising implicit captures.
# 2x2 max-pool over an NHWC tensor. Input [1, 4, 4, 1] → [1, 2, 2, 1].
MAX_POOL_2X2_MLIR = b"""\
module {
  func.func @main(%x: tensor<1x4x4x1xf32>) -> tensor<1x2x2x1xf32> {
    %init = "stablehlo.constant"() {value = dense<-3.4e38> : tensor<f32>} : () -> tensor<f32>
    %0 = "stablehlo.reduce_window"(%x, %init) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %m = "stablehlo.maximum"(%a, %b) :
          (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%m) : (tensor<f32>) -> ()
    }) {
      window_dimensions = array<i64: 1, 2, 2, 1>,
      window_strides    = array<i64: 1, 2, 2, 1>
    } : (tensor<1x4x4x1xf32>, tensor<f32>) -> tensor<1x2x2x1xf32>
    return %0 : tensor<1x2x2x1xf32>
  }
}
"""

# Sum-pool 2x2 over an NHWC tensor with stride 1 (overlapping windows).
# 2D convolution: NHWC input + HWIO kernel + NHWC output, stride 1, no pad.
# input: [N=1, H=4, W=4, C_in=2], kernel: [H_k=3, W_k=3, C_in=2, C_out=3]
# output: [1, 2, 2, 3]
CONV_2D_NHWC_MLIR = b"""\
module {
  func.func @main(%x: tensor<1x4x4x2xf32>, %w: tensor<3x3x2x3xf32>)
      -> tensor<1x2x2x3xf32> {
    %0 = "stablehlo.convolution"(%x, %w) {
      window_strides                   = array<i64: 1, 1>,
      input_batch_dimension            = 0 : i64,
      input_feature_dimension          = 3 : i64,
      input_spatial_dimensions         = array<i64: 1, 2>,
      kernel_input_feature_dimension   = 2 : i64,
      kernel_output_feature_dimension  = 3 : i64,
      kernel_spatial_dimensions        = array<i64: 0, 1>,
      output_batch_dimension           = 0 : i64,
      output_feature_dimension         = 3 : i64,
      output_spatial_dimensions        = array<i64: 1, 2>
    } : (tensor<1x4x4x2xf32>, tensor<3x3x2x3xf32>) -> tensor<1x2x2x3xf32>
    return %0 : tensor<1x2x2x3xf32>
  }
}
"""

SUM_POOL_OVERLAP_MLIR = b"""\
module {
  func.func @main(%x: tensor<1x3x3x1xf32>) -> tensor<1x2x2x1xf32> {
    %zero = "stablehlo.constant"() {value = dense<0.0> : tensor<f32>} : () -> tensor<f32>
    %0 = "stablehlo.reduce_window"(%x, %zero) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %s = "stablehlo.add"(%a, %b) :
          (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%s) : (tensor<f32>) -> ()
    }) {
      window_dimensions = array<i64: 1, 2, 2, 1>,
      window_strides    = array<i64: 1, 1, 1, 1>
    } : (tensor<1x3x3x1xf32>, tensor<f32>) -> tensor<1x2x2x1xf32>
    return %0 : tensor<1x2x2x1xf32>
  }
}
"""

# Variadic case: each branch returns 2 values (sum, product) or (-x, -y).
CASE_VARIADIC_MLIR = b"""\
module {
  func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>, %idx: tensor<i32>)
      -> (tensor<4xf32>, tensor<4xf32>) {
    %r:2 = "stablehlo.case"(%idx) ({
      %s = "stablehlo.add"(%x, %y) :
          (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
      %p = "stablehlo.multiply"(%x, %y) :
          (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
      "stablehlo.return"(%s, %p) : (tensor<4xf32>, tensor<4xf32>) -> ()
    }, {
      %nx = "stablehlo.negate"(%x) : (tensor<4xf32>) -> tensor<4xf32>
      %ny = "stablehlo.negate"(%y) : (tensor<4xf32>) -> tensor<4xf32>
      "stablehlo.return"(%nx, %ny) : (tensor<4xf32>, tensor<4xf32>) -> ()
    }) : (tensor<i32>) -> (tensor<4xf32>, tensor<4xf32>)
    return %r#0, %r#1 : tensor<4xf32>, tensor<4xf32>
  }
}
"""

CASE_ADD_OR_SUB_MLIR = b"""\
module {
  func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>, %idx: tensor<i32>)
      -> tensor<4xf32> {
    %r = "stablehlo.case"(%idx) ({
      %a = "stablehlo.add"(%x, %y) :
          (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
      "stablehlo.return"(%a) : (tensor<4xf32>) -> ()
    }, {
      %s = "stablehlo.subtract"(%x, %y) :
          (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
      "stablehlo.return"(%s) : (tensor<4xf32>) -> ()
    }) : (tensor<i32>) -> tensor<4xf32>
    return %r : tensor<4xf32>
  }
}
"""

# 3-way case: idx selects between add / multiply / subtract.
CASE_THREE_BRANCH_MLIR = b"""\
module {
  func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>, %idx: tensor<i32>)
      -> tensor<4xf32> {
    %r = "stablehlo.case"(%idx) ({
      %a = "stablehlo.add"(%x, %y) :
          (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
      "stablehlo.return"(%a) : (tensor<4xf32>) -> ()
    }, {
      %m = "stablehlo.multiply"(%x, %y) :
          (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
      "stablehlo.return"(%m) : (tensor<4xf32>) -> ()
    }, {
      %s = "stablehlo.subtract"(%x, %y) :
          (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
      "stablehlo.return"(%s) : (tensor<4xf32>) -> ()
    }) : (tensor<i32>) -> tensor<4xf32>
    return %r : tensor<4xf32>
  }
}
"""

PRED_AND_MLIR = b"""\
module {
  func.func @main(%a: tensor<8xi1>, %b: tensor<8xi1>) -> tensor<8xi1> {
    %0 = "stablehlo.and"(%a, %b) : (tensor<8xi1>, tensor<8xi1>) -> tensor<8xi1>
    return %0 : tensor<8xi1>
  }
}
"""

PRED_OR_MLIR = b"""\
module {
  func.func @main(%a: tensor<8xi1>, %b: tensor<8xi1>) -> tensor<8xi1> {
    %0 = "stablehlo.or"(%a, %b) : (tensor<8xi1>, tensor<8xi1>) -> tensor<8xi1>
    return %0 : tensor<8xi1>
  }
}
"""

PRED_XOR_MLIR = b"""\
module {
  func.func @main(%a: tensor<8xi1>, %b: tensor<8xi1>) -> tensor<8xi1> {
    %0 = "stablehlo.xor"(%a, %b) : (tensor<8xi1>, tensor<8xi1>) -> tensor<8xi1>
    return %0 : tensor<8xi1>
  }
}
"""

PRED_NOT_MLIR = b"""\
module {
  func.func @main(%a: tensor<8xi1>) -> tensor<8xi1> {
    %0 = "stablehlo.not"(%a) : (tensor<8xi1>) -> tensor<8xi1>
    return %0 : tensor<8xi1>
  }
}
"""

IS_FINITE_MLIR = b"""\
module {
  func.func @main(%a: tensor<8xf32>) -> tensor<8xi1> {
    %0 = "stablehlo.is_finite"(%a) : (tensor<8xf32>) -> tensor<8xi1>
    return %0 : tensor<8xi1>
  }
}
"""

# bitcast f32 <-> i32 (same shape, same byte count). Both directions tested.
BITCAST_F32_TO_I32_MLIR = b"""\
module {
  func.func @main(%a: tensor<4xf32>) -> tensor<4xi32> {
    %0 = "stablehlo.bitcast_convert"(%a) :
        (tensor<4xf32>) -> tensor<4xi32>
    return %0 : tensor<4xi32>
  }
}
"""

BITCAST_I32_TO_F32_MLIR = b"""\
module {
  func.func @main(%a: tensor<4xi32>) -> tensor<4xf32> {
    %0 = "stablehlo.bitcast_convert"(%a) :
        (tensor<4xi32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
"""

REVERSE_1D_MLIR = b"""\
module {
  func.func @main(%x: tensor<5xf32>) -> tensor<5xf32> {
    %0 = "stablehlo.reverse"(%x) {dimensions = array<i64: 0>} :
        (tensor<5xf32>) -> tensor<5xf32>
    return %0 : tensor<5xf32>
  }
}
"""

REVERSE_2D_MLIR = b"""\
module {
  func.func @main(%x: tensor<3x4xf32>) -> tensor<3x4xf32> {
    %0 = "stablehlo.reverse"(%x) {dimensions = array<i64: 1>} :
        (tensor<3x4xf32>) -> tensor<3x4xf32>
    return %0 : tensor<3x4xf32>
  }
}
"""

SCATTER_REPLACE_MLIR = b"""\
module {
  func.func @main(%base: tensor<5x4xf32>, %ix: tensor<3xi32>,
                  %up: tensor<3x4xf32>) -> tensor<5x4xf32> {
    %0 = "stablehlo.scatter"(%base, %ix, %up) ({
    ^bb0(%cur: tensor<f32>, %upd: tensor<f32>):
      "stablehlo.return"(%upd) : (tensor<f32>) -> ()
    }) {
      update_window_dims            = array<i64: 1>,
      inserted_window_dims          = array<i64: 0>,
      scatter_dims_to_operand_dims  = array<i64: 0>,
      index_vector_dim              = 1 : i64
    } : (tensor<5x4xf32>, tensor<3xi32>, tensor<3x4xf32>) -> tensor<5x4xf32>
    return %0 : tensor<5x4xf32>
  }
}
"""

# Index-add scatter: result[ix[t], :] += up[t, :]
SCATTER_ADD_MLIR = b"""\
module {
  func.func @main(%base: tensor<5x4xf32>, %ix: tensor<3xi32>,
                  %up: tensor<3x4xf32>) -> tensor<5x4xf32> {
    %0 = "stablehlo.scatter"(%base, %ix, %up) ({
    ^bb0(%cur: tensor<f32>, %upd: tensor<f32>):
      %s = "stablehlo.add"(%cur, %upd) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%s) : (tensor<f32>) -> ()
    }) {
      update_window_dims            = array<i64: 1>,
      inserted_window_dims          = array<i64: 0>,
      scatter_dims_to_operand_dims  = array<i64: 0>,
      index_vector_dim              = 1 : i64
    } : (tensor<5x4xf32>, tensor<3xi32>, tensor<3x4xf32>) -> tensor<5x4xf32>
    return %0 : tensor<5x4xf32>
  }
}
"""

# while loop: countdown from x to 0 in steps of 1.
# Single-state (the counter); returns the final value (always 0).
WHILE_COUNTDOWN_MLIR = b"""\
module {
  func.func @main(%init: tensor<f32>) -> tensor<f32> {
    %0 = "stablehlo.while"(%init) ({
    ^bb0(%c: tensor<f32>):
      %zero = "stablehlo.constant"() {value = dense<0.0> : tensor<f32>} : () -> tensor<f32>
      %p = "stablehlo.compare"(%c, %zero) {comparison_direction = "GT"} :
          (tensor<f32>, tensor<f32>) -> tensor<i1>
      "stablehlo.return"(%p) : (tensor<i1>) -> ()
    }, {
    ^bb0(%c: tensor<f32>):
      %one = "stablehlo.constant"() {value = dense<1.0> : tensor<f32>} : () -> tensor<f32>
      %n = "stablehlo.subtract"(%c, %one) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%n) : (tensor<f32>) -> ()
    }) : (tensor<f32>) -> tensor<f32>
    return %0 : tensor<f32>
  }
}
"""

# while loop with two state vars: (i, accumulator).
# Initial: (n, 0). cond: i > 0. body: (i - 1, acc + i). Final acc = n*(n+1)/2.
# Causal-masked self-attention over [T=4, d=3].
# Mask[i,j] = j <= i (lower triangular incl. diagonal).
# masked_logits = where(mask, Q@K^T, -inf), then softmax, then @V.
# Uses: iota(2 axes) + compare(LE) + select + softmax + dot_general.
CAUSAL_ATTN_MLIR = b"""\
module {
  func.func @main(%q: tensor<4x3xf32>, %k: tensor<4x3xf32>, %v: tensor<4x3xf32>)
      -> tensor<4x3xf32> {
    // Logits = Q @ K^T  (shape [T, T])
    %kt = "stablehlo.transpose"(%k) {permutation = array<i64: 1, 0>} :
        (tensor<4x3xf32>) -> tensor<3x4xf32>
    %logits = "stablehlo.dot_general"(%q, %kt) {
      lhs_batching_dimensions = array<i64>,
      rhs_batching_dimensions = array<i64>,
      lhs_contracting_dimensions = array<i64: 1>,
      rhs_contracting_dimensions = array<i64: 0>
    } : (tensor<4x3xf32>, tensor<3x4xf32>) -> tensor<4x4xf32>

    // Build causal mask: rows[i, j] = i, cols[i, j] = j; mask = (cols <= rows)
    %rows = "stablehlo.iota"() {iota_dimension = 0 : i64} : () -> tensor<4x4xf32>
    %cols = "stablehlo.iota"() {iota_dimension = 1 : i64} : () -> tensor<4x4xf32>
    %mask = "stablehlo.compare"(%cols, %rows) {comparison_direction = "LE"} :
        (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xi1>

    // Masked logits: keep where mask is true, else replace with very negative.
    %ninf_s = "stablehlo.constant"() {value = dense<-3.4e38> : tensor<f32>} : () -> tensor<f32>
    %ninf_b = "stablehlo.broadcast_in_dim"(%ninf_s) {broadcast_dimensions = array<i64>} :
        (tensor<f32>) -> tensor<4x4xf32>
    %masked = "stablehlo.select"(%mask, %logits, %ninf_b) :
        (tensor<4x4xi1>, tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>

    // Softmax over axis 1.
    %zero_s = "stablehlo.constant"() {value = dense<0.0> : tensor<f32>} : () -> tensor<f32>
    %maxr = "stablehlo.reduce"(%masked, %ninf_s) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %m = "stablehlo.maximum"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%m) : (tensor<f32>) -> ()
    }) {dimensions = array<i64: 1>} : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %max_bc = "stablehlo.broadcast_in_dim"(%maxr) {broadcast_dimensions = array<i64: 0>} :
        (tensor<4xf32>) -> tensor<4x4xf32>
    %sh = "stablehlo.subtract"(%masked, %max_bc) :
        (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    %e = "stablehlo.exponential"(%sh) : (tensor<4x4xf32>) -> tensor<4x4xf32>
    %sumr = "stablehlo.reduce"(%e, %zero_s) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%s) : (tensor<f32>) -> ()
    }) {dimensions = array<i64: 1>} : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %sum_bc = "stablehlo.broadcast_in_dim"(%sumr) {broadcast_dimensions = array<i64: 0>} :
        (tensor<4xf32>) -> tensor<4x4xf32>
    %weights = "stablehlo.divide"(%e, %sum_bc) :
        (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>

    // out = weights @ V
    %out = "stablehlo.dot_general"(%weights, %v) {
      lhs_batching_dimensions = array<i64>,
      rhs_batching_dimensions = array<i64>,
      lhs_contracting_dimensions = array<i64: 1>,
      rhs_contracting_dimensions = array<i64: 0>
    } : (tensor<4x4xf32>, tensor<4x3xf32>) -> tensor<4x3xf32>
    return %out : tensor<4x3xf32>
  }
}
"""

WHILE_TRIANGLE_SUM_MLIR = b"""\
module {
  func.func @main(%n: tensor<f32>) -> tensor<f32> {
    %zero = "stablehlo.constant"() {value = dense<0.0> : tensor<f32>} : () -> tensor<f32>
    %r:2 = "stablehlo.while"(%n, %zero) ({
    ^bb0(%i: tensor<f32>, %acc: tensor<f32>):
      %z = "stablehlo.constant"() {value = dense<0.0> : tensor<f32>} : () -> tensor<f32>
      %p = "stablehlo.compare"(%i, %z) {comparison_direction = "GT"} :
          (tensor<f32>, tensor<f32>) -> tensor<i1>
      "stablehlo.return"(%p) : (tensor<i1>) -> ()
    }, {
    ^bb0(%i: tensor<f32>, %acc: tensor<f32>):
      %one = "stablehlo.constant"() {value = dense<1.0> : tensor<f32>} : () -> tensor<f32>
      %i2 = "stablehlo.subtract"(%i, %one) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      %acc2 = "stablehlo.add"(%acc, %i) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%i2, %acc2) : (tensor<f32>, tensor<f32>) -> ()
    }) : (tensor<f32>, tensor<f32>) -> (tensor<f32>, tensor<f32>)
    return %r#1 : tensor<f32>
  }
}
"""

CONCAT_3WAY_MLIR = b"""\
module {
  func.func @main(%a: tensor<2xf32>, %b: tensor<3xf32>, %c: tensor<4xf32>) -> tensor<9xf32> {
    %0 = "stablehlo.concatenate"(%a, %b, %c) {dimension = 0 : i64} :
        (tensor<2xf32>, tensor<3xf32>, tensor<4xf32>) -> tensor<9xf32>
    return %0 : tensor<9xf32>
  }
}
"""

# 2D matmul: lhs[M,K] @ rhs[K,N] -> result[M,N]
MATMUL_MLIR = b"""\
module {
  func.func @main(%a: tensor<2x3xf32>, %b: tensor<3x4xf32>) -> tensor<2x4xf32> {
    %0 = "stablehlo.dot_general"(%a, %b) {
      lhs_batching_dimensions = array<i64>,
      rhs_batching_dimensions = array<i64>,
      lhs_contracting_dimensions = array<i64: 1>,
      rhs_contracting_dimensions = array<i64: 0>
    } : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
    return %0 : tensor<2x4xf32>
  }
}
"""

# Batched matmul: lhs[B,M,K] @ rhs[B,K,N] -> result[B,M,N]
BATCH_MATMUL_MLIR = b"""\
module {
  func.func @main(%a: tensor<2x2x3xf32>, %b: tensor<2x3x4xf32>) -> tensor<2x2x4xf32> {
    %0 = "stablehlo.dot_general"(%a, %b) {
      lhs_batching_dimensions = array<i64: 0>,
      rhs_batching_dimensions = array<i64: 0>,
      lhs_contracting_dimensions = array<i64: 2>,
      rhs_contracting_dimensions = array<i64: 1>
    } : (tensor<2x2x3xf32>, tensor<2x3x4xf32>) -> tensor<2x2x4xf32>
    return %0 : tensor<2x2x4xf32>
  }
}
"""

# Vector-matrix: vec[K] @ mat[K,N] -> vec[N]
VECMAT_MLIR = b"""\
module {
  func.func @main(%a: tensor<3xf32>, %b: tensor<3x4xf32>) -> tensor<4xf32> {
    %0 = "stablehlo.dot_general"(%a, %b) {
      lhs_batching_dimensions = array<i64>,
      rhs_batching_dimensions = array<i64>,
      lhs_contracting_dimensions = array<i64: 0>,
      rhs_contracting_dimensions = array<i64: 0>
    } : (tensor<3xf32>, tensor<3x4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
"""

# Linear layer + ReLU: y = max(x @ W + b, 0). Shape: x is [B=4, K=3], W is
# [K=3, N=5], b is [N=5] (broadcast across batch).
LINEAR_RELU_MLIR = b"""\
module {
  func.func @main(%x: tensor<4x3xf32>, %w: tensor<3x5xf32>, %b: tensor<5xf32>)
      -> tensor<4x5xf32> {
    %xw = "stablehlo.dot_general"(%x, %w) {
      lhs_batching_dimensions = array<i64>,
      rhs_batching_dimensions = array<i64>,
      lhs_contracting_dimensions = array<i64: 1>,
      rhs_contracting_dimensions = array<i64: 0>
    } : (tensor<4x3xf32>, tensor<3x5xf32>) -> tensor<4x5xf32>
    %b_bc = "stablehlo.broadcast_in_dim"(%b) {broadcast_dimensions = array<i64: 1>} :
        (tensor<5xf32>) -> tensor<4x5xf32>
    %pre = "stablehlo.add"(%xw, %b_bc) :
        (tensor<4x5xf32>, tensor<4x5xf32>) -> tensor<4x5xf32>
    %zero = "stablehlo.constant"() {value = dense<0.0> : tensor<4x5xf32>} :
        () -> tensor<4x5xf32>
    %relu = "stablehlo.maximum"(%pre, %zero) :
        (tensor<4x5xf32>, tensor<4x5xf32>) -> tensor<4x5xf32>
    return %relu : tensor<4x5xf32>
  }
}
"""

# Single-head self-attention without scaling factor:
#   logits = Q @ K^T  (shape [T, T])
#   weights = softmax(logits, axis=1)
#   out = weights @ V (shape [T, d])
# Q, K, V are all [T=3, d=4]. K^T uses transpose.
ATTENTION_MLIR = b"""\
module {
  func.func @main(%q: tensor<3x4xf32>, %k: tensor<3x4xf32>, %v: tensor<3x4xf32>)
      -> tensor<3x4xf32> {
    // K^T
    %kt = "stablehlo.transpose"(%k) {permutation = array<i64: 1, 0>} :
        (tensor<3x4xf32>) -> tensor<4x3xf32>
    // logits = Q @ K^T
    %logits = "stablehlo.dot_general"(%q, %kt) {
      lhs_batching_dimensions = array<i64>,
      rhs_batching_dimensions = array<i64>,
      lhs_contracting_dimensions = array<i64: 1>,
      rhs_contracting_dimensions = array<i64: 0>
    } : (tensor<3x4xf32>, tensor<4x3xf32>) -> tensor<3x3xf32>
    // softmax over axis 1
    %ninf = "stablehlo.constant"() {value = dense<-3.4e38> : tensor<f32>} :
        () -> tensor<f32>
    %zero = "stablehlo.constant"() {value = dense<0.0> : tensor<f32>} :
        () -> tensor<f32>
    %maxr = "stablehlo.reduce"(%logits, %ninf) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %m = "stablehlo.maximum"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%m) : (tensor<f32>) -> ()
    }) {dimensions = array<i64: 1>} : (tensor<3x3xf32>, tensor<f32>) -> tensor<3xf32>
    %max_bc = "stablehlo.broadcast_in_dim"(%maxr) {broadcast_dimensions = array<i64: 0>} :
        (tensor<3xf32>) -> tensor<3x3xf32>
    %sh = "stablehlo.subtract"(%logits, %max_bc) :
        (tensor<3x3xf32>, tensor<3x3xf32>) -> tensor<3x3xf32>
    %e = "stablehlo.exponential"(%sh) : (tensor<3x3xf32>) -> tensor<3x3xf32>
    %sumr = "stablehlo.reduce"(%e, %zero) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%s) : (tensor<f32>) -> ()
    }) {dimensions = array<i64: 1>} : (tensor<3x3xf32>, tensor<f32>) -> tensor<3xf32>
    %sum_bc = "stablehlo.broadcast_in_dim"(%sumr) {broadcast_dimensions = array<i64: 0>} :
        (tensor<3xf32>) -> tensor<3x3xf32>
    %weights = "stablehlo.divide"(%e, %sum_bc) :
        (tensor<3x3xf32>, tensor<3x3xf32>) -> tensor<3x3xf32>
    // out = weights @ V
    %out = "stablehlo.dot_general"(%weights, %v) {
      lhs_batching_dimensions = array<i64>,
      rhs_batching_dimensions = array<i64>,
      lhs_contracting_dimensions = array<i64: 1>,
      rhs_contracting_dimensions = array<i64: 0>
    } : (tensor<3x3xf32>, tensor<3x4xf32>) -> tensor<3x4xf32>
    return %out : tensor<3x4xf32>
  }
}
"""

# Row-wise RMSNorm over f32[2,8].
# y = x * rsqrt(mean(x*x) + eps)
# Uses: stablehlo.{constant, multiply, reduce(add), divide, add, rsqrt,
#                  broadcast_in_dim}.
RMSNORM_MLIR = b"""\
module {
  func.func @main(%x: tensor<2x8xf32>) -> tensor<2x8xf32> {
    %zero = "stablehlo.constant"() {value = dense<0.0> : tensor<f32>} : () -> tensor<f32>
    %eight = "stablehlo.constant"() {value = dense<8.0> : tensor<2xf32>} : () -> tensor<2xf32>
    %eps  = "stablehlo.constant"() {value = dense<1.0e-5> : tensor<2xf32>} : () -> tensor<2xf32>

    %sq = "stablehlo.multiply"(%x, %x) :
        (tensor<2x8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>
    %ssum = "stablehlo.reduce"(%sq, %zero) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%s) : (tensor<f32>) -> ()
    }) {dimensions = array<i64: 1>} : (tensor<2x8xf32>, tensor<f32>) -> tensor<2xf32>
    %mean_sq = "stablehlo.divide"(%ssum, %eight) :
        (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    %adj    = "stablehlo.add"(%mean_sq, %eps) :
        (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    %inv    = "stablehlo.rsqrt"(%adj) : (tensor<2xf32>) -> tensor<2xf32>
    %inv_bc = "stablehlo.broadcast_in_dim"(%inv) {broadcast_dimensions = array<i64: 0>} :
        (tensor<2xf32>) -> tensor<2x8xf32>
    %out = "stablehlo.multiply"(%x, %inv_bc) :
        (tensor<2x8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>
    return %out : tensor<2x8xf32>
  }
}
"""

# Variadic reduce (N=2 results), f32, inputs (2,3), reducing dim 1.
# Body block args: [elem0, elem1, acc0, acc1].
REDUCE_VARIADIC_IDENTITY_MLIR = b"""\
module {
  func.func @main(%x: tensor<2x3xf32>, %y: tensor<2x3xf32>,
                  %ix: tensor<f32>, %iy: tensor<f32>)
      -> (tensor<2xf32>, tensor<2xf32>) {
    %0:2 = "stablehlo.reduce"(%x, %y, %ix, %iy) ({
    ^bb0(%a0: tensor<f32>, %a1: tensor<f32>, %c0: tensor<f32>, %c1: tensor<f32>):
      "stablehlo.return"(%c0, %c1) : (tensor<f32>, tensor<f32>) -> ()
    }) {
      dimensions = array<i64: 1>
    } : (tensor<2x3xf32>, tensor<2x3xf32>, tensor<f32>, tensor<f32>)
        -> (tensor<2xf32>, tensor<2xf32>)
    return %0#0, %0#1 : tensor<2xf32>, tensor<2xf32>
  }
}
"""

REDUCE_VARIADIC_SWAPPED_MLIR = b"""\
module {
  func.func @main(%x: tensor<2x3xf32>, %y: tensor<2x3xf32>,
                  %ix: tensor<f32>, %iy: tensor<f32>)
      -> (tensor<2xf32>, tensor<2xf32>) {
    %0:2 = "stablehlo.reduce"(%x, %y, %ix, %iy) ({
    ^bb0(%a0: tensor<f32>, %a1: tensor<f32>, %c0: tensor<f32>, %c1: tensor<f32>):
      "stablehlo.return"(%c1, %c0) : (tensor<f32>, tensor<f32>) -> ()
    }) {
      dimensions = array<i64: 1>
    } : (tensor<2x3xf32>, tensor<2x3xf32>, tensor<f32>, tensor<f32>)
        -> (tensor<2xf32>, tensor<2xf32>)
    return %0#0, %0#1 : tensor<2xf32>, tensor<2xf32>
  }
}
"""

REDUCE_VARIADIC_ADD_MLIR = b"""\
module {
  func.func @main(%x: tensor<2x3xf32>, %y: tensor<2x3xf32>,
                  %ix: tensor<f32>, %iy: tensor<f32>)
      -> (tensor<2xf32>, tensor<2xf32>) {
    %0:2 = "stablehlo.reduce"(%x, %y, %ix, %iy) ({
    ^bb0(%a0: tensor<f32>, %a1: tensor<f32>, %c0: tensor<f32>, %c1: tensor<f32>):
      %s0 = "stablehlo.add"(%a0, %c0) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      %s1 = "stablehlo.add"(%a1, %c1) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%s0, %s1) : (tensor<f32>, tensor<f32>) -> ()
    }) {
      dimensions = array<i64: 1>
    } : (tensor<2x3xf32>, tensor<2x3xf32>, tensor<f32>, tensor<f32>)
        -> (tensor<2xf32>, tensor<2xf32>)
    return %0#0, %0#1 : tensor<2xf32>, tensor<2xf32>
  }
}
"""


# ---- Tier 3: regression test MLIR for audit fixes ----

EMPTY_SORT_MLIR = b"""\
module @empty_sort {
  func.func @main(%x: tensor<0xf32>) -> tensor<0xf32> {
    %r = "stablehlo.sort"(%x) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %c = "stablehlo.compare"(%a, %b) {compare_type = "FLOAT", comparison_direction = "LT"} : (tensor<f32>, tensor<f32>) -> tensor<i1>
      "stablehlo.return"(%c) : (tensor<i1>) -> ()
    }) {dimension = 0 : i64, is_stable = true} : (tensor<0xf32>) -> tensor<0xf32>
    "func.return"(%r) : (tensor<0xf32>) -> ()
  }
}
"""

EMPTY_REDUCE_MLIR = b"""\
module @empty_reduce {
  func.func @main(%x: tensor<2x0xf32>, %init: tensor<f32>) -> tensor<2xf32> {
    %r = "stablehlo.reduce"(%x, %init) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%s) : (tensor<f32>) -> ()
    }) {dimensions = array<i64: 1>} : (tensor<2x0xf32>, tensor<f32>) -> tensor<2xf32>
    "func.return"(%r) : (tensor<2xf32>) -> ()
  }
}
"""

RNE_NEG_MLIR = b"""\
module @rne_neg {
  func.func @main(%x: tensor<6xf32>) -> tensor<6xf32> {
    %r = "stablehlo.round_nearest_even"(%x) : (tensor<6xf32>) -> tensor<6xf32>
    "func.return"(%r) : (tensor<6xf32>) -> ()
  }
}
"""

SORT_REVERSED_MLIR = b"""\
module @sort_reversed {
  func.func @main(%x: tensor<5xf32>) -> tensor<5xf32> {
    %r = "stablehlo.sort"(%x) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %c = "stablehlo.compare"(%b, %a) {compare_type = "FLOAT", comparison_direction = "LT"} : (tensor<f32>, tensor<f32>) -> tensor<i1>
      "stablehlo.return"(%c) : (tensor<i1>) -> ()
    }) {dimension = 0 : i64, is_stable = true} : (tensor<5xf32>) -> tensor<5xf32>
    "func.return"(%r) : (tensor<5xf32>) -> ()
  }
}
"""

MAXIMUM_MLIR = b"""\
module @maximum_test {
  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %r = "stablehlo.maximum"(%a, %b) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%r) : (tensor<4xf32>) -> ()
  }
}
"""

MINIMUM_MLIR = b"""\
module @minimum_test {
  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %r = "stablehlo.minimum"(%a, %b) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%r) : (tensor<4xf32>) -> ()
  }
}
"""

SIGN_MLIR = b"""\
module @sign_test {
  func.func @main(%x: tensor<5xf32>) -> tensor<5xf32> {
    %r = "stablehlo.sign"(%x) : (tensor<5xf32>) -> tensor<5xf32>
    "func.return"(%r) : (tensor<5xf32>) -> ()
  }
}
"""


def main(plugin_path: str) -> int:
    print(f"loading {plugin_path}")
    lib = ctypes.CDLL(plugin_path)
    lib.GetPjrtApi.restype = ctypes.POINTER(PJRT_Api)
    api = lib.GetPjrtApi().contents

    create_args = PJRT_Client_Create_Args(
        struct_size=ctypes.sizeof(PJRT_Client_Create_Args)
    )
    assert_no_error(api, api.PJRT_Client_Create(ctypes.byref(create_args)))
    client = create_args.client

    rng = random.Random(0)

    # ---- case 1: add ----
    print("case 1: stablehlo.add over 8 f32s")
    n = 8
    a_host = array.array("f", [rng.uniform(-2.0, 2.0) for _ in range(n)])
    b_host = array.array("f", [rng.uniform(-2.0, 2.0) for _ in range(n)])
    expected = array.array("f", [a + b for a, b in zip(a_host, b_host)])

    exe = compile_program(api, client, ADD_MLIR)
    a_buf = make_buffer(api, client, a_host, (n,))
    b_buf = make_buffer(api, client, b_host, (n,))
    out_buf = execute_one_output(api, exe, [a_buf, b_buf])
    out_host = buffer_to_array(api, out_buf, n)
    assert approx_equal(list(out_host), list(expected)), (
        f"add mismatch: out={list(out_host)} expected={list(expected)}"
    )
    print(f"  ✓ all {n} elements match expected sum")

    # ---- case 2: multiply ----
    print("case 2: stablehlo.multiply over 8 f32s")
    expected = array.array("f", [a * b for a, b in zip(a_host, b_host)])
    exe = compile_program(api, client, MUL_MLIR)
    a_buf = make_buffer(api, client, a_host, (n,))
    b_buf = make_buffer(api, client, b_host, (n,))
    out_buf = execute_one_output(api, exe, [a_buf, b_buf])
    out_host = buffer_to_array(api, out_buf, n)
    assert approx_equal(list(out_host), list(expected)), (
        f"multiply mismatch: out={list(out_host)} expected={list(expected)}"
    )
    print(f"  ✓ all {n} elements match expected product")

    # ---- case 3: (a + b) * c — SSA chain ----
    print("case 3: (a + b) * c over 6 f32s (chained ops)")
    n3 = 6
    a3 = array.array("f", [rng.uniform(-2.0, 2.0) for _ in range(n3)])
    b3 = array.array("f", [rng.uniform(-2.0, 2.0) for _ in range(n3)])
    c3 = array.array("f", [rng.uniform(-2.0, 2.0) for _ in range(n3)])
    expected = array.array("f", [(a + b) * c for a, b, c in zip(a3, b3, c3)])

    exe = compile_program(api, client, CHAINED_MLIR)
    a_buf = make_buffer(api, client, a3, (n3,))
    b_buf = make_buffer(api, client, b3, (n3,))
    c_buf = make_buffer(api, client, c3, (n3,))
    out_buf = execute_one_output(api, exe, [a_buf, b_buf, c_buf])
    out_host = buffer_to_array(api, out_buf, n3)
    assert approx_equal(list(out_host), list(expected)), (
        f"chained mismatch: out={list(out_host)} expected={list(expected)}"
    )
    print(f"  ✓ all {n3} elements match expected (a+b)*c")

    # ---- case 4: subtract ----
    print("case 4: stablehlo.subtract over 8 f32s")
    expected = array.array("f", [a - b for a, b in zip(a_host, b_host)])
    exe = compile_program(api, client, SUB_MLIR)
    a_buf = make_buffer(api, client, a_host, (n,))
    b_buf = make_buffer(api, client, b_host, (n,))
    out_buf = execute_one_output(api, exe, [a_buf, b_buf])
    out_host = buffer_to_array(api, out_buf, n)
    assert approx_equal(list(out_host), list(expected)), (
        f"subtract mismatch: out={list(out_host)} expected={list(expected)}"
    )
    print(f"  ✓ all {n} elements match expected difference")

    # ---- case 5: negate ----
    print("case 5: stablehlo.negate over 8 f32s")
    expected = array.array("f", [-a for a in a_host])
    exe = compile_program(api, client, NEGATE_MLIR)
    a_buf = make_buffer(api, client, a_host, (n,))
    out_buf = execute_one_output(api, exe, [a_buf])
    out_host = buffer_to_array(api, out_buf, n)
    assert approx_equal(list(out_host), list(expected))
    print(f"  ✓ all {n} elements match expected negation")

    # ---- case 6: compare LT — produces PRED output ----
    print("case 6: stablehlo.compare LT over 8 f32s (PRED output)")
    expected_pred = [1 if a < b else 0 for a, b in zip(a_host, b_host)]
    exe = compile_program(api, client, COMPARE_LT_MLIR)
    a_buf = make_buffer(api, client, a_host, (n,))
    b_buf = make_buffer(api, client, b_host, (n,))
    out_buf = execute_one_output(api, exe, [a_buf, b_buf])
    out_pred = buffer_to_pred_array(api, out_buf, n)
    assert list(out_pred) == expected_pred, (
        f"compare LT mismatch: out={list(out_pred)} expected={expected_pred}"
    )
    print(f"  ✓ all {n} predicates match expected (a < b)")

    # ---- case 7: select — needs a PRED input ----
    print("case 7: stablehlo.select over 8 f32s")
    pred_host = array.array("B", [i % 2 for i in range(n)])
    t_host = array.array("f", [float(i + 1) for i in range(n)])
    f_host = array.array("f", [float(-(i + 1)) for i in range(n)])
    expected = array.array(
        "f", [t if p else f for p, t, f in zip(pred_host, t_host, f_host)]
    )
    exe = compile_program(api, client, SELECT_MLIR)
    p_buf = make_buffer(api, client, pred_host, (n,), PJRT_Buffer_Type_PRED)
    t_buf = make_buffer(api, client, t_host, (n,))
    f_buf = make_buffer(api, client, f_host, (n,))
    out_buf = execute_one_output(api, exe, [p_buf, t_buf, f_buf])
    out_host = buffer_to_array(api, out_buf, n)
    assert approx_equal(list(out_host), list(expected)), (
        f"select mismatch: out={list(out_host)} expected={list(expected)}"
    )
    print(f"  ✓ all {n} elements match expected (p ? t : f)")

    # ---- case 8: abs via compare+negate+select (chained SSA) ----
    print("case 8: abs(a) = select(a < 0, -a, a) over 8 f32s")
    zero_host = array.array("f", [0.0] * n)
    expected = array.array("f", [-a if a < 0 else a for a in a_host])
    exe = compile_program(api, client, ABS_VIA_SELECT_MLIR)
    a_buf = make_buffer(api, client, a_host, (n,))
    z_buf = make_buffer(api, client, zero_host, (n,))
    out_buf = execute_one_output(api, exe, [a_buf, z_buf])
    out_host = buffer_to_array(api, out_buf, n)
    assert approx_equal(list(out_host), list(expected)), (
        f"abs mismatch: out={list(out_host)} expected={list(expected)}"
    )
    print(f"  ✓ all {n} elements match expected abs(a)")

    # ---- cases 9–14: single-op binary/unary using the MLIR factories ----
    def run_binary(name, py_op, *, atol=1e-6, a=a_host, b=b_host):
        print(f"case: stablehlo.{name} over 8 f32s")
        expected = array.array("f", [py_op(x, y) for x, y in zip(a, b)])
        exe = compile_program(api, client, binary_mlir(name))
        ab = make_buffer(api, client, a, (n,))
        bb = make_buffer(api, client, b, (n,))
        out_host = buffer_to_array(api, execute_one_output(api, exe, [ab, bb]), n)
        assert approx_equal(list(out_host), list(expected), atol=atol), (
            f"{name} mismatch: out={list(out_host)} expected={list(expected)}"
        )
        print(f"  ✓ all {n} elements match")

    def run_unary(name, py_op, *, atol=1e-6, src=a_host):
        print(f"case: stablehlo.{name} over 8 f32s")
        expected = array.array("f", [py_op(x) for x in src])
        exe = compile_program(api, client, unary_mlir(name))
        ab = make_buffer(api, client, src, (n,))
        out_host = buffer_to_array(api, execute_one_output(api, exe, [ab]), n)
        assert approx_equal(list(out_host), list(expected), atol=atol), (
            f"{name} mismatch: out={list(out_host)} expected={list(expected)}"
        )
        print(f"  ✓ all {n} elements match")

    # Use a strictly-positive source for log / rsqrt to avoid NaN.
    pos_host = array.array("f", [abs(x) + 0.1 for x in a_host])

    run_binary("divide", lambda x, y: x / y,
               b=array.array("f", [v if v != 0 else 1.0 for v in b_host]))
    run_binary("maximum", max)
    run_binary("minimum", min)

    run_unary("abs", abs)
    run_unary("exponential", math.exp, atol=1e-5)
    run_unary("log", math.log, atol=1e-6, src=pos_host)
    run_unary("tanh", math.tanh, atol=1e-6)
    run_unary("rsqrt", lambda x: 1.0 / math.sqrt(x), atol=1e-6, src=pos_host)

    # ---- compound: x * rsqrt(x*x + eps) — RMSNorm inner kernel (no reduce) ----
    print("case: x * rsqrt(x*x + eps) over 8 f32s — RMSNorm-style chain")
    eps_host = array.array("f", [1e-5] * n)
    expected = array.array(
        "f", [x * (1.0 / math.sqrt(x * x + eps)) for x, eps in zip(a_host, eps_host)]
    )
    exe = compile_program(api, client, RSQRT_CHAIN_MLIR)
    x_buf = make_buffer(api, client, a_host, (n,))
    eps_buf = make_buffer(api, client, eps_host, (n,))
    out_host = buffer_to_array(api, execute_one_output(api, exe, [x_buf, eps_buf]), n)
    assert approx_equal(list(out_host), list(expected), atol=1e-6), (
        f"rsqrt-chain mismatch: out={list(out_host)} expected={list(expected)}"
    )
    print(f"  ✓ all {n} elements match expected x * rsqrt(x*x + eps)")

    # ---- case: pure constant (zero inputs) ----
    print("case: pure constant [10, 20, 30, 40] (zero-input program)")
    exe = compile_program(api, client, PURE_CONSTANT_MLIR)
    out_buf = execute_one_output(api, exe, [])  # zero inputs
    out_host = buffer_to_array(api, out_buf, 4)
    expected = [10.0, 20.0, 30.0, 40.0]
    assert list(out_host) == expected, (
        f"pure-constant mismatch: out={list(out_host)} expected={expected}"
    )
    print(f"  ✓ all 4 elements match the dense literal")

    # ---- case: constant as operand of add ----
    print("case: f(x) = x + dense<[1..8]>")
    expected = array.array("f", [x + (i + 1) for i, x in enumerate(a_host)])
    exe = compile_program(api, client, CONSTANT_ADD_MLIR)
    x_buf = make_buffer(api, client, a_host, (n,))
    out_buf = execute_one_output(api, exe, [x_buf])
    out_host = buffer_to_array(api, out_buf, n)
    assert approx_equal(list(out_host), list(expected)), (
        f"constant+x mismatch: out={list(out_host)} expected={list(expected)}"
    )
    print(f"  ✓ all {n} elements match x + [1..8]")

    # ---- case: splat constant — exercises DenseElementsAttr's splat storage ----
    print("case: f(x) = x * 2.5 (splat constant)")
    expected = array.array("f", [x * 2.5 for x in a_host])
    exe = compile_program(api, client, SPLAT_CONSTANT_MLIR)
    x_buf = make_buffer(api, client, a_host, (n,))
    out_buf = execute_one_output(api, exe, [x_buf])
    out_host = buffer_to_array(api, out_buf, n)
    assert approx_equal(list(out_host), list(expected)), (
        f"splat mismatch: out={list(out_host)} expected={list(expected)}"
    )
    print(f"  ✓ all {n} elements match x * 2.5 (splat unpacked correctly)")

    # ---- case: scalar broadcast — pure broadcast, no compute ----
    print("case: broadcast(3.14 : scalar) -> tensor<4xf32>")
    exe = compile_program(api, client, SCALAR_BROADCAST_MLIR)
    out_buf = execute_one_output(api, exe, [])
    out_host = buffer_to_array(api, out_buf, 4)
    expected = [3.14, 3.14, 3.14, 3.14]
    assert approx_equal(list(out_host), expected, atol=1e-6), (
        f"scalar bcast mismatch: out={list(out_host)} expected={expected}"
    )
    print(f"  ✓ all 4 elements equal 3.14")

    # ---- case: JAX's `x + 1.0` idiom — scalar bcast + add ----
    print("case: f(x) = x + 1.0 (JAX scalar+tensor idiom)")
    expected = array.array("f", [x + 1.0 for x in a_host])
    exe = compile_program(api, client, JAX_SCALAR_ADD_MLIR)
    x_buf = make_buffer(api, client, a_host, (n,))
    out_buf = execute_one_output(api, exe, [x_buf])
    out_host = buffer_to_array(api, out_buf, n)
    assert approx_equal(list(out_host), list(expected)), (
        f"x+1.0 mismatch: out={list(out_host)} expected={list(expected)}"
    )
    print(f"  ✓ all {n} elements match x + 1.0")

    # ---- case: vector → matrix broadcast along axis 1 ----
    print("case: broadcast vec<4> -> mat<4x3> via bd=[0]")
    v_host = array.array("f", [10.0, 20.0, 30.0, 40.0])
    exe = compile_program(api, client, VEC_TO_MAT_AXIS0_MLIR)
    v_buf = make_buffer(api, client, v_host, (4,))
    out_buf = execute_one_output(api, exe, [v_buf])
    out_host = buffer_to_array(api, out_buf, 4 * 3)
    # Row-major: row i has v[i] in all 3 columns.
    expected = [v_host[i] for i in range(4) for _ in range(3)]
    assert approx_equal(list(out_host), expected), (
        f"vec->mat axis0 mismatch: out={list(out_host)} expected={expected}"
    )
    print(f"  ✓ all 12 elements match (each row is the input element repeated)")

    # ---- case: vector → matrix broadcast along axis 0 ----
    print("case: broadcast vec<3> -> mat<4x3> via bd=[1]")
    u_host = array.array("f", [100.0, 200.0, 300.0])
    exe = compile_program(api, client, VEC_TO_MAT_AXIS1_MLIR)
    u_buf = make_buffer(api, client, u_host, (3,))
    out_buf = execute_one_output(api, exe, [u_buf])
    out_host = buffer_to_array(api, out_buf, 4 * 3)
    # Row-major: each row is the full input vector.
    expected = [u_host[j] for _ in range(4) for j in range(3)]
    assert approx_equal(list(out_host), expected), (
        f"vec->mat axis1 mismatch: out={list(out_host)} expected={expected}"
    )
    print(f"  ✓ all 12 elements match (each row is the full input vector)")

    # ---- case: convert f32 -> i32 (truncating cast) ----
    print("case: convert f32 -> i32 (truncating)")
    floats = array.array("f", [1.7, -2.3, 3.0, 0.1, -0.9, 100.5, -50.5, 0.0])
    expected_i32 = [int(x) for x in floats]  # C-style truncation toward zero
    exe = compile_program(api, client, CONVERT_F32_TO_I32_MLIR)
    in_buf = make_buffer(api, client, floats, (8,))
    out_buf = execute_one_output(api, exe, [in_buf])
    out_i32 = buffer_to_int32_array(api, out_buf, 8)
    assert list(out_i32) == expected_i32, (
        f"convert f32->i32 mismatch: out={list(out_i32)} expected={expected_i32}"
    )
    print(f"  ✓ all 8 elements truncated correctly")

    # ---- case: convert i32 -> f32 ----
    print("case: convert i32 -> f32")
    ints = array.array("i", [1, -2, 3, 100, -50, 0, 7, -1])
    assert ints.itemsize == 4
    expected_f32 = [float(x) for x in ints]
    exe = compile_program(api, client, CONVERT_I32_TO_F32_MLIR)
    in_buf = make_buffer(api, client, ints, (8,), PJRT_Buffer_Type_S32)
    out_buf = execute_one_output(api, exe, [in_buf])
    out_f32 = buffer_to_array(api, out_buf, 8)
    assert list(out_f32) == expected_f32, (
        f"convert i32->f32 mismatch: out={list(out_f32)} expected={expected_f32}"
    )
    print(f"  ✓ all 8 elements promoted to f32")

    # ---- case: convert pred -> f32 ----
    print("case: convert pred -> f32 (true→1.0, false→0.0)")
    preds = array.array("B", [1, 0, 1, 1, 0, 1, 0, 0])
    expected_f32 = [float(b) for b in preds]
    exe = compile_program(api, client, CONVERT_PRED_TO_F32_MLIR)
    in_buf = make_buffer(api, client, preds, (8,), PJRT_Buffer_Type_PRED)
    out_buf = execute_one_output(api, exe, [in_buf])
    out_f32 = buffer_to_array(api, out_buf, 8)
    assert list(out_f32) == expected_f32, (
        f"convert pred->f32 mismatch: out={list(out_f32)} expected={expected_f32}"
    )
    print(f"  ✓ all 8 booleans converted to 0.0/1.0")

    # ---- case: convert f32 -> pred (nonzero → true) ----
    print("case: convert f32 -> pred (nonzero → true)")
    floats = array.array("f", [1.5, 0.0, -1.0, 0.0001, 0.0, 100.0, -0.0001, 0.0])
    expected_preds = [1 if x != 0.0 else 0 for x in floats]
    exe = compile_program(api, client, CONVERT_F32_TO_PRED_MLIR)
    in_buf = make_buffer(api, client, floats, (8,))
    out_buf = execute_one_output(api, exe, [in_buf])
    out_pred = buffer_to_pred_array(api, out_buf, 8)
    assert list(out_pred) == expected_preds, (
        f"convert f32->pred mismatch: out={list(out_pred)} expected={expected_preds}"
    )
    print(f"  ✓ all 8 floats reduced to 0/1 predicates")

    # ---- case: f32 -> bf16 -> f32 round-trip ----
    print("case: convert f32 -> bf16 then back -> f32 (round-trip)")
    src = array.array("f", [0.0, 1.0, -1.0, 3.14159, 65504.0, 1e-5, -1e8, 0.5])
    # f32 -> bf16
    exe = compile_program(api, client, CONVERT_F32_TO_BF16_MLIR)
    in_buf = make_buffer(api, client, src, (8,))
    bf_buf = execute_one_output(api, exe, [in_buf])
    bf_bits = buffer_to_u16_array(api, bf_buf, 8)
    # Compare against python reference.
    expected_bits = [f32_to_bf16(v) for v in src]
    assert list(bf_bits) == expected_bits, (
        f"bf16 bit-level mismatch: out={list(bf_bits)} expected={expected_bits}"
    )
    # bf16 -> f32 round-trip.
    bf_bytes = b"".join(bf_bits[i].to_bytes(2, "little") for i in range(8))
    bf_array = array.array("H", [bf_bits[i] for i in range(8)])
    exe = compile_program(api, client, CONVERT_BF16_TO_F32_MLIR)
    bf_in = make_buffer(api, client, bf_array, (8,), PJRT_Buffer_Type_BF16)
    f_out = execute_one_output(api, exe, [bf_in])
    f_back = buffer_to_array(api, f_out, 8)
    # Round-trip should be within bf16's precision (~7 bit mantissa, ~3 decimal).
    for i in range(8):
        ref = bf16_to_f32(bf_bits[i])
        assert math.isclose(f_back[i], ref, rel_tol=0, abs_tol=1e-30), (
            f"bf16 round-trip mismatch at {i}: got {f_back[i]} ref {ref}"
        )
    print(f"  ✓ bit-exact f32→bf16 + lossless bf16→f32 inverse")

    # ---- case: bf16 elementwise add ----
    print("case: bf16 add — f(a, b) = a + b (compute via f32 accumulator)")
    a_f = [1.5, 2.0, -3.25, 0.0]
    b_f = [0.5, -1.0, 4.0, 100.0]
    a_bf = array.array("H", [f32_to_bf16(v) for v in a_f])
    b_bf = array.array("H", [f32_to_bf16(v) for v in b_f])
    exe = compile_program(api, client, BF16_ADD_MLIR)
    a_buf = make_buffer(api, client, a_bf, (4,), PJRT_Buffer_Type_BF16)
    b_buf = make_buffer(api, client, b_bf, (4,), PJRT_Buffer_Type_BF16)
    out_buf = execute_one_output(api, exe, [a_buf, b_buf])
    out_bits = buffer_to_u16_array(api, out_buf, 4)
    expected_bf = [f32_to_bf16(a + b) for a, b in zip(a_f, b_f)]
    assert list(out_bits) == expected_bf, (
        f"bf16 add mismatch: out={list(out_bits)} expected={expected_bf}"
    )
    print(f"  ✓ bf16 sum bit-exact against reference rounding")

    # ---- case: f16 elementwise multiply ----
    print("case: f16 multiply — f(a, b) = a * b")
    a_f = [1.5, 2.0, -3.25, 0.0]
    b_f = [4.0, -0.5, 2.0, 100.0]
    a_h = array.array("H", [f32_to_f16(v) for v in a_f])
    b_h = array.array("H", [f32_to_f16(v) for v in b_f])
    exe = compile_program(api, client, F16_MUL_MLIR)
    a_buf = make_buffer(api, client, a_h, (4,), PJRT_Buffer_Type_F16)
    b_buf = make_buffer(api, client, b_h, (4,), PJRT_Buffer_Type_F16)
    out_buf = execute_one_output(api, exe, [a_buf, b_buf])
    out_bits = buffer_to_u16_array(api, out_buf, 4)
    # Verify by reading each f16 back to f32 and comparing.
    out_f = [f16_to_f32(b) for b in out_bits]
    expected = [a * b for a, b in zip(a_f, b_f)]
    for i in range(4):
        assert math.isclose(out_f[i], expected[i], rel_tol=1e-3, abs_tol=1e-3), (
            f"f16 mul at {i}: got {out_f[i]} expected {expected[i]}"
        )
    print(f"  ✓ f16 product within f16 precision")

    # ---- case: bf16 unary (tanh) ----
    print("case: bf16 tanh — unary path through f32 accumulator")
    a_f = [0.0, 1.0, -1.0, 0.5]
    a_bf = array.array("H", [f32_to_bf16(v) for v in a_f])
    exe = compile_program(api, client, BF16_TANH_MLIR)
    a_buf = make_buffer(api, client, a_bf, (4,), PJRT_Buffer_Type_BF16)
    out_buf = execute_one_output(api, exe, [a_buf])
    out_bits = buffer_to_u16_array(api, out_buf, 4)
    expected_bf = [f32_to_bf16(math.tanh(v)) for v in a_f]
    assert list(out_bits) == expected_bf, (
        f"bf16 tanh mismatch: out={list(out_bits)} expected={expected_bf}"
    )
    print(f"  ✓ bf16 tanh matches reference")

    # ---- case: bf16 matmul ----
    print("case: bf16 matmul — dot_general on bf16 inputs/output (f32 compute)")
    a_f = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]  # 2x3
    b_f = [
        1.0, 0.0, 0.0, 1.0,
        0.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 1.0,
    ]  # 3x4 — small integer values so bf16 rounding is exact
    a_bf = array.array("H", [f32_to_bf16(v) for v in a_f])
    b_bf = array.array("H", [f32_to_bf16(v) for v in b_f])
    exe = compile_program(api, client, BF16_MATMUL_MLIR)
    a_buf = make_buffer(api, client, a_bf, (2, 3), PJRT_Buffer_Type_BF16)
    b_buf = make_buffer(api, client, b_bf, (3, 4), PJRT_Buffer_Type_BF16)
    out_buf = execute_one_output(api, exe, [a_buf, b_buf])
    out_bits = buffer_to_u16_array(api, out_buf, 8)
    out_f = [bf16_to_f32(v) for v in out_bits]
    # Reference: do matmul in f32.
    ref = [0.0] * 8
    for i in range(2):
        for j in range(4):
            s = 0.0
            for k in range(3):
                s += a_f[i * 3 + k] * b_f[k * 4 + j]
            ref[i * 4 + j] = s
    # Compare in bf16 space.
    for i in range(8):
        assert out_f[i] == ref[i], (
            f"bf16 matmul at {i}: got {out_f[i]} expected {ref[i]}"
        )
    print(f"  ✓ bf16 matmul: {out_f} (matches f32 matmul reference)")

    # ---- integration: bf16 self-attention end-to-end ----
    print("integration: bf16 self-attention — softmax(Q@K^T) @ V over [3,4]")
    T, d = 3, 4
    rngB = random.Random(101)
    q_host = [rngB.uniform(-1, 1) for _ in range(T * d)]
    k_host = [rngB.uniform(-1, 1) for _ in range(T * d)]
    v_host = [rngB.uniform(-1, 1) for _ in range(T * d)]
    # Reference: do everything in bf16-rounded f32 to match the runtime.
    def py_bf16_attn(q, k, v, T, d):
        # Round inputs to bf16 first to match the runtime's storage.
        def bf(x): return bf16_to_f32(f32_to_bf16(x))
        q = [bf(x) for x in q]
        k = [bf(x) for x in k]
        v = [bf(x) for x in v]
        logits = [[sum(q[i * d + l] * k[j * d + l] for l in range(d))
                   for j in range(T)] for i in range(T)]
        logits = [[bf(x) for x in row] for row in logits]  # round to bf16
        weights = []
        for row in logits:
            m = max(row)
            es = [bf(math.exp(bf(v - m))) for v in row]
            s = bf(sum(es))
            weights.append([bf(e / s) for e in es])
        out = [0.0] * (T * d)
        for i in range(T):
            for c in range(d):
                out[i * d + c] = bf(sum(weights[i][j] * v[j * d + c]
                                       for j in range(T)))
        return out

    expected = py_bf16_attn(q_host, k_host, v_host, T, d)
    q_bf = array.array("H", [f32_to_bf16(x) for x in q_host])
    k_bf = array.array("H", [f32_to_bf16(x) for x in k_host])
    v_bf = array.array("H", [f32_to_bf16(x) for x in v_host])
    exe = compile_program(api, client, BF16_ATTENTION_MLIR)
    q_buf = make_buffer(api, client, q_bf, (T, d), PJRT_Buffer_Type_BF16)
    k_buf = make_buffer(api, client, k_bf, (T, d), PJRT_Buffer_Type_BF16)
    v_buf = make_buffer(api, client, v_bf, (T, d), PJRT_Buffer_Type_BF16)
    out_buf = execute_one_output(api, exe, [q_buf, k_buf, v_buf])
    out_bits = buffer_to_u16_array(api, out_buf, T * d)
    out_f = [bf16_to_f32(v) for v in out_bits]
    # Both runtime and reference do bf16 rounding at every step — allow some
    # slack since the reference may diverge slightly from the runtime's exact
    # rounding sequence.
    for i in range(T * d):
        assert math.isclose(out_f[i], expected[i], rel_tol=0.1, abs_tol=0.02), (
            f"bf16 attention at {i}: got {out_f[i]} expected {expected[i]}"
        )
    print(f"  ✓ bf16 attention runs end-to-end (T={T}, d={d})")
    print(f"    out: {[round(v, 4) for v in out_f]}")

    # ---- case: bf16 convolution ----
    print("case: bf16 convolution NHWC [1,4,4,2] @ HWIO [3,3,2,3] -> [1,2,2,3]")
    rngK = random.Random(13)
    Nh, H, W, Ci = 1, 4, 4, 2
    Hk, Wk, Co = 3, 3, 3
    x_host = [rngK.uniform(-1, 1) for _ in range(Nh * H * W * Ci)]
    k_host = [rngK.uniform(-1, 1) for _ in range(Hk * Wk * Ci * Co)]
    x_bf = array.array("H", [f32_to_bf16(v) for v in x_host])
    k_bf = array.array("H", [f32_to_bf16(v) for v in k_host])
    exe = compile_program(api, client, BF16_CONV_MLIR)
    x_buf = make_buffer(api, client, x_bf, (1, 4, 4, 2), PJRT_Buffer_Type_BF16)
    k_buf = make_buffer(api, client, k_bf, (3, 3, 2, 3), PJRT_Buffer_Type_BF16)
    out_buf = execute_one_output(api, exe, [x_buf, k_buf])
    out_bits = buffer_to_u16_array(api, out_buf, 1 * 2 * 2 * 3)
    out_f = [bf16_to_f32(b) for b in out_bits]
    # Reference: convert bf16-rounded inputs and do conv in f32, round to bf16.
    def bf(x): return bf16_to_f32(f32_to_bf16(x))
    x_q = [bf(v) for v in x_host]
    k_q = [bf(v) for v in k_host]
    expected = []
    Hout, Wout = 2, 2
    for bi in range(Nh):
        for h in range(Hout):
            for w in range(Wout):
                for co in range(Co):
                    s = 0.0
                    for hk in range(Hk):
                        for wk in range(Wk):
                            for ci in range(Ci):
                                xi = ((bi * H + h + hk) * W + w + wk) * Ci + ci
                                ki = ((hk * Wk + wk) * Ci + ci) * Co + co
                                s += x_q[xi] * k_q[ki]
                    expected.append(bf(s))
    for i in range(len(out_f)):
        assert math.isclose(out_f[i], expected[i], rel_tol=0.1, abs_tol=0.02), (
            f"bf16 conv at {i}: got {out_f[i]} expected {expected[i]}"
        )
    print(f"  ✓ bf16 conv: {len(out_f)} outputs within bf16 tolerance")

    # ---- case: bf16 max-pool ----
    print("case: bf16 max-pool 2x2 stride 2 over NHWC [1,4,4,1] -> [1,2,2,1]")
    src = [1.0, 2.0, 5.0, 6.0,
           3.0, 4.0, 7.0, 8.0,
           9.0, 10., 13., 14.,
           11., 12., 15., 16.]
    src_bf = array.array("H", [f32_to_bf16(v) for v in src])
    exe = compile_program(api, client, BF16_MAX_POOL_MLIR)
    in_buf = make_buffer(api, client, src_bf, (1, 4, 4, 1), PJRT_Buffer_Type_BF16)
    out_buf = execute_one_output(api, exe, [in_buf])
    out_bits = buffer_to_u16_array(api, out_buf, 4)
    out_f = [bf16_to_f32(b) for b in out_bits]
    assert out_f == [4.0, 8.0, 12.0, 16.0], (
        f"bf16 max-pool mismatch: out={out_f}"
    )
    print(f"  ✓ {out_f}")

    # ---- case: bf16 gather (embedding lookup) ----
    print("case: bf16 gather — emb[5,4] @ indices[3] -> [3,4]")
    V, D = 5, 4
    emb_f = [float(i) for i in range(V * D)]
    emb_bf = array.array("H", [f32_to_bf16(v) for v in emb_f])
    ix = array.array("i", [2, 0, 4])
    exe = compile_program(api, client, BF16_GATHER_MLIR)
    e_buf  = make_buffer(api, client, emb_bf, (V, D), PJRT_Buffer_Type_BF16)
    ix_buf = make_buffer(api, client, ix, (3,), PJRT_Buffer_Type_S32)
    out_buf = execute_one_output(api, exe, [e_buf, ix_buf])
    out_bits = buffer_to_u16_array(api, out_buf, 3 * D)
    out_f = [bf16_to_f32(b) for b in out_bits]
    expected_f = []
    for i in ix:
        for c in range(D):
            expected_f.append(bf16_to_f32(emb_bf[i * D + c]))
    assert out_f == expected_f, f"bf16 gather: out={out_f} expected={expected_f}"
    print(f"  ✓ bf16 gather rows {list(ix)}: {out_f}")

    # ---- case: f32 -> f16 -> f32 round-trip ----
    print("case: convert f32 -> f16 then back -> f32 (round-trip)")
    # f16 maxes around 65504; pick safe values.
    src = array.array("f", [0.0, 1.0, -1.0, 3.140625, 100.0, 0.5, -42.0, 0.0625])
    exe = compile_program(api, client, CONVERT_F32_TO_F16_MLIR)
    in_buf = make_buffer(api, client, src, (8,))
    f16_buf = execute_one_output(api, exe, [in_buf])
    f16_bits = buffer_to_u16_array(api, f16_buf, 8)
    expected_bits = [f32_to_f16(v) for v in src]
    assert list(f16_bits) == expected_bits, (
        f"f16 bit-level mismatch: out={list(f16_bits)} expected={expected_bits}"
    )
    # f16 -> f32 inverse.
    f16_array = array.array("H", [f16_bits[i] for i in range(8)])
    exe = compile_program(api, client, CONVERT_F16_TO_F32_MLIR)
    f16_in = make_buffer(api, client, f16_array, (8,), PJRT_Buffer_Type_F16)
    f_out = execute_one_output(api, exe, [f16_in])
    f_back = buffer_to_array(api, f_out, 8)
    for i in range(8):
        ref = f16_to_f32(f16_bits[i])
        assert math.isclose(f_back[i], ref, rel_tol=0, abs_tol=1e-30), (
            f"f16 round-trip mismatch at {i}: got {f_back[i]} ref {ref}"
        )
    print(f"  ✓ bit-exact f32→f16 + lossless f16→f32 inverse")

    # ---- case: reshape f32[8] -> f32[2,4] ----
    print("case: reshape f32[8] -> f32[2,4]")
    src = array.array("f", [float(i) for i in range(8)])
    exe = compile_program(api, client, RESHAPE_1D_TO_2D_MLIR)
    in_buf = make_buffer(api, client, src, (8,))
    out_buf = execute_one_output(api, exe, [in_buf])
    out = buffer_to_array(api, out_buf, 8)
    # Same row-major bytes — exactly equal.
    assert list(out) == list(src), (
        f"reshape 1D->2D mismatch: out={list(out)} expected={list(src)}"
    )
    print(f"  ✓ bytes preserved (row-major)")

    # ---- case: reshape f32[2,4] -> f32[8] ----
    print("case: reshape f32[2,4] -> f32[8]")
    exe = compile_program(api, client, RESHAPE_2D_TO_1D_MLIR)
    in_buf = make_buffer(api, client, src, (2, 4))
    out_buf = execute_one_output(api, exe, [in_buf])
    out = buffer_to_array(api, out_buf, 8)
    assert list(out) == list(src), (
        f"reshape 2D->1D mismatch: out={list(out)} expected={list(src)}"
    )
    print(f"  ✓ bytes preserved")

    # ---- case: reshape f32[2,3,4] -> f32[6,4] ----
    print("case: reshape f32[2,3,4] -> f32[6,4]")
    src3 = array.array("f", [float(i) for i in range(24)])
    exe = compile_program(api, client, RESHAPE_3D_TO_2D_MLIR)
    in_buf = make_buffer(api, client, src3, (2, 3, 4))
    out_buf = execute_one_output(api, exe, [in_buf])
    out = buffer_to_array(api, out_buf, 24)
    assert list(out) == list(src3)
    print(f"  ✓ bytes preserved (24 elements)")

    # ---- case: matrix transpose f32[2,3] -> f32[3,2] ----
    print("case: transpose f32[2,3] -> f32[3,2] (perm=[1,0])")
    # Row-major: [[0,1,2],[3,4,5]]
    src = array.array("f", [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    # Expected transposed (row-major [[0,3],[1,4],[2,5]]):
    expected = [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
    exe = compile_program(api, client, TRANSPOSE_2D_MLIR)
    in_buf = make_buffer(api, client, src, (2, 3))
    out_buf = execute_one_output(api, exe, [in_buf])
    out = buffer_to_array(api, out_buf, 6)
    assert list(out) == expected, (
        f"transpose 2D mismatch: out={list(out)} expected={expected}"
    )
    print(f"  ✓ matrix transposed correctly")

    # ---- case: 3D axis rotation f32[2,3,4] -> f32[3,4,2] ----
    print("case: transpose f32[2,3,4] -> f32[3,4,2] (perm=[1,2,0])")
    src3 = array.array("f", [float(i) for i in range(24)])
    # perm=[1,2,0] means result[a,b,c] = input[c,a,b]
    # result shape is (3, 4, 2)
    def py_perm120(src, in_dims, out_dims):
        out = [0.0] * (out_dims[0] * out_dims[1] * out_dims[2])
        for a in range(out_dims[0]):
            for b in range(out_dims[1]):
                for c in range(out_dims[2]):
                    src_idx = c * (in_dims[1] * in_dims[2]) + a * in_dims[2] + b
                    out_idx = a * (out_dims[1] * out_dims[2]) + b * out_dims[2] + c
                    out[out_idx] = src[src_idx]
        return out
    expected = py_perm120(src3, (2, 3, 4), (3, 4, 2))
    exe = compile_program(api, client, TRANSPOSE_3D_MLIR)
    in_buf = make_buffer(api, client, src3, (2, 3, 4))
    out_buf = execute_one_output(api, exe, [in_buf])
    out = buffer_to_array(api, out_buf, 24)
    assert list(out) == expected, (
        f"transpose 3D mismatch: out={list(out)} expected={expected}"
    )
    print(f"  ✓ 3D axes rotated correctly (24 elements)")

    # ---- case: identity permutation — no-op ----
    print("case: transpose identity (perm=[0,1])")
    src = array.array("f", [float(i) for i in range(12)])
    exe = compile_program(api, client, TRANSPOSE_IDENTITY_MLIR)
    in_buf = make_buffer(api, client, src, (3, 4))
    out_buf = execute_one_output(api, exe, [in_buf])
    out = buffer_to_array(api, out_buf, 12)
    assert list(out) == list(src), (
        f"identity transpose changed bytes: out={list(out)} expected={list(src)}"
    )
    print(f"  ✓ identity perm is a true no-op")

    # ---- case: 1D dense slice x[2:7] ----
    print("case: slice f32[10][2:7] -> f32[5]")
    src = array.array("f", [float(i) for i in range(10)])
    expected = list(src[2:7])
    exe = compile_program(api, client, SLICE_1D_DENSE_MLIR)
    in_buf = make_buffer(api, client, src, (10,))
    out_buf = execute_one_output(api, exe, [in_buf])
    out = buffer_to_array(api, out_buf, 5)
    assert list(out) == expected, (
        f"slice 1D dense mismatch: out={list(out)} expected={expected}"
    )
    print(f"  ✓ matches src[2:7]")

    # ---- case: 1D strided slice x[0:10:2] ----
    print("case: slice f32[10][0:10:2] -> f32[5]")
    expected = list(src[0:10:2])
    exe = compile_program(api, client, SLICE_1D_STRIDED_MLIR)
    in_buf = make_buffer(api, client, src, (10,))
    out_buf = execute_one_output(api, exe, [in_buf])
    out = buffer_to_array(api, out_buf, 5)
    assert list(out) == expected, (
        f"slice 1D strided mismatch: out={list(out)} expected={expected}"
    )
    print(f"  ✓ matches src[::2]")

    # ---- case: 2D top-left square slice x[0:2, 0:2] ----
    print("case: slice f32[4,4][0:2,0:2] -> f32[2,2]")
    src2 = array.array("f", [float(i) for i in range(16)])
    # row-major: row r col c → 4*r + c. Slicing rows 0..1 cols 0..1:
    expected = [src2[0], src2[1], src2[4], src2[5]]
    exe = compile_program(api, client, SLICE_2D_MLIR)
    in_buf = make_buffer(api, client, src2, (4, 4))
    out_buf = execute_one_output(api, exe, [in_buf])
    out = buffer_to_array(api, out_buf, 4)
    assert list(out) == expected, (
        f"slice 2D mismatch: out={list(out)} expected={expected}"
    )
    print(f"  ✓ extracts the 2x2 top-left submatrix")

    # ---- case: reduce sum along axis 0 of f32[4,3] -> f32[3] ----
    print("case: reduce sum axis=0 over f32[4,3]")
    src = array.array("f", [float(i) for i in range(12)])  # row-major 4x3
    expected = [sum(src[r * 3 + c] for r in range(4)) for c in range(3)]
    exe = compile_program(api, client, REDUCE_SUM_AXIS0_MLIR)
    in_buf = make_buffer(api, client, src, (4, 3))
    init_buf = make_buffer(api, client, array.array("f", [0.0]), ())
    out_buf = execute_one_output(api, exe, [in_buf, init_buf])
    out = buffer_to_array(api, out_buf, 3)
    assert approx_equal(list(out), expected), (
        f"reduce sum axis=0 mismatch: out={list(out)} expected={expected}"
    )
    print(f"  ✓ column sums match")

    # ---- case: reduce sum along axis 1 of f32[2,4] -> f32[2] ----
    print("case: reduce sum axis=1 over f32[2,4]")
    src = array.array("f", [float(i) for i in range(8)])
    expected = [sum(src[r * 4 + c] for c in range(4)) for r in range(2)]
    exe = compile_program(api, client, REDUCE_SUM_AXIS1_MLIR)
    in_buf = make_buffer(api, client, src, (2, 4))
    init_buf = make_buffer(api, client, array.array("f", [0.0]), ())
    out_buf = execute_one_output(api, exe, [in_buf, init_buf])
    out = buffer_to_array(api, out_buf, 2)
    assert approx_equal(list(out), expected), (
        f"reduce sum axis=1 mismatch: out={list(out)} expected={expected}"
    )
    print(f"  ✓ row sums match")

    # ---- case: full reduction to scalar ----
    print("case: reduce sum all axes f32[2,3] -> f32 (scalar)")
    src = array.array("f", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    expected = [sum(src)]
    exe = compile_program(api, client, REDUCE_SUM_ALL_MLIR)
    in_buf = make_buffer(api, client, src, (2, 3))
    init_buf = make_buffer(api, client, array.array("f", [0.0]), ())
    out_buf = execute_one_output(api, exe, [in_buf, init_buf])
    out = buffer_to_array(api, out_buf, 1)
    assert approx_equal(list(out), expected), (
        f"reduce sum all mismatch: out={list(out)} expected={expected}"
    )
    print(f"  ✓ scalar total = {expected[0]}")

    # ---- case: reduce max along axis 0 ----
    print("case: reduce max axis=0 over f32[3,4]")
    src = array.array("f", [
        1.0, 5.0, 3.0, 7.0,
        4.0, 2.0, 8.0, 1.0,
        6.0, 0.0, 2.0, 9.0,
    ])
    expected = [max(src[r * 4 + c] for r in range(3)) for c in range(4)]
    exe = compile_program(api, client, REDUCE_MAX_AXIS0_MLIR)
    in_buf = make_buffer(api, client, src, (3, 4))
    init_buf = make_buffer(api, client, array.array("f", [-1e38]), ())
    out_buf = execute_one_output(api, exe, [in_buf, init_buf])
    out = buffer_to_array(api, out_buf, 4)
    assert list(out) == expected, (
        f"reduce max axis=0 mismatch: out={list(out)} expected={expected}"
    )
    print(f"  ✓ column maxes match")

    # ---- integration: row-wise softmax over f32[2,4] ----
    print("integration: row-wise softmax over f32[2,4]")
    rows, cols = 2, 4
    rng2 = random.Random(42)
    x_host = array.array("f", [rng2.uniform(-2, 2) for _ in range(rows * cols)])
    def py_softmax_row(row):
        m = max(row)
        es = [math.exp(v - m) for v in row]
        s = sum(es)
        return [e / s for e in es]
    expected = []
    for r in range(rows):
        expected.extend(py_softmax_row(list(x_host)[r * cols:(r + 1) * cols]))
    exe = compile_program(api, client, SOFTMAX_MLIR)
    x_buf = make_buffer(api, client, x_host, (rows, cols))
    out_buf = execute_one_output(api, exe, [x_buf])
    out = buffer_to_array(api, out_buf, rows * cols)
    assert approx_equal(list(out), expected, atol=1e-6), (
        f"softmax mismatch:\n  out      ={list(out)}\n  expected ={expected}"
    )
    # Each row's softmax should also sum to 1.
    for r in range(rows):
        row_sum = sum(out[r * cols:(r + 1) * cols])
        assert math.isclose(row_sum, 1.0, abs_tol=1e-6), (
            f"row {r} sum = {row_sum}, expected 1.0"
        )
    print(f"  ✓ all {rows * cols} values match reference; both rows sum to 1")

    # ---- integration: row-wise RMSNorm over f32[2,8] ----
    print("integration: row-wise RMSNorm over f32[2,8]")
    rows, cols = 2, 8
    x_host = array.array("f", [rng2.uniform(-2, 2) for _ in range(rows * cols)])
    def py_rmsnorm_row(row, eps=1e-5):
        mean_sq = sum(v * v for v in row) / len(row)
        inv = 1.0 / math.sqrt(mean_sq + eps)
        return [v * inv for v in row]
    expected = []
    for r in range(rows):
        expected.extend(
            py_rmsnorm_row(list(x_host)[r * cols:(r + 1) * cols])
        )
    exe = compile_program(api, client, RMSNORM_MLIR)
    x_buf = make_buffer(api, client, x_host, (rows, cols))
    out_buf = execute_one_output(api, exe, [x_buf])
    out = buffer_to_array(api, out_buf, rows * cols)
    assert approx_equal(list(out), expected, atol=1e-6), (
        f"rmsnorm mismatch:\n  out      ={list(out)}\n  expected ={expected}"
    )
    print(f"  ✓ all {rows * cols} values match reference RMSNorm")

    # ---- case: iota 1D ----
    print("case: iota along axis 0 -> f32[6]")
    exe = compile_program(api, client, IOTA_1D_MLIR)
    out_buf = execute_one_output(api, exe, [])
    out = buffer_to_array(api, out_buf, 6)
    assert list(out) == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    print(f"  ✓ [0..5]")

    # ---- case: iota 2D axis=0 (row index) ----
    print("case: iota axis=0 -> f32[3,4]")
    exe = compile_program(api, client, IOTA_2D_AXIS0_MLIR)
    out_buf = execute_one_output(api, exe, [])
    out = buffer_to_array(api, out_buf, 12)
    # Each row r contains [r, r, r, r]
    expected = [float(r) for r in range(3) for _ in range(4)]
    assert list(out) == expected
    print(f"  ✓ row indices broadcast across columns")

    # ---- case: iota 2D axis=1 (col index) ----
    print("case: iota axis=1 -> f32[3,4]")
    exe = compile_program(api, client, IOTA_2D_AXIS1_MLIR)
    out_buf = execute_one_output(api, exe, [])
    out = buffer_to_array(api, out_buf, 12)
    # Each row contains [0, 1, 2, 3]
    expected = [float(c) for _ in range(3) for c in range(4)]
    assert list(out) == expected
    print(f"  ✓ col indices repeated each row")

    # ---- case: 1D concat ----
    print("case: concat f32[3] + f32[2] -> f32[5]")
    a = array.array("f", [1.0, 2.0, 3.0])
    b = array.array("f", [10.0, 20.0])
    exe = compile_program(api, client, CONCAT_1D_MLIR)
    a_buf = make_buffer(api, client, a, (3,))
    b_buf = make_buffer(api, client, b, (2,))
    out_buf = execute_one_output(api, exe, [a_buf, b_buf])
    out = buffer_to_array(api, out_buf, 5)
    assert list(out) == [1.0, 2.0, 3.0, 10.0, 20.0]
    print(f"  ✓ {list(out)}")

    # ---- case: 2D concat axis=0 (stack rows) ----
    print("case: concat f32[2,4] + f32[3,4] -> f32[5,4] (axis=0)")
    a2 = array.array("f", [float(i) for i in range(8)])
    b2 = array.array("f", [100.0 + i for i in range(12)])
    exe = compile_program(api, client, CONCAT_2D_AXIS0_MLIR)
    a_buf = make_buffer(api, client, a2, (2, 4))
    b_buf = make_buffer(api, client, b2, (3, 4))
    out_buf = execute_one_output(api, exe, [a_buf, b_buf])
    out = buffer_to_array(api, out_buf, 20)
    # First 8 elements should be a, then 12 elements of b.
    assert list(out) == list(a2) + list(b2)
    print(f"  ✓ rows stacked correctly")

    # ---- case: 2D concat axis=1 (stack columns) ----
    print("case: concat f32[3,2] + f32[3,4] -> f32[3,6] (axis=1)")
    a3 = array.array("f", [float(i) for i in range(6)])  # 3x2
    b3 = array.array("f", [100.0 + i for i in range(12)])  # 3x4
    exe = compile_program(api, client, CONCAT_2D_AXIS1_MLIR)
    a_buf = make_buffer(api, client, a3, (3, 2))
    b_buf = make_buffer(api, client, b3, (3, 4))
    out_buf = execute_one_output(api, exe, [a_buf, b_buf])
    out = buffer_to_array(api, out_buf, 18)
    # Row r of output = a row r ++ b row r
    expected = []
    for r in range(3):
        expected.extend([a3[r * 2 + c] for c in range(2)])
        expected.extend([b3[r * 4 + c] for c in range(4)])
    assert list(out) == expected
    print(f"  ✓ columns stacked correctly")

    # ---- case: 3-way 1D concat ----
    print("case: concat f32[2] + f32[3] + f32[4] -> f32[9]")
    a = array.array("f", [1.0, 2.0])
    b = array.array("f", [10.0, 20.0, 30.0])
    c = array.array("f", [100.0, 200.0, 300.0, 400.0])
    exe = compile_program(api, client, CONCAT_3WAY_MLIR)
    a_buf = make_buffer(api, client, a, (2,))
    b_buf = make_buffer(api, client, b, (3,))
    c_buf = make_buffer(api, client, c, (4,))
    out_buf = execute_one_output(api, exe, [a_buf, b_buf, c_buf])
    out = buffer_to_array(api, out_buf, 9)
    assert list(out) == list(a) + list(b) + list(c)
    print(f"  ✓ {list(out)}")

    # ---- case: 2D matmul ----
    print("case: dot_general f32[2,3] @ f32[3,4] -> f32[2,4]")
    a = array.array("f", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])  # 2x3
    b = array.array("f", [
        1.0, 0.0, 0.0, 1.0,
        0.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 1.0,
    ])  # 3x4
    def py_matmul(A, M, K, B, N):
        out = [0.0] * (M * N)
        for i in range(M):
            for j in range(N):
                s = 0.0
                for k in range(K):
                    s += A[i * K + k] * B[k * N + j]
                out[i * N + j] = s
        return out
    expected = py_matmul(list(a), 2, 3, list(b), 4)
    exe = compile_program(api, client, MATMUL_MLIR)
    a_buf = make_buffer(api, client, a, (2, 3))
    b_buf = make_buffer(api, client, b, (3, 4))
    out_buf = execute_one_output(api, exe, [a_buf, b_buf])
    out = buffer_to_array(api, out_buf, 8)
    assert approx_equal(list(out), expected), (
        f"matmul mismatch: out={list(out)} expected={expected}"
    )
    print(f"  ✓ {list(out)}")

    # ---- case: batched matmul ----
    print("case: dot_general batched f32[2,2,3] @ f32[2,3,4] -> f32[2,2,4]")
    rng3 = random.Random(7)
    a_bm = [rng3.uniform(-1, 1) for _ in range(2 * 2 * 3)]
    b_bm = [rng3.uniform(-1, 1) for _ in range(2 * 3 * 4)]
    expected = []
    for bi in range(2):
        a_slice = a_bm[bi * 6:(bi + 1) * 6]
        b_slice = b_bm[bi * 12:(bi + 1) * 12]
        expected.extend(py_matmul(a_slice, 2, 3, b_slice, 4))
    exe = compile_program(api, client, BATCH_MATMUL_MLIR)
    a_buf = make_buffer(api, client, array.array("f", a_bm), (2, 2, 3))
    b_buf = make_buffer(api, client, array.array("f", b_bm), (2, 3, 4))
    out_buf = execute_one_output(api, exe, [a_buf, b_buf])
    out = buffer_to_array(api, out_buf, 16)
    assert approx_equal(list(out), expected, atol=1e-5)
    print(f"  ✓ batched matmul matches reference (16 elements)")

    # ---- case: vec @ mat ----
    print("case: dot_general vec[3] @ mat[3,4] -> vec[4]")
    v = array.array("f", [1.0, 2.0, 3.0])
    m = array.array("f", [
        1.0, 0.0, 1.0, 0.0,
        0.0, 1.0, 0.0, 1.0,
        1.0, 1.0, 0.0, 0.0,
    ])  # 3x4
    expected = [sum(v[k] * m[k * 4 + j] for k in range(3)) for j in range(4)]
    exe = compile_program(api, client, VECMAT_MLIR)
    v_buf = make_buffer(api, client, v, (3,))
    m_buf = make_buffer(api, client, m, (3, 4))
    out_buf = execute_one_output(api, exe, [v_buf, m_buf])
    out = buffer_to_array(api, out_buf, 4)
    assert approx_equal(list(out), expected), (
        f"vec@mat mismatch: out={list(out)} expected={expected}"
    )
    print(f"  ✓ {list(out)}")

    # ---- integration: Linear + ReLU layer ----
    print("integration: Linear+ReLU — y = max(x @ W + b, 0) over [4,3]→[4,5]")
    rngL = random.Random(11)
    x_lin = [rngL.uniform(-1, 1) for _ in range(4 * 3)]
    w_lin = [rngL.uniform(-1, 1) for _ in range(3 * 5)]
    b_lin = [rngL.uniform(-0.5, 0.5) for _ in range(5)]
    def py_linear_relu(x, w, b, B, K, N):
        out = [0.0] * (B * N)
        for i in range(B):
            for j in range(N):
                s = b[j]
                for k in range(K):
                    s += x[i * K + k] * w[k * N + j]
                out[i * N + j] = max(s, 0.0)
        return out
    expected = py_linear_relu(x_lin, w_lin, b_lin, 4, 3, 5)
    exe = compile_program(api, client, LINEAR_RELU_MLIR)
    x_buf = make_buffer(api, client, array.array("f", x_lin), (4, 3))
    w_buf = make_buffer(api, client, array.array("f", w_lin), (3, 5))
    b_buf = make_buffer(api, client, array.array("f", b_lin), (5,))
    out_buf = execute_one_output(api, exe, [x_buf, w_buf, b_buf])
    out = buffer_to_array(api, out_buf, 20)
    assert approx_equal(list(out), expected, atol=1e-5), (
        f"linear+relu mismatch:\n  out      ={list(out)}\n  expected ={expected}"
    )
    print(f"  ✓ Linear+ReLU layer (20 outputs) matches reference")

    # ---- integration: single-head self-attention ----
    print("integration: self-attention — softmax(Q @ K^T) @ V over [3,4]")
    rngA = random.Random(23)
    q_host = [rngA.uniform(-1, 1) for _ in range(3 * 4)]
    k_host = [rngA.uniform(-1, 1) for _ in range(3 * 4)]
    v_host = [rngA.uniform(-1, 1) for _ in range(3 * 4)]
    def py_attn(q, k, v, T, d):
        # logits[i,j] = sum_l q[i,l] * k[j,l]
        logits = [[sum(q[i * d + l] * k[j * d + l] for l in range(d))
                   for j in range(T)] for i in range(T)]
        # softmax row-wise
        weights = []
        for row in logits:
            m = max(row)
            es = [math.exp(v - m) for v in row]
            s = sum(es)
            weights.append([e / s for e in es])
        # out[i,c] = sum_j weights[i,j] * v[j,c]
        out = [0.0] * (T * d)
        for i in range(T):
            for c in range(d):
                out[i * d + c] = sum(weights[i][j] * v[j * d + c] for j in range(T))
        return out
    expected = py_attn(q_host, k_host, v_host, 3, 4)
    exe = compile_program(api, client, ATTENTION_MLIR)
    q_buf = make_buffer(api, client, array.array("f", q_host), (3, 4))
    k_buf = make_buffer(api, client, array.array("f", k_host), (3, 4))
    v_buf = make_buffer(api, client, array.array("f", v_host), (3, 4))
    out_buf = execute_one_output(api, exe, [q_buf, k_buf, v_buf])
    out = buffer_to_array(api, out_buf, 12)
    assert approx_equal(list(out), expected, atol=1e-5), (
        f"attention mismatch:\n  out      ={list(out)}\n  expected ={expected}"
    )
    print(f"  ✓ self-attention (12 outputs) matches reference")

    # ---- case: 1D pad ----
    print("case: pad f32[3] with 2 zeros on each side -> f32[7]")
    src = array.array("f", [1.0, 2.0, 3.0])
    exe = compile_program(api, client, PAD_1D_MLIR)
    in_buf = make_buffer(api, client, src, (3,))
    pv_buf = make_buffer(api, client, array.array("f", [0.0]), ())
    out_buf = execute_one_output(api, exe, [in_buf, pv_buf])
    out = buffer_to_array(api, out_buf, 7)
    assert list(out) == [0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0]
    print(f"  ✓ {list(out)}")

    # ---- case: 2D pad with non-zero pad value ----
    print("case: pad f32[2,3] -> f32[4,5] with pad_value=-1.0")
    src = array.array("f", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])  # 2x3
    exe = compile_program(api, client, PAD_2D_MLIR)
    in_buf = make_buffer(api, client, src, (2, 3))
    pv_buf = make_buffer(api, client, array.array("f", [-1.0]), ())
    out_buf = execute_one_output(api, exe, [in_buf, pv_buf])
    out = buffer_to_array(api, out_buf, 20)
    # Row-major 4x5 with the 2x3 block at rows 1..2, cols 1..3:
    # row 0: all -1
    # row 1: -1, 1, 2, 3, -1
    # row 2: -1, 4, 5, 6, -1
    # row 3: all -1
    expected = (
        [-1.0] * 5 +
        [-1.0, 1.0, 2.0, 3.0, -1.0] +
        [-1.0, 4.0, 5.0, 6.0, -1.0] +
        [-1.0] * 5
    )
    assert list(out) == expected, (
        f"pad 2D mismatch:\n  out      ={list(out)}\n  expected ={expected}"
    )
    print(f"  ✓ inner 2x3 block surrounded by -1.0 frame")

    # ---- case: dynamic_slice 1D, start=3 ----
    print("case: dynamic_slice f32[10] start=3 size=4 -> f32[4]")
    src = array.array("f", [float(i) for i in range(10)])
    exe = compile_program(api, client, DYNAMIC_SLICE_1D_MLIR)
    x_buf = make_buffer(api, client, src, (10,))
    s_buf = make_buffer(api, client, array.array("i", [3]), (), PJRT_Buffer_Type_S32)
    out_buf = execute_one_output(api, exe, [x_buf, s_buf])
    out = buffer_to_array(api, out_buf, 4)
    assert list(out) == [3.0, 4.0, 5.0, 6.0]
    print(f"  ✓ {list(out)}")

    # ---- case: dynamic_slice 1D, start clamped (start=8, size=4 -> clamp to 6) ----
    print("case: dynamic_slice clamps start=8 to 6 (10-4)")
    s_buf = make_buffer(api, client, array.array("i", [8]), (), PJRT_Buffer_Type_S32)
    out_buf = execute_one_output(api, exe, [x_buf, s_buf])
    out = buffer_to_array(api, out_buf, 4)
    assert list(out) == [6.0, 7.0, 8.0, 9.0]
    print(f"  ✓ {list(out)} (clamped from start=8 to 6)")

    # ---- case: dynamic_slice 2D, row=1, col=2 ----
    print("case: dynamic_slice f32[4,6] start=(1,2) size=(2,3) -> f32[2,3]")
    src = array.array("f", [float(i) for i in range(24)])  # 4x6
    exe = compile_program(api, client, DYNAMIC_SLICE_2D_MLIR)
    x_buf = make_buffer(api, client, src, (4, 6))
    r_buf = make_buffer(api, client, array.array("i", [1]), (), PJRT_Buffer_Type_S32)
    c_buf = make_buffer(api, client, array.array("i", [2]), (), PJRT_Buffer_Type_S32)
    out_buf = execute_one_output(api, exe, [x_buf, r_buf, c_buf])
    out = buffer_to_array(api, out_buf, 6)
    # Rows 1..2, cols 2..4: row-major flatten of src[1:3, 2:5]
    expected = [src[1 * 6 + 2], src[1 * 6 + 3], src[1 * 6 + 4],
                src[2 * 6 + 2], src[2 * 6 + 3], src[2 * 6 + 4]]
    assert list(out) == expected, (
        f"dynamic_slice 2D mismatch: out={list(out)} expected={expected}"
    )
    print(f"  ✓ {list(out)}")

    # ---- case: dynamic_update_slice 1D ----
    print("case: dynamic_update_slice f32[10] update[3]@start=4")
    base = array.array("f", [float(i) for i in range(10)])
    upd  = array.array("f", [-1.0, -2.0, -3.0])
    exe = compile_program(api, client, DUS_1D_MLIR)
    x_buf = make_buffer(api, client, base, (10,))
    u_buf = make_buffer(api, client, upd, (3,))
    s_buf = make_buffer(api, client, array.array("i", [4]), (), PJRT_Buffer_Type_S32)
    out_buf = execute_one_output(api, exe, [x_buf, u_buf, s_buf])
    out = buffer_to_array(api, out_buf, 10)
    expected = [0.0, 1.0, 2.0, 3.0, -1.0, -2.0, -3.0, 7.0, 8.0, 9.0]
    assert list(out) == expected, (
        f"DUS 1D mismatch: out={list(out)} expected={expected}"
    )
    print(f"  ✓ {list(out)}")

    # ---- case: DUS clamp test (start=9, size=3 -> clamp to 7) ----
    print("case: DUS clamps start=9 to 7 (10-3)")
    s_buf = make_buffer(api, client, array.array("i", [9]), (), PJRT_Buffer_Type_S32)
    out_buf = execute_one_output(api, exe, [x_buf, u_buf, s_buf])
    out = buffer_to_array(api, out_buf, 10)
    expected = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -1.0, -2.0, -3.0]
    assert list(out) == expected
    print(f"  ✓ {list(out)} (clamped from start=9 to 7)")

    # ---- case: DUS 2D ----
    print("case: dynamic_update_slice 2D — write [2,3] block into [4,6]")
    base2 = array.array("f", [float(i) for i in range(24)])
    upd2  = array.array("f", [-1.0] * 6)  # 2x3 of -1.0
    exe = compile_program(api, client, DUS_2D_MLIR)
    x_buf = make_buffer(api, client, base2, (4, 6))
    u_buf = make_buffer(api, client, upd2, (2, 3))
    r_buf = make_buffer(api, client, array.array("i", [1]), (), PJRT_Buffer_Type_S32)
    c_buf = make_buffer(api, client, array.array("i", [2]), (), PJRT_Buffer_Type_S32)
    out_buf = execute_one_output(api, exe, [x_buf, u_buf, r_buf, c_buf])
    out = buffer_to_array(api, out_buf, 24)
    expected = list(base2)
    # Overwrite rows 1..2, cols 2..4 with -1.0:
    for r in (1, 2):
        for c in (2, 3, 4):
            expected[r * 6 + c] = -1.0
    assert list(out) == expected
    print(f"  ✓ inner [2,3] block written; other 18 elements preserved")

    # ---- batch: additional math ops ----
    pos_host = array.array("f", [abs(x) + 0.1 for x in a_host])
    run_unary("sqrt", math.sqrt, atol=1e-6, src=pos_host)
    run_unary("sign", lambda x: (x > 0) - (x < 0))
    run_unary("floor", math.floor)
    run_unary("ceil", math.ceil)
    run_unary("sine", math.sin)
    run_unary("cosine", math.cos)
    run_unary("logistic", lambda x: 1.0 / (1.0 + math.exp(-x)), atol=1e-6)
    run_unary("cosh", math.cosh, atol=1e-5)
    run_unary("sinh", math.sinh, atol=1e-5)
    run_unary("exponential_minus_one", math.expm1, atol=1e-6)
    run_unary("log_plus_one", math.log1p, atol=1e-6, src=pos_host)
    run_unary("erf", math.erf, atol=1e-6)
    run_binary("atan2", math.atan2, atol=1e-6, a=a_host, b=b_host)
    run_binary("power", lambda x, y: x ** y,
               atol=1e-5,
               a=pos_host,
               b=array.array("f", [2.0] * 8))

    # ---- case: integer power/atan2 are typed compile errors (Batch E) ----
    # No typed integer kernel exists; the double path would silently lose
    # precision above 2^53 and invoke UB on the float→int store, so the
    # validator must fail loudly (DESIGN.md C3) instead of executing.
    print("case: stablehlo.power/atan2 on i32 — typed compile error expected")

    def binary_mlir_i32(op: str) -> bytes:
        return (
            b"module {\n"
            b"  func.func @main(%a: tensor<8xi32>, %b: tensor<8xi32>) -> tensor<8xi32> {\n"
            b"    %0 = \"stablehlo." + op.encode() + b"\"(%a, %b) : (tensor<8xi32>, tensor<8xi32>) -> tensor<8xi32>\n"
            b"    return %0 : tensor<8xi32>\n"
            b"  }\n"
            b"}\n"
        )

    def compile_expect_error(mlir_text: bytes, want_substr: str) -> None:
        program = PJRT_Program(
            struct_size=ctypes.sizeof(PJRT_Program),
            code=ctypes.c_char_p(mlir_text),
            code_size=len(mlir_text),
            format=ctypes.c_char_p(b"mlir"),
            format_size=len(b"mlir"),
        )
        args = PJRT_Client_Compile_Args(
            struct_size=ctypes.sizeof(PJRT_Client_Compile_Args),
            client=client,
            program=ctypes.pointer(program),
        )
        err = api.PJRT_Client_Compile(ctypes.byref(args))
        assert err, f"expected a compile error, got success for {want_substr!r}"

        class MessageArgs(ctypes.Structure):
            _fields_ = [
                ("struct_size", ctypes.c_size_t),
                ("extension_start", ctypes.c_void_p),
                ("error", ctypes.c_void_p),
                ("message", ctypes.c_char_p),
                ("message_size", ctypes.c_size_t),
            ]

        msg_args = MessageArgs(struct_size=ctypes.sizeof(MessageArgs), error=err)
        api.PJRT_Error_Message(ctypes.byref(msg_args))
        msg = msg_args.message.decode(errors="replace") if msg_args.message else ""
        assert want_substr in msg, f"error message {msg!r} missing {want_substr!r}"
        print(f"  ✓ typed error: {msg[:100]}")

    compile_expect_error(binary_mlir_i32("power"), "not supported")
    compile_expect_error(binary_mlir_i32("atan2"), "not supported")

    # ---- case: f64 dot_general is a typed compile error (Batch E follow-up) ----
    # No typed f64 kernel exists; execution would narrow through f32 and
    # silently lose precision (measured rel error ~2e-7 vs XLA CPU's exact
    # result). f64 elementwise ops are unaffected (double-routed natively).
    print("case: stablehlo.dot_general on f64 — typed compile error expected")
    DOT_F64_MLIR = (
        b"module {\n"
        b"  func.func @main(%a: tensor<4x4xf64>, %b: tensor<4x4xf64>) -> tensor<4x4xf64> {\n"
        b"    %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<4x4xf64>, tensor<4x4xf64>) -> tensor<4x4xf64>\n"
        b"    return %0 : tensor<4x4xf64>\n"
        b"  }\n"
        b"}\n"
    )
    compile_expect_error(DOT_F64_MLIR, "f64")
    # Positive control: the same op in f32 must still compile and run.
    DOT_F32_MLIR = DOT_F64_MLIR.replace(b"f64", b"f32")
    exe = compile_program(api, client, DOT_F32_MLIR)
    ma = array.array("f", [float(i) for i in range(16)])
    mb = array.array("f", [1.0] * 16)
    ma_buf = make_buffer(api, client, ma, (4, 4))
    mb_buf = make_buffer(api, client, mb, (4, 4))
    out_buf = execute_one_output(api, exe, [ma_buf, mb_buf])
    got = list(buffer_to_array(api, out_buf, 16))
    want = [sum(ma[r * 4 + k] * mb[k * 4 + c] for k in range(4))
            for r in range(4) for c in range(4)]
    assert approx_equal(got, want), f"f32 dot_general control mismatch: {got} vs {want}"
    print("  ✓ f32 dot_general control compiles and runs")

    # ---- case: embedding lookup gather ----
    print("case: gather — embedding lookup, emb[5,4] @ indices[3] -> [3,4]")
    V, D = 5, 4
    emb = array.array("f", [float(i) for i in range(V * D)])
    ix  = array.array("i", [2, 0, 4])
    expected = []
    for i in ix:
        expected.extend(emb[i * D:(i + 1) * D])
    exe = compile_program(api, client, GATHER_EMBEDDING_MLIR)
    e_buf  = make_buffer(api, client, emb, (V, D))
    ix_buf = make_buffer(api, client, ix, (3,), PJRT_Buffer_Type_S32)
    out_buf = execute_one_output(api, exe, [e_buf, ix_buf])
    out = buffer_to_array(api, out_buf, 3 * D)
    assert list(out) == expected, (
        f"gather mismatch: out={list(out)} expected={expected}"
    )
    print(f"  ✓ rows {list(ix)} extracted from embedding table")

    # ---- case: batched embedding lookup ----
    print("case: batched gather — emb[5,4] @ indices[2,3] -> [2,3,4]")
    ix2 = array.array("i", [1, 3, 0, 4, 2, 1])  # 2x3 row-major
    expected = []
    for i in ix2:
        expected.extend(emb[i * D:(i + 1) * D])
    exe = compile_program(api, client, GATHER_EMBEDDING_BATCHED_MLIR)
    e_buf  = make_buffer(api, client, emb, (V, D))
    ix_buf = make_buffer(api, client, ix2, (2, 3), PJRT_Buffer_Type_S32)
    out_buf = execute_one_output(api, exe, [e_buf, ix_buf])
    out = buffer_to_array(api, out_buf, 2 * 3 * D)
    assert list(out) == expected, (
        f"batched gather mismatch: out={list(out)} expected={expected}"
    )
    print(f"  ✓ {len(ix2)} embeddings looked up across the [2,3] batch")

    # ---- case: 1D ascending sort ----
    print("case: sort 1D ascending (LT)")
    src = array.array("f", [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0])
    expected = sorted(src)
    exe = compile_program(api, client, SORT_1D_ASC_MLIR)
    in_buf = make_buffer(api, client, src, (8,))
    out_buf = execute_one_output(api, exe, [in_buf])
    out = buffer_to_array(api, out_buf, 8)
    assert list(out) == expected, (
        f"sort asc mismatch: out={list(out)} expected={expected}"
    )
    print(f"  ✓ {list(out)}")

    # ---- case: 1D descending sort ----
    print("case: sort 1D descending (GT)")
    expected = sorted(src, reverse=True)
    exe = compile_program(api, client, SORT_1D_DESC_MLIR)
    in_buf = make_buffer(api, client, src, (8,))
    out_buf = execute_one_output(api, exe, [in_buf])
    out = buffer_to_array(api, out_buf, 8)
    assert list(out) == expected, (
        f"sort desc mismatch: out={list(out)} expected={expected}"
    )
    print(f"  ✓ {list(out)}")

    # ---- case: 2D sort each row (axis=1) ----
    print("case: sort each row of f32[3,4] (axis=1, ascending)")
    src = array.array("f", [
        4.0, 1.0, 3.0, 2.0,
        9.0, 7.0, 8.0, 6.0,
        0.5, 0.1, 0.3, 0.2,
    ])
    expected = []
    for r in range(3):
        expected.extend(sorted(src[r * 4:(r + 1) * 4]))
    exe = compile_program(api, client, SORT_2D_AXIS1_MLIR)
    in_buf = make_buffer(api, client, src, (3, 4))
    out_buf = execute_one_output(api, exe, [in_buf])
    out = buffer_to_array(api, out_buf, 12)
    assert list(out) == expected, (
        f"sort 2D axis=1 mismatch: out={list(out)} expected={expected}"
    )
    print(f"  ✓ each row sorted independently")

    # ---- case: while countdown ----
    print("case: while — countdown from 5 to 0")
    exe = compile_program(api, client, WHILE_COUNTDOWN_MLIR)
    init_buf = make_buffer(api, client, array.array("f", [5.0]), ())
    out_buf = execute_one_output(api, exe, [init_buf])
    out = buffer_to_array(api, out_buf, 1)
    assert list(out) == [0.0], f"countdown should reach 0, got {list(out)}"
    print(f"  ✓ {list(out)}")

    # ---- case: while with two-state loop — triangular sum ----
    print("case: while — triangular sum 1+2+...+n via 2-state loop, n=5")
    exe = compile_program(api, client, WHILE_TRIANGLE_SUM_MLIR)
    n_buf = make_buffer(api, client, array.array("f", [5.0]), ())
    out_buf = execute_one_output(api, exe, [n_buf])
    out = buffer_to_array(api, out_buf, 1)
    # 5 + 4 + 3 + 2 + 1 = 15
    assert list(out) == [15.0], f"triangle sum expected 15, got {list(out)}"
    print(f"  ✓ {list(out)} = 5+4+3+2+1")

    # ---- integration: causal-masked self-attention ----
    print("integration: causal-masked self-attention over T=4, d=3")
    T, d = 4, 3
    rngC = random.Random(99)
    q_host = [rngC.uniform(-1, 1) for _ in range(T * d)]
    k_host = [rngC.uniform(-1, 1) for _ in range(T * d)]
    v_host = [rngC.uniform(-1, 1) for _ in range(T * d)]
    def py_causal_attn(q, k, v, T, d):
        logits = [[sum(q[i * d + l] * k[j * d + l] for l in range(d))
                   for j in range(T)] for i in range(T)]
        weights = []
        for i in range(T):
            row = [logits[i][j] if j <= i else -3.4e38 for j in range(T)]
            m = max(row)
            es = [math.exp(v - m) for v in row]
            s = sum(es)
            weights.append([e / s for e in es])
        out = [0.0] * (T * d)
        for i in range(T):
            for c in range(d):
                out[i * d + c] = sum(weights[i][j] * v[j * d + c] for j in range(T))
        return out
    expected = py_causal_attn(q_host, k_host, v_host, T, d)
    exe = compile_program(api, client, CAUSAL_ATTN_MLIR)
    q_buf = make_buffer(api, client, array.array("f", q_host), (T, d))
    k_buf = make_buffer(api, client, array.array("f", k_host), (T, d))
    v_buf = make_buffer(api, client, array.array("f", v_host), (T, d))
    out_buf = execute_one_output(api, exe, [q_buf, k_buf, v_buf])
    out = buffer_to_array(api, out_buf, T * d)
    assert approx_equal(list(out), expected, atol=1e-5), (
        f"causal attn mismatch:\n  out      ={list(out)}\n  expected ={expected}"
    )
    print(f"  ✓ {T * d} outputs match reference; mask built via iota+compare+select")

    # ---- case: scatter replacement (index_update) ----
    print("case: scatter (replace) — base[5,4] at indices[3] with updates[3,4]")
    V, D = 5, 4
    base = array.array("f", [float(i) for i in range(V * D)])
    ix   = array.array("i", [2, 0, 4])
    up   = array.array("f", [-1.0 - i for i in range(3 * D)])
    expected = list(base)
    for t, row in enumerate(ix):
        for c in range(D):
            expected[row * D + c] = up[t * D + c]
    exe = compile_program(api, client, SCATTER_REPLACE_MLIR)
    b_buf = make_buffer(api, client, base, (V, D))
    i_buf = make_buffer(api, client, ix, (3,), PJRT_Buffer_Type_S32)
    u_buf = make_buffer(api, client, up, (3, D))
    out_buf = execute_one_output(api, exe, [b_buf, i_buf, u_buf])
    out = buffer_to_array(api, out_buf, V * D)
    assert list(out) == expected, (
        f"scatter replace mismatch:\n  out      ={list(out)}\n  expected ={expected}"
    )
    print(f"  ✓ rows {list(ix)} overwritten; rest preserved")

    # ---- case: scatter accumulate (index_add) ----
    print("case: scatter (add) — base[5,4] += updates[3,4] at indices[3]")
    expected = list(base)
    for t, row in enumerate(ix):
        for c in range(D):
            expected[row * D + c] += up[t * D + c]
    exe = compile_program(api, client, SCATTER_ADD_MLIR)
    b_buf = make_buffer(api, client, base, (V, D))
    i_buf = make_buffer(api, client, ix, (3,), PJRT_Buffer_Type_S32)
    u_buf = make_buffer(api, client, up, (3, D))
    out_buf = execute_one_output(api, exe, [b_buf, i_buf, u_buf])
    out = buffer_to_array(api, out_buf, V * D)
    assert list(out) == expected, (
        f"scatter add mismatch:\n  out      ={list(out)}\n  expected ={expected}"
    )
    print(f"  ✓ updates accumulated at rows {list(ix)}; rest preserved")

    # ---- case: PRED and/or/xor/not ----
    print("case: stablehlo.{and,or,xor,not} over PRED[8]")
    a_pred = array.array("B", [1, 0, 1, 0, 1, 1, 0, 0])
    b_pred = array.array("B", [1, 1, 0, 0, 0, 1, 1, 0])

    def run_pred_binary(mlir, py_op, name):
        expected = [1 if py_op(bool(x), bool(y)) else 0
                    for x, y in zip(a_pred, b_pred)]
        exe = compile_program(api, client, mlir)
        a_buf = make_buffer(api, client, a_pred, (8,), PJRT_Buffer_Type_PRED)
        b_buf = make_buffer(api, client, b_pred, (8,), PJRT_Buffer_Type_PRED)
        out_buf = execute_one_output(api, exe, [a_buf, b_buf])
        out = buffer_to_pred_array(api, out_buf, 8)
        assert list(out) == expected, (
            f"{name} mismatch: out={list(out)} expected={expected}"
        )
        print(f"    {name}: ✓ {list(out)}")

    run_pred_binary(PRED_AND_MLIR, lambda x, y: x and y, "and")
    run_pred_binary(PRED_OR_MLIR,  lambda x, y: x or y,  "or")
    run_pred_binary(PRED_XOR_MLIR, lambda x, y: x != y,  "xor")

    expected = [0 if x else 1 for x in a_pred]
    exe = compile_program(api, client, PRED_NOT_MLIR)
    in_buf = make_buffer(api, client, a_pred, (8,), PJRT_Buffer_Type_PRED)
    out_buf = execute_one_output(api, exe, [in_buf])
    out = buffer_to_pred_array(api, out_buf, 8)
    assert list(out) == expected
    print(f"    not: ✓ {list(out)}")

    # ---- case: is_finite ----
    print("case: stablehlo.is_finite — true except for NaN/+Inf/-Inf")
    inf = float("inf")
    nan = float("nan")
    src = array.array("f", [0.0, 1.5, -3.14, inf, -inf, nan, 1e30, -0.0])
    expected = [1 if math.isfinite(v) else 0 for v in src]
    exe = compile_program(api, client, IS_FINITE_MLIR)
    in_buf = make_buffer(api, client, src, (8,))
    out_buf = execute_one_output(api, exe, [in_buf])
    out = buffer_to_pred_array(api, out_buf, 8)
    assert list(out) == expected, (
        f"is_finite mismatch: out={list(out)} expected={expected}"
    )
    print(f"  ✓ {list(out)}")

    # ---- case: bitcast_convert f32 <-> i32 ----
    print("case: bitcast_convert f32 <-> i32 (same shape, same bytes)")
    src = array.array("f", [1.0, -2.0, 1.5, 0.0])
    # f32 -> i32: reinterpret bytes.
    exe = compile_program(api, client, BITCAST_F32_TO_I32_MLIR)
    in_buf = make_buffer(api, client, src, (4,))
    out_buf = execute_one_output(api, exe, [in_buf])
    i32_out = buffer_to_int32_array(api, out_buf, 4)
    # Reference: pack each f32 to bytes, unpack as i32.
    import struct as _s
    expected_bits = [_s.unpack("<i", _s.pack("<f", v))[0] for v in src]
    assert list(i32_out) == expected_bits, (
        f"bitcast f32->i32 mismatch: out={list(i32_out)} expected={expected_bits}"
    )
    print(f"    f32→i32: ✓ {list(i32_out)}")
    # i32 -> f32: inverse.
    i32_in = array.array("i", expected_bits)
    exe = compile_program(api, client, BITCAST_I32_TO_F32_MLIR)
    in_buf = make_buffer(api, client, i32_in, (4,), PJRT_Buffer_Type_S32)
    out_buf = execute_one_output(api, exe, [in_buf])
    f_back = buffer_to_array(api, out_buf, 4)
    assert list(f_back) == list(src), (
        f"bitcast i32->f32 mismatch: out={list(f_back)} expected={list(src)}"
    )
    print(f"    i32→f32: ✓ {list(f_back)}")

    # ---- case: 1D reverse ----
    print("case: stablehlo.reverse — 1D")
    src = array.array("f", [1.0, 2.0, 3.0, 4.0, 5.0])
    exe = compile_program(api, client, REVERSE_1D_MLIR)
    in_buf = make_buffer(api, client, src, (5,))
    out_buf = execute_one_output(api, exe, [in_buf])
    out = buffer_to_array(api, out_buf, 5)
    assert list(out) == [5.0, 4.0, 3.0, 2.0, 1.0]
    print(f"  ✓ {list(out)}")

    # ---- case: 2D reverse along axis 1 ----
    print("case: stablehlo.reverse — 2D axis 1")
    src = array.array("f", [
        1.0, 2.0, 3.0, 4.0,
        5.0, 6.0, 7.0, 8.0,
        9.0, 10., 11., 12.,
    ])
    exe = compile_program(api, client, REVERSE_2D_MLIR)
    in_buf = make_buffer(api, client, src, (3, 4))
    out_buf = execute_one_output(api, exe, [in_buf])
    out = buffer_to_array(api, out_buf, 12)
    expected = []
    for r in range(3):
        expected.extend(reversed(src[r * 4:(r + 1) * 4]))
    assert list(out) == expected
    print(f"  ✓ each row reversed")

    # ---- case: stablehlo.case branch selection ----
    print("case: stablehlo.case — idx selects add (0) or sub (1)")
    xv = array.array("f", [1.0, 2.0, 3.0, 4.0])
    yv = array.array("f", [10.0, 20.0, 30.0, 40.0])
    exe = compile_program(api, client, CASE_ADD_OR_SUB_MLIR)
    x_buf = make_buffer(api, client, xv, (4,))
    y_buf = make_buffer(api, client, yv, (4,))
    # idx=0 -> add
    i_buf = make_buffer(api, client, array.array("i", [0]), (), PJRT_Buffer_Type_S32)
    out_buf = execute_one_output(api, exe, [x_buf, y_buf, i_buf])
    out = buffer_to_array(api, out_buf, 4)
    assert list(out) == [11.0, 22.0, 33.0, 44.0], (
        f"case idx=0 should be add, got {list(out)}"
    )
    print(f"    idx=0 (add): ✓ {list(out)}")
    # idx=1 -> sub
    x_buf = make_buffer(api, client, xv, (4,))
    y_buf = make_buffer(api, client, yv, (4,))
    i_buf = make_buffer(api, client, array.array("i", [1]), (), PJRT_Buffer_Type_S32)
    out_buf = execute_one_output(api, exe, [x_buf, y_buf, i_buf])
    out = buffer_to_array(api, out_buf, 4)
    assert list(out) == [-9.0, -18.0, -27.0, -36.0], (
        f"case idx=1 should be sub, got {list(out)}"
    )
    print(f"    idx=1 (sub): ✓ {list(out)}")
    # idx=99 out-of-range -> clamps to last branch (sub)
    x_buf = make_buffer(api, client, xv, (4,))
    y_buf = make_buffer(api, client, yv, (4,))
    i_buf = make_buffer(api, client, array.array("i", [99]), (), PJRT_Buffer_Type_S32)
    out_buf = execute_one_output(api, exe, [x_buf, y_buf, i_buf])
    out = buffer_to_array(api, out_buf, 4)
    assert list(out) == [-9.0, -18.0, -27.0, -36.0], (
        f"case idx=99 should clamp to last (sub), got {list(out)}"
    )
    print(f"    idx=99 (clamps to sub): ✓ {list(out)}")

    # ---- case: 2x2 max-pool ----
    print("case: max-pool 2x2 stride 2 over NHWC [1,4,4,1] -> [1,2,2,1]")
    # 4x4 input where each 2x2 block has a known max.
    src = array.array("f", [
        1.0, 2.0, 5.0, 6.0,
        3.0, 4.0, 7.0, 8.0,
        9.0, 10., 13., 14.,
        11., 12., 15., 16.,
    ])
    exe = compile_program(api, client, MAX_POOL_2X2_MLIR)
    in_buf = make_buffer(api, client, src, (1, 4, 4, 1))
    out_buf = execute_one_output(api, exe, [in_buf])
    out = buffer_to_array(api, out_buf, 4)
    # Maxes of each 2x2 block: 4, 8, 12, 16
    assert list(out) == [4.0, 8.0, 12.0, 16.0], (
        f"max-pool 2x2 mismatch: out={list(out)} expected=[4,8,12,16]"
    )
    print(f"  ✓ {list(out)}")

    # ---- case: sum-pool 2x2 stride 1 (overlapping) ----
    print("case: sum-pool 2x2 stride 1 over NHWC [1,3,3,1] -> [1,2,2,1]")
    src = array.array("f", [
        1.0, 2.0, 3.0,
        4.0, 5.0, 6.0,
        7.0, 8.0, 9.0,
    ])
    exe = compile_program(api, client, SUM_POOL_OVERLAP_MLIR)
    in_buf = make_buffer(api, client, src, (1, 3, 3, 1))
    out_buf = execute_one_output(api, exe, [in_buf])
    out = buffer_to_array(api, out_buf, 4)
    # Sums of 2x2 windows in row-major:
    # [[1+2+4+5, 2+3+5+6], [4+5+7+8, 5+6+8+9]] = [[12,16],[24,28]]
    assert list(out) == [12.0, 16.0, 24.0, 28.0], (
        f"sum-pool mismatch: out={list(out)}"
    )
    print(f"  ✓ {list(out)}")

    # ---- case: 2D convolution NHWC + HWIO ----
    print("case: convolution NHWC [1,4,4,2] @ HWIO [3,3,2,3] -> [1,2,2,3]")
    rngK = random.Random(13)
    Nh, H, W, Ci = 1, 4, 4, 2
    Hk, Wk, Co = 3, 3, 3
    x_host = [rngK.uniform(-1, 1) for _ in range(Nh * H * W * Ci)]
    k_host = [rngK.uniform(-1, 1) for _ in range(Hk * Wk * Ci * Co)]

    def py_conv2d(x, k, Nh, H, W, Ci, Hk, Wk, Co):
        # input [N,H,W,Ci] row-major, kernel [Hk,Wk,Ci,Co], stride 1, no pad
        Hout, Wout = H - Hk + 1, W - Wk + 1
        out = [0.0] * (Nh * Hout * Wout * Co)
        for n in range(Nh):
            for h in range(Hout):
                for w in range(Wout):
                    for co in range(Co):
                        s = 0.0
                        for hk in range(Hk):
                            for wk in range(Wk):
                                for ci in range(Ci):
                                    xi = ((n * H + h + hk) * W + w + wk) * Ci + ci
                                    ki = ((hk * Wk + wk) * Ci + ci) * Co + co
                                    s += x[xi] * k[ki]
                        out[((n * Hout + h) * Wout + w) * Co + co] = s
        return out

    expected = py_conv2d(x_host, k_host, Nh, H, W, Ci, Hk, Wk, Co)
    exe = compile_program(api, client, CONV_2D_NHWC_MLIR)
    x_buf = make_buffer(api, client, array.array("f", x_host),
                        (Nh, H, W, Ci))
    k_buf = make_buffer(api, client, array.array("f", k_host),
                        (Hk, Wk, Ci, Co))
    out_buf = execute_one_output(api, exe, [x_buf, k_buf])
    out = buffer_to_array(api, out_buf, Nh * 2 * 2 * Co)
    assert approx_equal(list(out), expected, atol=1e-5), (
        f"conv2d mismatch:\n  out      ={list(out)}\n  expected ={expected}"
    )
    print(f"  ✓ {len(expected)} outputs match reference 2D convolution")

    # ---- variadic-result case ----
    print("case: stablehlo.case — variadic results (each branch returns 2)")
    exe = compile_program(api, client, CASE_VARIADIC_MLIR)
    # Branch 0: (x+y, x*y). Branch 1: (-x, -y).
    x_buf = make_buffer(api, client, xv, (4,))
    y_buf = make_buffer(api, client, yv, (4,))
    i_buf = make_buffer(api, client, array.array("i", [0]), (), PJRT_Buffer_Type_S32)
    out_ptrs = execute_outputs(api, exe, [x_buf, y_buf, i_buf], 2)
    out0 = list(buffer_to_array(api, out_ptrs[0], 4))
    out1 = list(buffer_to_array(api, out_ptrs[1], 4))
    assert out0 == [11.0, 22.0, 33.0, 44.0], f"branch 0 result 0: {out0}"
    assert out1 == [10.0, 40.0, 90.0, 160.0], f"branch 0 result 1: {out1}"
    print(f"    idx=0: ✓ (sum={out0}, product={out1})")

    x_buf = make_buffer(api, client, xv, (4,))
    y_buf = make_buffer(api, client, yv, (4,))
    i_buf = make_buffer(api, client, array.array("i", [1]), (), PJRT_Buffer_Type_S32)
    out_ptrs = execute_outputs(api, exe, [x_buf, y_buf, i_buf], 2)
    out0 = list(buffer_to_array(api, out_ptrs[0], 4))
    out1 = list(buffer_to_array(api, out_ptrs[1], 4))
    assert out0 == [-1.0, -2.0, -3.0, -4.0], f"branch 1 result 0: {out0}"
    assert out1 == [-10.0, -20.0, -30.0, -40.0], f"branch 1 result 1: {out1}"
    print(f"    idx=1: ✓ (-x={out0}, -y={out1})")

    # 3-branch case
    print("case: stablehlo.case — 3 branches (add/mul/sub) selected by idx")
    exe = compile_program(api, client, CASE_THREE_BRANCH_MLIR)
    for idx_val, expected_op in [(0, "add"), (1, "mul"), (2, "sub")]:
        x_buf = make_buffer(api, client, xv, (4,))
        y_buf = make_buffer(api, client, yv, (4,))
        i_buf = make_buffer(api, client, array.array("i", [idx_val]), (),
                            PJRT_Buffer_Type_S32)
        out_buf = execute_one_output(api, exe, [x_buf, y_buf, i_buf])
        out = buffer_to_array(api, out_buf, 4)
        py_op = {"add": lambda a, b: a + b,
                 "mul": lambda a, b: a * b,
                 "sub": lambda a, b: a - b}[expected_op]
        expected = [py_op(a, b) for a, b in zip(xv, yv)]
        assert list(out) == expected, (
            f"3-branch case idx={idx_val} expected {expected_op}, got {list(out)}"
        )
        print(f"    idx={idx_val} ({expected_op}): ✓ {list(out)}")

    # ---- variadic reduce: identity / swapped / add bodies (N=2) ----
    # Regression (P1-1): the executor replaced state[k] in the same loop
    # that read the body outputs, so a body whose outputs alias the state
    # buffers (identity returns its accumulator args; swapped returns the
    # other slot) read freed memory — a use-after-free. The while path
    # already used the two-phase copy-then-swap; reduce now does too.
    print("case: variadic stablehlo.reduce — identity/swapped/add bodies")
    rv_x = array.array("f", [1, 2, 3, 4, 5, 6])
    rv_y = array.array("f", [10, 20, 30, 40, 50, 60])

    def run_variadic_reduce(mlir, expected0, expected1, label):
        exe = compile_program(api, client, mlir)
        x_buf = make_buffer(api, client, rv_x, (2, 3))
        y_buf = make_buffer(api, client, rv_y, (2, 3))
        ix_buf = make_buffer(api, client, array.array("f", [100.0]), ())
        iy_buf = make_buffer(api, client, array.array("f", [1000.0]), ())
        outs = execute_outputs(api, exe, [x_buf, y_buf, ix_buf, iy_buf], 2)
        out0 = buffer_to_array(api, outs[0], 2)
        out1 = buffer_to_array(api, outs[1], 2)
        assert list(out0) == expected0, (
            f"{label} out0: got {list(out0)} expected {expected0}"
        )
        assert list(out1) == expected1, (
            f"{label} out1: got {list(out1)} expected {expected1}"
        )
        print(f"  ✓ {label}: out0={list(out0)} out1={list(out1)}")

    # Identity body: returns the accumulator args unchanged, so every
    # output position keeps the init values.
    run_variadic_reduce(REDUCE_VARIADIC_IDENTITY_MLIR,
                        [100.0, 100.0], [1000.0, 1000.0], "identity body")
    # Swapped body: returns (acc1, acc0); 3 reduce steps (odd) leave the
    # accumulators swapped. Cross-slot aliasing: output 1 reads the slot
    # output 0's iteration already replaced.
    run_variadic_reduce(REDUCE_VARIADIC_SWAPPED_MLIR,
                        [1000.0, 1000.0], [100.0, 100.0], "swapped body")
    # Add body: out0 = init0 + row sums of x, out1 = init1 + row sums of y.
    run_variadic_reduce(REDUCE_VARIADIC_ADD_MLIR,
                        [106.0, 115.0], [1060.0, 1150.0], "add body")

    # ==== Tier 3: regression tests for audit fixes ====

    # ---- Tier 1.1: empty tensor sort (must not crash) ----
    print("case: empty tensor sort (0 elements)")
    exe = compile_program(api, client, EMPTY_SORT_MLIR)
    in_buf = make_buffer(api, client, array.array("f", []), (0,))
    out_buf = execute_one_output(api, exe, [in_buf])
    print("  ✓ empty sort did not crash")

    # ---- Tier 1.1: empty reduce (zero-length reduced axis) ----
    print("case: empty reduce (shape [2,0], reduce axis 1)")
    exe = compile_program(api, client, EMPTY_REDUCE_MLIR)
    x_buf = make_buffer(api, client, array.array("f", []), (2, 0))
    init_buf = make_buffer(api, client, array.array("f", [42.0]), ())
    out_buf = execute_one_output(api, exe, [x_buf, init_buf])
    out = buffer_to_array(api, out_buf, 2)
    assert list(out) == [42.0, 42.0], (
        f"empty reduce mismatch: got {list(out)} want [42.0, 42.0]"
    )
    print(f"  ✓ {list(out)}")

    # ---- Tier 1.5: round_nearest_even negative ties and negative zero ----
    print("case: round_nearest_even negative ties")
    rne_in = array.array("f", [-0.5, -1.5, -2.5, -0.1, 0.5, 1.5])
    exe = compile_program(api, client, RNE_NEG_MLIR)
    in_buf = make_buffer(api, client, rne_in, (6,))
    out_buf = execute_one_output(api, exe, [in_buf])
    out = buffer_to_array(api, out_buf, 6)
    # -0.5 → -0.0, -1.5 → -2.0, -2.5 → -2.0, -0.1 → -0.0, 0.5 → 0.0, 1.5 → 2.0
    import struct as _struct
    rne_want = [-0.0, -2.0, -2.0, -0.0, 0.0, 2.0]
    for i, (g, w) in enumerate(zip(out, rne_want)):
        gb = _struct.pack("f", g)
        wb = _struct.pack("f", w)
        assert gb == wb, (
            f"rne[{i}]: got {g!r} ({gb.hex()}) want {w!r} ({wb.hex()})"
        )
    print(f"  ✓ {list(out)}")

    # ---- Tier 1.7: sort with reversed comparator operands ----
    print("case: sort with reversed comparator (LT %b, %a = descending)")
    sort_in = array.array("f", [3.0, 1.0, 4.0, 1.0, 5.0])
    exe = compile_program(api, client, SORT_REVERSED_MLIR)
    in_buf = make_buffer(api, client, sort_in, (5,))
    out_buf = execute_one_output(api, exe, [in_buf])
    out = buffer_to_array(api, out_buf, 5)
    expected = [5.0, 4.0, 3.0, 1.0, 1.0]
    assert list(out) == expected, (
        f"sort reversed mismatch: got {list(out)} want {expected}"
    )
    print(f"  ✓ {list(out)}")

    # ---- Tier 2: maximum NaN propagation and signed zero ----
    print("case: maximum NaN propagation and signed zero")
    nan = float("nan")
    mm_a = array.array("f", [nan, 1.0, -0.0, 2.0])
    mm_b = array.array("f", [1.0, nan, 0.0, -0.0])
    exe = compile_program(api, client, MAXIMUM_MLIR)
    a_buf = make_buffer(api, client, mm_a, (4,))
    b_buf = make_buffer(api, client, mm_b, (4,))
    out_buf = execute_one_output(api, exe, [a_buf, b_buf])
    out = buffer_to_array(api, out_buf, 4)
    # max(NaN,1)=NaN, max(1,NaN)=NaN, max(-0,+0)=+0, max(2,-0)=2
    for i, (g, w) in enumerate(zip(out, [nan, nan, 0.0, 2.0])):
        if math.isnan(w):
            assert math.isnan(g), f"maximum[{i}]: got {g!r} want NaN"
        else:
            gb = _struct.pack("f", g)
            wb = _struct.pack("f", w)
            assert gb == wb, f"maximum[{i}]: got {g!r} want {w!r}"
    print(f"  ✓ {list(out)}")

    # ---- Tier 2: minimum NaN propagation and signed zero ----
    print("case: minimum NaN propagation and signed zero")
    exe = compile_program(api, client, MINIMUM_MLIR)
    a_buf = make_buffer(api, client, mm_a, (4,))
    b_buf = make_buffer(api, client, mm_b, (4,))
    out_buf = execute_one_output(api, exe, [a_buf, b_buf])
    out = buffer_to_array(api, out_buf, 4)
    # min(NaN,1)=NaN, min(1,NaN)=NaN, min(-0,+0)=-0, min(2,-0)=-0
    for i, (g, w) in enumerate(zip(out, [nan, nan, -0.0, -0.0])):
        if math.isnan(w):
            assert math.isnan(g), f"minimum[{i}]: got {g!r} want NaN"
        else:
            gb = _struct.pack("f", g)
            wb = _struct.pack("f", w)
            assert gb == wb, f"minimum[{i}]: got {g!r} want {w!r}"
    print(f"  ✓ {list(out)}")

    # ---- Tier 2: sign NaN and negative zero ----
    print("case: sign NaN and negative zero preservation")
    sign_in = array.array("f", [nan, -0.0, 0.0, 3.0, -7.0])
    exe = compile_program(api, client, SIGN_MLIR)
    in_buf = make_buffer(api, client, sign_in, (5,))
    out_buf = execute_one_output(api, exe, [in_buf])
    out = buffer_to_array(api, out_buf, 5)
    # sign(NaN)=NaN, sign(-0)=-0, sign(+0)=+0, sign(3)=1, sign(-7)=-1
    for i, (g, w) in enumerate(zip(out, [nan, -0.0, 0.0, 1.0, -1.0])):
        if math.isnan(w):
            assert math.isnan(g), f"sign[{i}]: got {g!r} want NaN"
        else:
            gb = _struct.pack("f", g)
            wb = _struct.pack("f", w)
            assert gb == wb, f"sign[{i}]: got {g!r} ({gb.hex()}) want {w!r} ({wb.hex()})"
    print(f"  ✓ {list(out)}")

    print("OK")
    return 0


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    default = os.path.join(here, "..", "build", "lib", "PJRT",
                           "libPJRTCerebrasStableHLO.dylib")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else default))
