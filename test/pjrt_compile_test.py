#!/usr/bin/env python3
"""S1a/b — verify Compile really parses MLIR and loud-fails per DESIGN.md C3.

Three cases:
  1. Identity MLIR compiles cleanly.
  2. `stablehlo.add` body loud-fails UNIMPLEMENTED, naming the offending op.
  3. Garbage MLIR loud-fails INVALID_ARGUMENT with a parse diagnostic.

JAX-free; ctypes against the dylib.
"""
from __future__ import annotations
import ctypes
import os
import sys

# ---- minimal struct subset --------------------------------------------------

PJRT_Error_Code_OK = 0
PJRT_Error_Code_INVALID_ARGUMENT = 3
PJRT_Error_Code_UNIMPLEMENTED = 12


class PJRT_Api_Version(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("major_version", ctypes.c_int),
        ("minor_version", ctypes.c_int),
    ]


ApiFn = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)


class PJRT_Api(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("pjrt_api_version", PJRT_Api_Version),
        ("PJRT_Error_Destroy", ApiFn),
        ("PJRT_Error_Message", ApiFn),
        ("PJRT_Error_GetCode", ApiFn),
        ("PJRT_Plugin_Initialize", ApiFn),
        ("PJRT_Plugin_Attributes", ApiFn),
        ("PJRT_Event_Destroy", ApiFn),
        ("PJRT_Event_IsReady", ApiFn),
        ("PJRT_Event_Error", ApiFn),
        ("PJRT_Event_Await", ApiFn),
        ("PJRT_Event_OnReady", ApiFn),
        ("PJRT_Client_Create", ApiFn),
        ("PJRT_Client_Destroy", ApiFn),
        ("PJRT_Client_PlatformName", ApiFn),
        ("PJRT_Client_ProcessIndex", ApiFn),
        ("PJRT_Client_PlatformVersion", ApiFn),
        ("PJRT_Client_Devices", ApiFn),
        ("PJRT_Client_AddressableDevices", ApiFn),
        ("PJRT_Client_LookupDevice", ApiFn),
        ("PJRT_Client_LookupAddressableDevice", ApiFn),
        ("PJRT_Client_AddressableMemories", ApiFn),
        ("PJRT_Client_Compile", ApiFn),
    ]


class PJRT_Program(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("code", ctypes.c_char_p),
        ("code_size", ctypes.c_size_t),
        ("format", ctypes.c_char_p),
        ("format_size", ctypes.c_size_t),
    ]


class PJRT_Client_Create_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("create_options", ctypes.c_void_p),
        ("num_options", ctypes.c_size_t),
        ("kv_get_callback", ctypes.c_void_p),
        ("kv_get_user_arg", ctypes.c_void_p),
        ("kv_put_callback", ctypes.c_void_p),
        ("kv_put_user_arg", ctypes.c_void_p),
        ("client", ctypes.c_void_p),
        ("kv_try_get_callback", ctypes.c_void_p),
        ("kv_try_get_user_arg", ctypes.c_void_p),
    ]


class PJRT_Client_Compile_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("client", ctypes.c_void_p),
        ("program", ctypes.POINTER(PJRT_Program)),
        ("compile_options", ctypes.c_char_p),
        ("compile_options_size", ctypes.c_size_t),
        ("executable", ctypes.c_void_p),
    ]


class MessageArgs(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("error", ctypes.c_void_p),
        ("message", ctypes.c_char_p),
        ("message_size", ctypes.c_size_t),
    ]


class GetCodeArgs(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("error", ctypes.c_void_p),
        ("code", ctypes.c_int),
    ]


# ---- helpers ----------------------------------------------------------------


def get_error(api, err):
    """Return (code, message) for a PJRT_Error*, or (None, None) if no error."""
    if not err:
        return None, None
    msg_args = MessageArgs(struct_size=ctypes.sizeof(MessageArgs), error=err)
    api.PJRT_Error_Message(ctypes.byref(msg_args))
    code_args = GetCodeArgs(struct_size=ctypes.sizeof(GetCodeArgs), error=err)
    api.PJRT_Error_GetCode(ctypes.byref(code_args))
    return code_args.code, (msg_args.message.decode() if msg_args.message else "")


def compile(api, client, code: bytes, fmt: bytes = b"mlir"):
    """Call Compile and return (PJRT_Error_Code or None, message)."""
    program = PJRT_Program(
        struct_size=ctypes.sizeof(PJRT_Program),
        code=ctypes.c_char_p(code),
        code_size=len(code),
        format=ctypes.c_char_p(fmt),
        format_size=len(fmt),
    )
    args = PJRT_Client_Compile_Args(
        struct_size=ctypes.sizeof(PJRT_Client_Compile_Args),
        client=client,
        program=ctypes.pointer(program),
    )
    err = api.PJRT_Client_Compile(ctypes.byref(args))
    return get_error(api, err)


# ---- the cases --------------------------------------------------------------


IDENTITY_MLIR = b"""\
module {
  func.func @main(%arg0: tensor<3x4xf32>) -> tensor<3x4xf32> {
    return %arg0 : tensor<3x4xf32>
  }
}
"""

# S1c recognizes stablehlo.add — now a positive case.
STABLEHLO_ADD_MLIR = b"""\
module {
  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %0 = "stablehlo.add"(%a, %b) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
"""

# Still unsupported — loud-fail. cbrt is unary, no attributes; picked
# because it isn't on the host allow-list and likely never will be.
STABLEHLO_CBRT_MLIR = b"""\
module {
  func.func @main(%a: tensor<4xf32>) -> tensor<4xf32> {
    %0 = "stablehlo.cbrt"(%a) : (tensor<4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
"""

# Garbage — should loud-fail at parse time.
GARBAGE_MLIR = b"this is not valid MLIR at all"


def main(plugin_path: str) -> int:
    print(f"loading {plugin_path}")
    lib = ctypes.CDLL(plugin_path)
    lib.GetPjrtApi.restype = ctypes.POINTER(PJRT_Api)
    api = lib.GetPjrtApi().contents

    create_args = PJRT_Client_Create_Args(
        struct_size=ctypes.sizeof(PJRT_Client_Create_Args)
    )
    err = api.PJRT_Client_Create(ctypes.byref(create_args))
    code, msg = get_error(api, err)
    if code is not None:
        raise RuntimeError(f"Client_Create failed: {msg}")
    client = create_args.client

    # ---- case 1: identity ----
    print("case 1: identity MLIR")
    code, msg = compile(api, client, IDENTITY_MLIR)
    assert code is None, f"identity should compile cleanly, got {code}: {msg}"
    print("  ✓ compiled OK")

    # ---- case 2: stablehlo.add (S1c: positive case now) ----
    print("case 2: stablehlo.add (S1c: should compile)")
    code, msg = compile(api, client, STABLEHLO_ADD_MLIR)
    assert code is None, (
        f"stablehlo.add should compile in S1c, got {code}: {msg}"
    )
    print("  ✓ compiled OK")

    # ---- case 2b: stablehlo.cbrt (still unsupported) ----
    print("case 2b: stablehlo.cbrt (expected loud-fail)")
    code, msg = compile(api, client, STABLEHLO_CBRT_MLIR)
    assert code == PJRT_Error_Code_UNIMPLEMENTED, (
        f"expected UNIMPLEMENTED, got code={code}, msg={msg!r}"
    )
    assert "stablehlo.cbrt" in msg
    assert "S1c" in msg, f"error should reference S1c phase: {msg!r}"
    print(f"  ✓ loud-fail UNIMPLEMENTED with location:")
    for line in msg.splitlines():
        print(f"    {line}")

    # ---- case 3: garbage MLIR ----
    print("case 3: garbage input (expected parse failure)")
    code, msg = compile(api, client, GARBAGE_MLIR)
    assert code == PJRT_Error_Code_INVALID_ARGUMENT, (
        f"expected INVALID_ARGUMENT, got code={code}, msg={msg!r}"
    )
    assert "parse" in msg.lower() or "fail" in msg.lower(), msg
    print(f"  ✓ INVALID_ARGUMENT (parse failure)")

    # ---- case 4: wrong format ----
    print("case 4: format='hlo' (expected loud-fail)")
    code, msg = compile(api, client, b"<placeholder hlo>", fmt=b"hlo")
    assert code == PJRT_Error_Code_UNIMPLEMENTED, (
        f"expected UNIMPLEMENTED, got code={code}, msg={msg!r}"
    )
    assert "mlir" in msg.lower()
    print(f"  ✓ UNIMPLEMENTED (only 'mlir' format supported)")

    print("OK")
    return 0


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    default = os.path.join(here, "..", "build", "lib", "PJRT",
                           "libPJRTCerebrasStableHLO.dylib")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else default))
