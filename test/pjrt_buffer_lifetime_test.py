#!/usr/bin/env python3
"""Buffer lifetime + executable identity tests (P1-2..P1-5 regressions).

Covers the PJRT boundary hardening in lib/PJRT/Plugin.cpp:

- external reference counts are atomic and Delete defers the data release
  while references are outstanding (the header contract: raw data "should
  not be deleted or moved" while shared with NumPy/DLPack). Previously
  Delete freed the bytes unconditionally, leaving external pointers
  dangling.
- Destroy with outstanding references parks the bytes instead of leaving
  them dangling.
- BufferFromHostBuffer validates client-provided dims/data (negative dims,
  overflowing products, null data for non-empty shapes).
- Executables carry a per-program fingerprint (was a constant shared by
  every executable — PJRT compile-cache collisions) and honor the
  num_replicas/num_partitions compile options (v1 rejects anything but
  1/1 loudly).

JAX-free; ctypes against the dylib. Reuses pjrt_roundtrip_test's struct
definitions and extends its PJRT_Api mirror with the buffer entry points
that follow PJRT_Buffer_ToHostBuffer in third_party/pjrt_c_api.h.

Run: env -u CEREBRASSTABLEHLO_BACKEND .venv/bin/python test/pjrt_buffer_lifetime_test.py
"""
from __future__ import annotations

import ctypes
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pjrt_roundtrip_test import (  # noqa: E402
    ApiFn,
    PJRT_Api_Version,
    PJRT_Buffer_ToHostBuffer_Args,
    PJRT_Buffer_Type_F32,
    PJRT_Client_BufferFromHostBuffer_Args,
    PJRT_Client_Compile_Args,
    PJRT_Client_Create_Args,
    PJRT_HostBufferSemantics_kImmutableOnlyDuringCall,
    PJRT_Program,
    assert_no_error,
)

PJRT_Error_Code_INVALID_ARGUMENT = 3
PJRT_Error_Code_FAILED_PRECONDITION = 9
PJRT_Error_Code_UNIMPLEMENTED = 12


# ---- extended API mirror ---------------------------------------------------
# pjrt_roundtrip_test.PJRT_Api truncates after PJRT_Buffer_ToHostBuffer.
# This mirror repeats that exact prefix and appends the buffer entry points
# in the order third_party/pjrt_c_api.h declares them, so the offsets of
# every field match the C struct.
class PJRT_ApiFull(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("pjrt_api_version", PJRT_Api_Version),
        # ---- Error
        ("PJRT_Error_Destroy", ctypes.c_void_p),
        ("PJRT_Error_Message", ApiFn),
        ("PJRT_Error_GetCode", ApiFn),
        # ---- Plugin
        ("PJRT_Plugin_Initialize", ApiFn),
        ("PJRT_Plugin_Attributes", ApiFn),
        # ---- Event
        ("PJRT_Event_Destroy", ApiFn),
        ("PJRT_Event_IsReady", ApiFn),
        ("PJRT_Event_Error", ApiFn),
        ("PJRT_Event_Await", ApiFn),
        ("PJRT_Event_OnReady", ApiFn),
        # ---- Client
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
        ("PJRT_Client_DefaultDeviceAssignment", ApiFn),
        ("PJRT_Client_BufferFromHostBuffer", ApiFn),
        # ---- DeviceDescription
        ("PJRT_DeviceDescription_Id", ApiFn),
        ("PJRT_DeviceDescription_ProcessIndex", ApiFn),
        ("PJRT_DeviceDescription_Attributes", ApiFn),
        ("PJRT_DeviceDescription_Kind", ApiFn),
        ("PJRT_DeviceDescription_DebugString", ApiFn),
        ("PJRT_DeviceDescription_ToString", ApiFn),
        # ---- Device
        ("PJRT_Device_GetDescription", ApiFn),
        ("PJRT_Device_IsAddressable", ApiFn),
        ("PJRT_Device_LocalHardwareId", ApiFn),
        ("PJRT_Device_AddressableMemories", ApiFn),
        ("PJRT_Device_DefaultMemory", ApiFn),
        ("PJRT_Device_MemoryStats", ApiFn),
        # ---- Memory
        ("PJRT_Memory_Id", ApiFn),
        ("PJRT_Memory_Kind", ApiFn),
        ("PJRT_Memory_DebugString", ApiFn),
        ("PJRT_Memory_ToString", ApiFn),
        ("PJRT_Memory_AddressableByDevices", ApiFn),
        # ---- Executable
        ("PJRT_Executable_Destroy", ApiFn),
        ("PJRT_Executable_Name", ApiFn),
        ("PJRT_Executable_NumReplicas", ApiFn),
        ("PJRT_Executable_NumPartitions", ApiFn),
        ("PJRT_Executable_NumOutputs", ApiFn),
        ("PJRT_Executable_SizeOfGeneratedCodeInBytes", ApiFn),
        ("PJRT_Executable_GetCostAnalysis", ApiFn),
        ("PJRT_Executable_OutputMemoryKinds", ApiFn),
        ("PJRT_Executable_OptimizedProgram", ApiFn),
        ("PJRT_Executable_Serialize", ApiFn),
        # ---- LoadedExecutable
        ("PJRT_LoadedExecutable_Destroy", ApiFn),
        ("PJRT_LoadedExecutable_GetExecutable", ApiFn),
        ("PJRT_LoadedExecutable_AddressableDevices", ApiFn),
        ("PJRT_LoadedExecutable_Delete", ApiFn),
        ("PJRT_LoadedExecutable_IsDeleted", ApiFn),
        ("PJRT_LoadedExecutable_Execute", ApiFn),
        ("PJRT_Executable_DeserializeAndLoad", ApiFn),
        ("PJRT_LoadedExecutable_Fingerprint", ApiFn),
        # ---- Buffer
        ("PJRT_Buffer_Destroy", ApiFn),
        ("PJRT_Buffer_ElementType", ApiFn),
        ("PJRT_Buffer_Dimensions", ApiFn),
        ("PJRT_Buffer_UnpaddedDimensions", ApiFn),
        ("PJRT_Buffer_DynamicDimensionIndices", ApiFn),
        ("PJRT_Buffer_GetMemoryLayout", ApiFn),
        ("PJRT_Buffer_OnDeviceSizeInBytes", ApiFn),
        ("PJRT_Buffer_Device", ApiFn),
        ("PJRT_Buffer_Memory", ApiFn),
        ("PJRT_Buffer_Delete", ApiFn),
        ("PJRT_Buffer_IsDeleted", ApiFn),
        ("PJRT_Buffer_CopyToDevice", ApiFn),
        ("PJRT_Buffer_ToHostBuffer", ApiFn),
        ("PJRT_Buffer_IsOnCpu", ApiFn),
        ("PJRT_Buffer_ReadyEvent", ApiFn),
        ("PJRT_Buffer_UnsafePointer", ApiFn),
        ("PJRT_Buffer_IncreaseExternalReferenceCount", ApiFn),
        ("PJRT_Buffer_DecreaseExternalReferenceCount", ApiFn),
        ("PJRT_Buffer_OpaqueDeviceMemoryDataPointer", ApiFn),
    ]


class BufferRefArgs(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("buffer", ctypes.c_void_p),
    ]


class BufferPtrArgs(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("buffer", ctypes.c_void_p),
        ("device_memory_ptr", ctypes.c_void_p),
    ]


class BufferIsDeletedArgs(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("buffer", ctypes.c_void_p),
        ("is_deleted", ctypes.c_bool),
    ]


class FingerprintArgs(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("executable", ctypes.c_void_p),
        ("executable_fingerprint", ctypes.c_char_p),
        ("executable_fingerprint_size", ctypes.c_size_t),
    ]


# ---- helpers ---------------------------------------------------------------


def get_error(api, err):
    """Return (code, message) for a PJRT_Error*, or (None, "") on success."""
    if not err:
        return None, ""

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

    msg_args = MessageArgs(struct_size=ctypes.sizeof(MessageArgs), error=err)
    api.PJRT_Error_Message(ctypes.byref(msg_args))
    code_args = GetCodeArgs(struct_size=ctypes.sizeof(GetCodeArgs), error=err)
    api.PJRT_Error_GetCode(ctypes.byref(code_args))
    return code_args.code, (msg_args.message.decode() if msg_args.message else "")


def make_buffer(api, client, host_array, shape, pjrt_type=PJRT_Buffer_Type_F32,
                data_override=None, dims_override=None, num_dims_override=None):
    import array

    n_elem = 1
    for d in shape:
        n_elem *= d
    assert len(host_array) == n_elem
    addr, _ = host_array.buffer_info()
    n_dims_for_alloc = max(len(shape), 1)
    dims = (ctypes.c_int64 * n_dims_for_alloc)(*shape) if shape else \
        (ctypes.c_int64 * 1)(0)
    args = PJRT_Client_BufferFromHostBuffer_Args(
        struct_size=ctypes.sizeof(PJRT_Client_BufferFromHostBuffer_Args),
        client=client,
        data=addr if data_override is None else data_override,
        type=pjrt_type,
        dims=dims if dims_override is None else dims_override,
        num_dims=len(shape) if num_dims_override is None else num_dims_override,
        host_buffer_semantics=PJRT_HostBufferSemantics_kImmutableOnlyDuringCall,
    )
    err = api.PJRT_Client_BufferFromHostBuffer(ctypes.byref(args))
    return get_error(api, err), (args.buffer if not err else None)


def compile_program(api, client, code: bytes, options: bytes | None = None):
    program = PJRT_Program(
        struct_size=ctypes.sizeof(PJRT_Program),
        code=ctypes.c_char_p(code),
        code_size=len(code),
        format=ctypes.c_char_p(b"mlir"),
        format_size=len(b"mlir"),
    )
    args = PJRT_Client_Compile_Args(
        struct_size=ctypes.sizeof(PJRT_Client_Compile_Args),
        client=client,
        program=ctypes.pointer(program),
        compile_options=options,
        compile_options_size=len(options) if options else 0,
    )
    err = api.PJRT_Client_Compile(ctypes.byref(args))
    return get_error(api, err), (args.executable if not err else None)


def fingerprint(api, executable) -> bytes:
    args = FingerprintArgs(struct_size=ctypes.sizeof(FingerprintArgs),
                           executable=executable)
    assert_no_error(api, api.PJRT_LoadedExecutable_Fingerprint(ctypes.byref(args)))
    return ctypes.string_at(args.executable_fingerprint,
                            args.executable_fingerprint_size)


IDENTITY_MLIR = b"""\
module {
  func.func @main(%arg0: tensor<3x4xf32>) -> tensor<3x4xf32> {
    return %arg0 : tensor<3x4xf32>
  }
}
"""

ADD_MLIR = b"""\
module {
  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %0 = "stablehlo.add"(%a, %b) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
"""


def main(plugin_path: str) -> int:
    import array

    print(f"loading {plugin_path}")
    lib = ctypes.CDLL(plugin_path)
    lib.GetPjrtApi.restype = ctypes.POINTER(PJRT_ApiFull)
    api = lib.GetPjrtApi().contents

    create_args = PJRT_Client_Create_Args(
        struct_size=ctypes.sizeof(PJRT_Client_Create_Args)
    )
    assert_no_error(api, api.PJRT_Client_Create(ctypes.byref(create_args)))
    client = create_args.client

    def ref_args(buf):
        return BufferRefArgs(struct_size=ctypes.sizeof(BufferRefArgs), buffer=buf)

    # ---- 1: Delete defers the data release while external refs remain ----
    print("case 1: Delete with an outstanding external reference keeps the bytes")
    host = array.array("f", [1.0, 2.0, 3.0])
    (code, msg), buf = make_buffer(api, client, host, (3,))
    assert code is None, msg
    assert_no_error(api, api.PJRT_Buffer_IncreaseExternalReferenceCount(
        ctypes.byref(ref_args(buf))))
    ptr_args = BufferPtrArgs(struct_size=ctypes.sizeof(BufferPtrArgs), buffer=buf)
    assert_no_error(api, api.PJRT_Buffer_OpaqueDeviceMemoryDataPointer(
        ctypes.byref(ptr_args)))
    raw = ptr_args.device_memory_ptr
    assert raw, "expected a data pointer"
    assert_no_error(api, api.PJRT_Buffer_Delete(ctypes.byref(ref_args(buf))))
    # The external reference is still outstanding: the bytes must be intact.
    got = ctypes.string_at(raw, 12)
    assert got == host.tobytes(), (
        f"data released under an external reference: {got.hex()} vs {host.tobytes().hex()}"
    )
    print("  ✓ bytes intact after Delete with external ref outstanding")
    assert_no_error(api, api.PJRT_Buffer_DecreaseExternalReferenceCount(
        ctypes.byref(ref_args(buf))))
    assert_no_error(api, api.PJRT_Buffer_Destroy(ctypes.byref(ref_args(buf))))
    print("  ✓ decrease + destroy clean")

    # ---- 2: Destroy with an outstanding ref parks the bytes ----
    print("case 2: Destroy with an outstanding external reference parks the bytes")
    host2 = array.array("f", [4.0, 5.0])
    (code, msg), buf2 = make_buffer(api, client, host2, (2,))
    assert code is None, msg
    assert_no_error(api, api.PJRT_Buffer_IncreaseExternalReferenceCount(
        ctypes.byref(ref_args(buf2))))
    ptr_args2 = BufferPtrArgs(struct_size=ctypes.sizeof(BufferPtrArgs), buffer=buf2)
    assert_no_error(api, api.PJRT_Buffer_OpaqueDeviceMemoryDataPointer(
        ctypes.byref(ptr_args2)))
    raw2 = ptr_args2.device_memory_ptr
    assert_no_error(api, api.PJRT_Buffer_Destroy(ctypes.byref(ref_args(buf2))))
    got2 = ctypes.string_at(raw2, 8)
    assert got2 == host2.tobytes(), (
        f"destroy left dangling bytes: {got2.hex()} vs {host2.tobytes().hex()}"
    )
    print("  ✓ bytes still readable after Destroy (parked, not dangling)")

    # ---- 3: Decrease below zero is an error ----
    print("case 3: Decrease below zero returns FAILED_PRECONDITION")
    (code, msg), buf3 = make_buffer(api, client, array.array("f", [1.0]), (1,))
    assert code is None, msg
    err = api.PJRT_Buffer_DecreaseExternalReferenceCount(
        ctypes.byref(ref_args(buf3)))
    code, msg = get_error(api, err)
    assert code == PJRT_Error_Code_FAILED_PRECONDITION, f"got {code}: {msg}"
    print(f"  ✓ FAILED_PRECONDITION: {msg}")
    assert_no_error(api, api.PJRT_Buffer_Destroy(ctypes.byref(ref_args(buf3))))

    # ---- 4: BufferFromHostBuffer validates client input ----
    print("case 4: BufferFromHostBuffer rejects bad dims/data")
    bad_dims = (ctypes.c_int64 * 1)(-1)
    (code, msg), _ = make_buffer(api, client, array.array("f", [1.0]), (1,),
                                 dims_override=bad_dims)
    assert code == PJRT_Error_Code_INVALID_ARGUMENT, f"negative dim: {code} {msg}"
    assert "negative" in msg.lower(), msg
    print(f"  ✓ negative dim rejected: {msg}")

    (code, msg), _ = make_buffer(api, client, array.array("f", [1.0]), (1,),
                                 data_override=None)
    # data_override=None means "use the real pointer" in make_buffer; pass an
    # explicit null through a raw args struct instead.
    host4 = array.array("f", [1.0, 2.0, 3.0, 4.0])
    addr, _ = host4.buffer_info()
    dims4 = (ctypes.c_int64 * 1)(4)
    args4 = PJRT_Client_BufferFromHostBuffer_Args(
        struct_size=ctypes.sizeof(PJRT_Client_BufferFromHostBuffer_Args),
        client=client,
        data=None,  # null data for a non-empty shape
        type=PJRT_Buffer_Type_F32,
        dims=dims4,
        num_dims=1,
        host_buffer_semantics=PJRT_HostBufferSemantics_kImmutableOnlyDuringCall,
    )
    err = api.PJRT_Client_BufferFromHostBuffer(ctypes.byref(args4))
    code, msg = get_error(api, err)
    assert code == PJRT_Error_Code_INVALID_ARGUMENT, f"null data: {code} {msg}"
    assert "null" in msg.lower(), msg
    print(f"  ✓ null data rejected: {msg}")

    huge = (ctypes.c_int64 * 2)(2**62, 4)
    host5 = array.array("f", [1.0])
    addr5, _ = host5.buffer_info()
    args5 = PJRT_Client_BufferFromHostBuffer_Args(
        struct_size=ctypes.sizeof(PJRT_Client_BufferFromHostBuffer_Args),
        client=client,
        data=addr5,
        type=PJRT_Buffer_Type_F32,
        dims=huge,
        num_dims=2,
        host_buffer_semantics=PJRT_HostBufferSemantics_kImmutableOnlyDuringCall,
    )
    err = api.PJRT_Client_BufferFromHostBuffer(ctypes.byref(args5))
    code, msg = get_error(api, err)
    assert code == PJRT_Error_Code_INVALID_ARGUMENT, f"overflow: {code} {msg}"
    assert "overflow" in msg.lower(), msg
    print(f"  ✓ overflowing dims rejected: {msg}")

    args6 = PJRT_Client_BufferFromHostBuffer_Args(
        struct_size=ctypes.sizeof(PJRT_Client_BufferFromHostBuffer_Args),
        client=client,
        data=addr5,
        type=PJRT_Buffer_Type_F32,
        dims=None,
        num_dims=2,
        host_buffer_semantics=PJRT_HostBufferSemantics_kImmutableOnlyDuringCall,
    )
    err = api.PJRT_Client_BufferFromHostBuffer(ctypes.byref(args6))
    code, msg = get_error(api, err)
    assert code == PJRT_Error_Code_INVALID_ARGUMENT, f"null dims: {code} {msg}"
    print(f"  ✓ null dims rejected: {msg}")

    # ---- 5: compile options are honored ----
    print("case 5: compile options num_replicas/num_partitions")
    # Minimal serialized CompileOptionsProto blobs per the scanner's verified
    # layout (top-level field 3 = ExecutableBuildOptions; inner field 4 =
    # num_replicas, inner field 5 = num_partitions, both varints):
    #   inner = 20 <nr> 28 <np>   outer = 1a <len> <inner>
    def options_blob(nr: int, np_: int) -> bytes:
        inner = bytes([0x20, nr, 0x28, np_])
        return bytes([0x1A, len(inner)]) + inner

    (code, msg), exe = compile_program(api, client, IDENTITY_MLIR,
                                       options_blob(1, 1))
    assert code is None, f"1/1 options should compile: {code} {msg}"
    print("  ✓ 1 replica / 1 partition compiles")

    (code, msg), _ = compile_program(api, client, IDENTITY_MLIR,
                                     options_blob(2, 1))
    assert code == PJRT_Error_Code_UNIMPLEMENTED, f"2 replicas: {code} {msg}"
    assert "num_replicas=2" in msg, msg
    print(f"  ✓ 2 replicas loud-fails: {msg}")

    (code, msg), _ = compile_program(api, client, IDENTITY_MLIR,
                                     options_blob(1, 3))
    assert code == PJRT_Error_Code_UNIMPLEMENTED, f"3 partitions: {code} {msg}"
    assert "num_partitions=3" in msg, msg
    print(f"  ✓ 3 partitions loud-fails: {msg}")

    (code, msg), _ = compile_program(api, client, IDENTITY_MLIR,
                                     b"\x1a\x05\x20")  # truncated inner varint
    assert code == PJRT_Error_Code_INVALID_ARGUMENT, f"malformed: {code} {msg}"
    assert "malformed compile options" in msg, msg
    print(f"  ✓ malformed options loud-fail: {msg}")

    # ---- 6: fingerprints are per-program ----
    print("case 6: executable fingerprints are per-program")
    (code, msg), exe_a1 = compile_program(api, client, IDENTITY_MLIR)
    assert code is None, msg
    (code, msg), exe_a2 = compile_program(api, client, IDENTITY_MLIR)
    assert code is None, msg
    (code, msg), exe_b = compile_program(api, client, ADD_MLIR)
    assert code is None, msg
    fp_a1, fp_a2, fp_b = (fingerprint(api, e) for e in (exe_a1, exe_a2, exe_b))
    assert fp_a1 == fp_a2, f"same program, different fingerprints: {fp_a1} vs {fp_a2}"
    assert fp_a1 != fp_b, f"different programs, same fingerprint: {fp_a1}"
    assert fp_a1.startswith(b"csm-"), fp_a1
    print(f"  ✓ identity={fp_a1.decode()} add={fp_b.decode()} (distinct, stable)")

    # ---- 7: device description handle is stable and readable ----
    # Pins the per-device description handle (P1-3): the old code returned
    # one static thread_local handle whose impl was overwritten on every
    # call, so distinct handles could alias. With v1's single device the
    # observable contract is: repeated GetDescription calls return a
    # readable, consistent description.
    print("case 7: device description handle is stable and readable")

    class DevicesArgs(ctypes.Structure):
        _fields_ = [
            ("struct_size", ctypes.c_size_t),
            ("extension_start", ctypes.c_void_p),
            ("client", ctypes.c_void_p),
            ("devices", ctypes.POINTER(ctypes.c_void_p)),
            ("num_devices", ctypes.c_size_t),
        ]

    class GetDescArgs(ctypes.Structure):
        _fields_ = [
            ("struct_size", ctypes.c_size_t),
            ("extension_start", ctypes.c_void_p),
            ("device", ctypes.c_void_p),
            ("device_description", ctypes.c_void_p),
        ]

    class DescIdArgs(ctypes.Structure):
        _fields_ = [
            ("struct_size", ctypes.c_size_t),
            ("extension_start", ctypes.c_void_p),
            ("device_description", ctypes.c_void_p),
            ("id", ctypes.c_int),
        ]

    class DescStrArgs(ctypes.Structure):
        _fields_ = [
            ("struct_size", ctypes.c_size_t),
            ("extension_start", ctypes.c_void_p),
            ("device_description", ctypes.c_void_p),
            ("str", ctypes.c_char_p),
            ("str_size", ctypes.c_size_t),
        ]

    devs_args = DevicesArgs(struct_size=ctypes.sizeof(DevicesArgs), client=client)
    assert_no_error(api, api.PJRT_Client_Devices(ctypes.byref(devs_args)))
    assert devs_args.num_devices >= 1
    device = devs_args.devices[0]
    handles = []
    for _ in range(2):
        g = GetDescArgs(struct_size=ctypes.sizeof(GetDescArgs), device=device)
        assert_no_error(api, api.PJRT_Device_GetDescription(ctypes.byref(g)))
        assert g.device_description, "null description handle"
        handles.append(g.device_description)
        d = DescIdArgs(struct_size=ctypes.sizeof(DescIdArgs),
                       device_description=g.device_description)
        assert_no_error(api, api.PJRT_DeviceDescription_Id(ctypes.byref(d)))
        assert d.id == 0, f"device id {d.id}"
        k = DescStrArgs(struct_size=ctypes.sizeof(DescStrArgs),
                        device_description=g.device_description)
        assert_no_error(api, api.PJRT_DeviceDescription_Kind(ctypes.byref(k)))
        kind = ctypes.string_at(k.str, k.str_size)
        assert kind, "empty device kind"
        t = DescStrArgs(struct_size=ctypes.sizeof(DescStrArgs),
                        device_description=g.device_description)
        assert_no_error(api, api.PJRT_DeviceDescription_ToString(ctypes.byref(t)))
        assert ctypes.string_at(t.str, t.str_size), "empty to_string"
    assert handles[0] == handles[1], "same device must return the same handle"
    print(f"  ✓ two GetDescription calls: same handle, id=0, kind={kind.decode()}")

    print("OK")
    return 0


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    default = os.path.join(here, "..", "build", "lib", "PJRT",
                           "libPJRTCerebrasStableHLO.dylib")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else default))
