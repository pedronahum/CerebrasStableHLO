#!/usr/bin/env python3
"""S0c round-trip test — BufferFromHostBuffer → Compile → Execute → ToHostBuffer.

Identity-only: the compile step is a metadata stash, the execute step memcpys
the input buffer to a fresh output buffer. This proves the full PJRT call
graph that `jax.jit(lambda x: x)(arr)` would walk. Real MLIR parsing +
Fabric integration lands in S1.

JAX-free; uses ctypes against the dylib directly.
"""
from __future__ import annotations
import array
import ctypes
import os
import random
import sys

# ---- struct layouts ------------------------------------------------------

# PJRT_Buffer_Type enum values we need (see third_party/pjrt_c_api.h).
PJRT_Buffer_Type_F32 = 11
PJRT_Buffer_Type_F16 = 10
PJRT_Buffer_Type_S32 = 4

# PJRT_HostBufferSemantics — we always pass kImmutableOnlyDuringCall (copy).
PJRT_HostBufferSemantics_kImmutableOnlyDuringCall = 0


class PJRT_Api_Version(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("major_version", ctypes.c_int),
        ("minor_version", ctypes.c_int),
    ]


ApiFn = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)


class PJRT_Api(ctypes.Structure):
    # Only the entry points this test calls. Padding the rest as void* keeps
    # the layout matched to the C struct without enumerating every field.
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
        # truncate — everything below this is not exercised by this test.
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


class PJRT_Client_BufferFromHostBuffer_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("client", ctypes.c_void_p),
        ("data", ctypes.c_void_p),
        ("type", ctypes.c_int),
        ("dims", ctypes.POINTER(ctypes.c_int64)),
        ("num_dims", ctypes.c_size_t),
        ("byte_strides", ctypes.POINTER(ctypes.c_int64)),
        ("num_byte_strides", ctypes.c_size_t),
        ("host_buffer_semantics", ctypes.c_int),
        ("device", ctypes.c_void_p),
        ("memory", ctypes.c_void_p),
        ("device_layout", ctypes.c_void_p),
        ("done_with_host_buffer", ctypes.c_void_p),
        ("buffer", ctypes.c_void_p),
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


class PJRT_LoadedExecutable_Execute_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("executable", ctypes.c_void_p),
        ("options", ctypes.c_void_p),
        ("argument_lists", ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))),
        ("num_devices", ctypes.c_size_t),
        ("num_args", ctypes.c_size_t),
        ("output_lists", ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))),
        ("device_complete_events", ctypes.POINTER(ctypes.c_void_p)),
        ("execute_device", ctypes.c_void_p),
    ]


class PJRT_Buffer_ToHostBuffer_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("src", ctypes.c_void_p),
        ("host_layout", ctypes.c_void_p),
        ("dst", ctypes.c_void_p),
        ("dst_size", ctypes.c_size_t),
        ("event", ctypes.c_void_p),
    ]


# ---- helper --------------------------------------------------------------


def assert_no_error(api, err):
    if not err:
        return
    # Surface the plugin's error message before failing.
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
    raise RuntimeError(
        f"PJRT call failed: {msg_args.message.decode() if msg_args.message else '<no message>'}"
    )


# ---- the test ------------------------------------------------------------


def main(plugin_path: str) -> int:
    print(f"loading {plugin_path}")
    lib = ctypes.CDLL(plugin_path)
    lib.GetPjrtApi.restype = ctypes.POINTER(PJRT_Api)
    api = lib.GetPjrtApi().contents

    # ---- client setup ----
    create_args = PJRT_Client_Create_Args(
        struct_size=ctypes.sizeof(PJRT_Client_Create_Args)
    )
    assert_no_error(api, api.PJRT_Client_Create(ctypes.byref(create_args)))
    client = create_args.client
    print(f"  client: 0x{client:x}")

    # ---- input host buffer (3x4 float32) ----
    rng = random.Random(0)
    shape = (3, 4)
    n_elem = shape[0] * shape[1]
    host_in = array.array("f", [rng.gauss(0.0, 1.0) for _ in range(n_elem)])
    in_addr, in_len = host_in.buffer_info()
    print(f"  input shape={shape} dtype=float32 nbytes={in_len * 4}")

    dims = (ctypes.c_int64 * 2)(*shape)
    bfh_args = PJRT_Client_BufferFromHostBuffer_Args(
        struct_size=ctypes.sizeof(PJRT_Client_BufferFromHostBuffer_Args),
        client=client,
        data=in_addr,
        type=PJRT_Buffer_Type_F32,
        dims=dims,
        num_dims=2,
        host_buffer_semantics=PJRT_HostBufferSemantics_kImmutableOnlyDuringCall,
    )
    assert_no_error(
        api, api.PJRT_Client_BufferFromHostBuffer(ctypes.byref(bfh_args))
    )
    input_buffer = bfh_args.buffer
    print(f"  input PJRT_Buffer: 0x{input_buffer:x}")

    # ---- compile (no-op in S0) ----
    program_mlir = b'module { func.func @main(%arg0: tensor<3x4xf32>) -> tensor<3x4xf32> { return %arg0 : tensor<3x4xf32> } }'
    program = PJRT_Program(
        struct_size=ctypes.sizeof(PJRT_Program),
        code=ctypes.c_char_p(program_mlir),
        code_size=len(program_mlir),
        format=ctypes.c_char_p(b"mlir"),
        format_size=len(b"mlir"),
    )
    compile_args = PJRT_Client_Compile_Args(
        struct_size=ctypes.sizeof(PJRT_Client_Compile_Args),
        client=client,
        program=ctypes.pointer(program),
    )
    assert_no_error(api, api.PJRT_Client_Compile(ctypes.byref(compile_args)))
    executable = compile_args.executable
    print(f"  compiled LoadedExecutable: 0x{executable:x}")

    # ---- execute ----
    in_buf_ptrs = (ctypes.c_void_p * 1)(input_buffer)
    in_dev_ptrs = (ctypes.POINTER(ctypes.c_void_p) * 1)(in_buf_ptrs)
    out_buf_ptrs = (ctypes.c_void_p * 1)(0)
    out_dev_ptrs = (ctypes.POINTER(ctypes.c_void_p) * 1)(out_buf_ptrs)
    complete_events = (ctypes.c_void_p * 1)(0)

    exec_args = PJRT_LoadedExecutable_Execute_Args(
        struct_size=ctypes.sizeof(PJRT_LoadedExecutable_Execute_Args),
        executable=executable,
        argument_lists=in_dev_ptrs,
        num_devices=1,
        num_args=1,
        output_lists=out_dev_ptrs,
        device_complete_events=complete_events,
    )
    assert_no_error(
        api, api.PJRT_LoadedExecutable_Execute(ctypes.byref(exec_args))
    )
    output_buffer = out_buf_ptrs[0]
    print(f"  output PJRT_Buffer: 0x{output_buffer:x}")
    assert output_buffer and output_buffer != input_buffer, \
        "output buffer should be a fresh allocation"

    # ---- copy back to host ----
    host_out = array.array("f", [0.0] * n_elem)
    out_addr, _ = host_out.buffer_info()
    nbytes = n_elem * 4
    to_host_args = PJRT_Buffer_ToHostBuffer_Args(
        struct_size=ctypes.sizeof(PJRT_Buffer_ToHostBuffer_Args),
        src=output_buffer,
        dst=out_addr,
        dst_size=nbytes,
    )
    assert_no_error(api, api.PJRT_Buffer_ToHostBuffer(ctypes.byref(to_host_args)))

    if list(host_in) != list(host_out):
        print("  in :", list(host_in)[:6])
        print("  out:", list(host_out)[:6])
        raise AssertionError("identity round-trip mismatch")
    print(f"  round-trip OK ({nbytes} bytes match)")
    print("OK")
    return 0


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    default = os.path.join(here, "..", "build", "lib", "PJRT",
                           "libPJRTCerebrasStableHLO.dylib")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else default))
