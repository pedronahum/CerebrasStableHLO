#!/usr/bin/env python3
"""S0 smoke test — load libPJRTCerebrasStableHLO, call GetPjrtApi,
walk through Plugin_Initialize → Client_Create → Client_Devices, and verify
the device description fields. No JAX dependency.

This proves the PJRT plugin is well-formed and self-consistent. JAX-level
integration is a separate step that needs jaxlib's plugin loader.
"""
from __future__ import annotations
import ctypes
import os
import sys

# Layouts of the (small) subset of PJRT structs this smoke test exercises.
# Each Args struct begins with `size_t struct_size; void* extension_start;`,
# followed by op-specific fields. Field types must match pjrt_c_api.h
# exactly; otherwise the plugin will read garbage.


class PJRT_Api_Version(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("major_version", ctypes.c_int),
        ("minor_version", ctypes.c_int),
    ]


# We only care about the first few fields of PJRT_Api. Cast the returned
# pointer to a struct just large enough to read version + the function
# pointers we exercise.
ApiFn = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)


class PJRT_Api_Head(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("pjrt_api_version", PJRT_Api_Version),
        ("PJRT_Error_Destroy", ctypes.c_void_p),
        ("PJRT_Error_Message", ctypes.c_void_p),
        ("PJRT_Error_GetCode", ctypes.c_void_p),
        ("PJRT_Plugin_Initialize", ApiFn),
        ("PJRT_Plugin_Attributes", ApiFn),
        ("PJRT_Event_Destroy", ctypes.c_void_p),
        ("PJRT_Event_IsReady", ctypes.c_void_p),
        ("PJRT_Event_Error", ctypes.c_void_p),
        ("PJRT_Event_Await", ctypes.c_void_p),
        ("PJRT_Event_OnReady", ctypes.c_void_p),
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
        ("PJRT_DeviceDescription_Id", ApiFn),
        ("PJRT_DeviceDescription_ProcessIndex", ApiFn),
        ("PJRT_DeviceDescription_Attributes", ApiFn),
        ("PJRT_DeviceDescription_Kind", ApiFn),
        ("PJRT_DeviceDescription_DebugString", ApiFn),
        ("PJRT_DeviceDescription_ToString", ApiFn),
        ("PJRT_Device_GetDescription", ApiFn),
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
        ("client", ctypes.c_void_p),  # out
        ("kv_try_get_callback", ctypes.c_void_p),
        ("kv_try_get_user_arg", ctypes.c_void_p),
    ]


class PJRT_Client_PlatformName_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("client", ctypes.c_void_p),
        ("platform_name", ctypes.c_char_p),
        ("platform_name_size", ctypes.c_size_t),
    ]


class PJRT_Client_Devices_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("client", ctypes.c_void_p),
        ("devices", ctypes.POINTER(ctypes.c_void_p)),
        ("num_devices", ctypes.c_size_t),
    ]


class PJRT_Device_GetDescription_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("device", ctypes.c_void_p),
        ("device_description", ctypes.c_void_p),
    ]


class PJRT_DeviceDescription_Kind_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("device_description", ctypes.c_void_p),
        ("device_kind", ctypes.c_char_p),
        ("device_kind_size", ctypes.c_size_t),
    ]


class PJRT_DeviceDescription_ToString_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("device_description", ctypes.c_void_p),
        ("to_string", ctypes.c_char_p),
        ("to_string_size", ctypes.c_size_t),
    ]


def _call(fn, args):
    """Invoke a PJRT entry point. Returns the PJRT_Error* (NULL on success)."""
    return fn(ctypes.byref(args))


def main(plugin_path: str) -> int:
    print(f"loading {plugin_path}")
    lib = ctypes.CDLL(plugin_path)
    lib.GetPjrtApi.restype = ctypes.POINTER(PJRT_Api_Head)
    lib.GetPjrtApi.argtypes = []
    api = lib.GetPjrtApi().contents

    v = api.pjrt_api_version
    print(f"  api version {v.major_version}.{v.minor_version}")
    print(f"  struct_size {api.struct_size}")

    # Plugin_Initialize
    init_args = ctypes.c_size_t(16)  # struct_size + extension_start; trivial
    err = api.PJRT_Plugin_Initialize(ctypes.byref(init_args))
    assert err == 0 or err is None, "Plugin_Initialize failed"

    # Client_Create
    create_args = PJRT_Client_Create_Args(struct_size=ctypes.sizeof(PJRT_Client_Create_Args))
    err = api.PJRT_Client_Create(ctypes.byref(create_args))
    assert err == 0 or err is None, "Client_Create failed"
    client = create_args.client
    assert client, "Client_Create returned null client"
    print(f"  client created: 0x{client:x}")

    # Client_PlatformName
    pn_args = PJRT_Client_PlatformName_Args(
        struct_size=ctypes.sizeof(PJRT_Client_PlatformName_Args),
        client=client,
    )
    err = api.PJRT_Client_PlatformName(ctypes.byref(pn_args))
    assert err == 0 or err is None, "PlatformName failed"
    name = pn_args.platform_name.decode()
    print(f"  platform_name: {name}")
    assert name == "cerebrasstablehlo", f"expected 'cerebrasstablehlo', got {name!r}"

    # Client_Devices
    dev_args = PJRT_Client_Devices_Args(
        struct_size=ctypes.sizeof(PJRT_Client_Devices_Args),
        client=client,
    )
    err = api.PJRT_Client_Devices(ctypes.byref(dev_args))
    assert err == 0 or err is None, "Client_Devices failed"
    print(f"  num_devices: {dev_args.num_devices}")
    assert dev_args.num_devices == 1, f"expected 1 device, got {dev_args.num_devices}"
    device = dev_args.devices[0]

    # Device_GetDescription
    gd_args = PJRT_Device_GetDescription_Args(
        struct_size=ctypes.sizeof(PJRT_Device_GetDescription_Args),
        device=device,
    )
    err = api.PJRT_Device_GetDescription(ctypes.byref(gd_args))
    assert err == 0 or err is None, "GetDescription failed"
    desc = gd_args.device_description

    # DeviceDescription_Kind + ToString
    k_args = PJRT_DeviceDescription_Kind_Args(
        struct_size=ctypes.sizeof(PJRT_DeviceDescription_Kind_Args),
        device_description=desc,
    )
    err = api.PJRT_DeviceDescription_Kind(ctypes.byref(k_args))
    assert err == 0 or err is None, "DeviceDescription_Kind failed"
    ts_args = PJRT_DeviceDescription_ToString_Args(
        struct_size=ctypes.sizeof(PJRT_DeviceDescription_ToString_Args),
        device_description=desc,
    )
    err = api.PJRT_DeviceDescription_ToString(ctypes.byref(ts_args))
    assert err == 0 or err is None, "DeviceDescription_ToString failed"
    print(f"  device kind: {k_args.device_kind.decode()}")
    print(f"  device to_string: {ts_args.to_string.decode()}")
    assert k_args.device_kind.decode() == "WSE-2 simulator"

    print("OK")
    return 0


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    default = os.path.join(here, "..", "build", "lib", "PJRT",
                           "libPJRTCerebrasStableHLO.dylib")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else default))
