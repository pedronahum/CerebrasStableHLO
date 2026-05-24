// pjrt_types.h
//
// PJRT C API opaque type bodies. The header forward-declares PJRT_Client,
// PJRT_Device, etc. as incomplete C structs; plugins provide the concrete
// definitions. Each carries a single `impl` pointer that the plugin code
// reinterpret_casts to its real C++ implementation type.
//
// Ported from MetalHLO/Sources/CPJRTApi/include/pjrt_metal_types.h.

#ifndef CEREBRASSTABLEHLO_PJRT_TYPES_H_
#define CEREBRASSTABLEHLO_PJRT_TYPES_H_

#include "pjrt_c_api.h"

#ifdef __cplusplus
extern "C" {
#endif

struct PJRT_Error { void* impl; };
struct PJRT_Client { void* impl; };
struct PJRT_Device { void* impl; };
struct PJRT_DeviceDescription { void* impl; };
struct PJRT_Memory { void* impl; };
struct PJRT_Buffer { void* impl; };
struct PJRT_Executable { void* impl; };
struct PJRT_LoadedExecutable { void* impl; };
struct PJRT_Event { void* impl; };
struct PJRT_TopologyDescription { void* impl; };
struct PJRT_ExecuteContext { void* impl; };
struct PJRT_CopyToDeviceStream { void* impl; };
struct PJRT_AsyncHostToDeviceTransferManager { void* impl; };
struct PJRT_AsyncTrackingEvent { void* impl; };

#ifdef __cplusplus
}
#endif

#endif  // CEREBRASSTABLEHLO_PJRT_TYPES_H_
