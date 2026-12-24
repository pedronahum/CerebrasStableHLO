# third_party — vendored PJRT C API headers

`pjrt_c_api.h` (2,927 lines) and `pjrt_types.h` are vendored verbatim from
OpenXLA's XLA project (`xla/pjrt/c/pjrt_c_api.h`), Apache License 2.0 —
the copyright headers are retained in the files.

- **PJRT API version: 0.90** (`PJRT_API_MAJOR 0` / `PJRT_API_MINOR 90` in
  `pjrt_c_api.h:94,109`). The plugin advertises the same version
  (`lib/PJRT/Plugin.cpp` fills `pjrt_api_version` from these macros), so
  header and plugin are internally consistent by construction.
- **Why vendored:** the plugin implements the PJRT C API directly and must
  build without linking XLA. Vendoring pins the exact C API surface the
  plugin implements (all 128 `PJRT_Api` fields are covered) instead of
  tracking whatever XLA happens to ship.
- **Consequence of the pin:** this API version predates some later
  entry points — e.g. there is no `PJRT_DeviceDescription_Destroy`, and
  `compile_options` arrives as serialized `CompileOptionsProto` bytes
  (opaque), which `lib/PJRT/Plugin.cpp` scans field-by-field.

## Updating

Re-vendor both files from a specific XLA commit, then:

1. Bump nothing by hand — `PJRT_API_MAJOR/MINOR` come from the header.
2. `cmake --build build` — the plugin must still compile against the new
   struct (new fields are appended; the plugin's designated initializers
   will flag anything it does not implement).
3. `cmake --build build --target check-cerebrasstablehlo` (lit) and the
   host Python suites (`test/pjrt_smoke_test.py` loads the plugin and
   checks the API version handshake with the installed jaxlib).
4. If the minor version moved, check jaxlib compatibility: JAX refuses
   plugins whose API version it does not understand.
