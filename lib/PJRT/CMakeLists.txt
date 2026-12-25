# The PJRT plugin shared library. JAX dlopens this and resolves the
# GetPjrtApi symbol via xb.register_plugin(...).
#
# S1: links against MLIR + our StablehloImport dialect so Compile can parse
# stablehlo MLIR text. CerebrasHLO Fabric/Emit are still NOT linked here —
# the runtime path is identity-memcpy until S1d wires it up.

add_library(PJRTCerebrasStableHLO SHARED Plugin.cpp Simulator.cpp)

# Preserve the build RPATH on install. Without this, CMake strips the
# Homebrew LLVM path from the installed dylib and it cannot find the
# MLIR/LLVM dylibs at load time. Derive the LLVM lib dir from LLVM_DIR
# (<prefix>/lib/cmake/llvm -> <prefix>/lib).
get_filename_component(LLVM_LIB_DIR "${LLVM_DIR}/../.." ABSOLUTE)

set_target_properties(PJRTCerebrasStableHLO PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  POSITION_INDEPENDENT_CODE ON
  PREFIX "lib"
  OUTPUT_NAME "PJRTCerebrasStableHLO"
  INSTALL_RPATH "${LLVM_LIB_DIR}"
  BUILD_WITH_INSTALL_RPATH FALSE
)

target_include_directories(PJRTCerebrasStableHLO PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party
)

target_link_libraries(PJRTCerebrasStableHLO PRIVATE
  CerebrasStableHLOStablehloImport
  MLIRIR
  MLIRParser
  MLIRSupport
  MLIRFuncDialect
)

# Install next to the Simulator.h marker: repoRootFromBinary (Simulator.cpp)
# walks up from the dylib to lib/PJRT/Simulator.h to find the repo root and
# derives every helper path from there, so the header ships as the
# path-derivation marker (README "Install layout").
install(TARGETS PJRTCerebrasStableHLO LIBRARY DESTINATION lib/PJRT)
install(FILES Simulator.h DESTINATION lib/PJRT)