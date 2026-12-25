# CerebrasStableHLO — sibling repo to CerebrasHLO.
#
# Out-of-tree MLIR project (Homebrew LLVM 22, same as CerebrasHLO). We set
# up MLIR ourselves at the top level so MLIR_TABLEGEN_EXE etc. are visible
# to our own tablegen subdirectories; then pull CerebrasHLO in via
# add_subdirectory to consume its libraries (CerebrasHLOFabric, etc.).
#
# Configure:
#   cmake -G Ninja -B build \
#     -DMLIR_DIR=/opt/homebrew/opt/llvm/lib/cmake/mlir \
#     -DLLVM_DIR=/opt/homebrew/opt/llvm/lib/cmake/llvm \
#     [-DCEREBRAS_HLO_SOURCE_DIR=/path/to/CerebrasHLO]
#   cmake --build build
cmake_minimum_required(VERSION 3.20)
# Version is single-sourced from python/jax_plugins/cerebrasstablehlo/__init__.py
# (__version__). Keep this in sync when bumping.
project(CerebrasStableHLO VERSION 0.0.1 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17 CACHE STRING "C++ standard")
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---- MLIR / LLVM setup (mirrors CerebrasHLO's top-level layout) -----------
find_package(MLIR REQUIRED CONFIG)
message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${PROJECT_SOURCE_DIR}/include)
include_directories(${PROJECT_BINARY_DIR}/include)
link_directories(${LLVM_BUILD_LIBRARY_DIR})
add_definitions(${LLVM_DEFINITIONS})

set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)

# ---- CerebrasHLO consumed as a sibling source repo (DESIGN.md C1) ---------
set(CEREBRAS_HLO_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CerebrasHLO"
    CACHE PATH "Path to the CerebrasHLO source repo")
if(NOT EXISTS "${CEREBRAS_HLO_SOURCE_DIR}/CMakeLists.txt")
  message(FATAL_ERROR
    "CerebrasHLO not found at ${CEREBRAS_HLO_SOURCE_DIR}.\n"
    "Pass -DCEREBRAS_HLO_SOURCE_DIR=/path/to/CerebrasHLO or place the repo "
    "as a sibling directory of CerebrasStableHLO.")
endif()

# EXCLUDE_FROM_ALL keeps CerebrasHLO's tools/tests from being built unless we
# transitively depend on them. CerebrasHLO's own MLIR setup re-runs in its
# scope but that's idempotent (find_package's imported targets are cached).
add_subdirectory(${CEREBRAS_HLO_SOURCE_DIR} ${CMAKE_BINARY_DIR}/CerebrasHLO
                 EXCLUDE_FROM_ALL)

include_directories(${CEREBRAS_HLO_SOURCE_DIR}/include)
include_directories(${CMAKE_BINARY_DIR}/CerebrasHLO/include)

# ---- Our own subdirectories ----------------------------------------------
add_subdirectory(include/cerebrasstablehlo/Dialect/StablehloImport/IR)
add_subdirectory(include/cerebrasstablehlo/Dialect/StablehloImport/Transforms)
add_subdirectory(lib/Dialect/StablehloImport/IR)
add_subdirectory(lib/Dialect/StablehloImport/Transforms)
add_subdirectory(lib/PJRT)
add_subdirectory(tools/cerebrasstablehlo-opt)
add_subdirectory(tools/cerebrasstablehlo-translate)
add_subdirectory(tools/cerebrasstablehlo-sim-compile)
add_subdirectory(test)

# ---- Install layout (README "Install layout") -----------------------------
# The installed tree mirrors the source layout on purpose: the plugin
# derives its repo root by walking up from the dylib to the
# lib/PJRT/Simulator.h marker and derives every helper path from there.
install(DIRECTORY python/jax_plugins/cerebrasstablehlo
        DESTINATION python/jax_plugins
        FILES_MATCHING PATTERN "*.py"
        PATTERN "__pycache__" EXCLUDE)
install(FILES python/pyproject.toml DESTINATION python)
install(FILES LICENSE DESTINATION .)
install(PROGRAMS tools/sim_server.sh tools/prune_sim_workdirs.py
        DESTINATION tools)