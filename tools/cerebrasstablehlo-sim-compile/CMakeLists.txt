# The plugin's simulator compile as a command (fills the cslc cache ahead of
# a run; tools/tlaloc_lane/prewarm.sh).
add_executable(cerebrasstablehlo-sim-compile
  cerebrasstablehlo-sim-compile.cpp
  ${PROJECT_SOURCE_DIR}/lib/PJRT/Simulator.cpp)
set_target_properties(cerebrasstablehlo-sim-compile PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

install(TARGETS cerebrasstablehlo-sim-compile RUNTIME DESTINATION build/bin)