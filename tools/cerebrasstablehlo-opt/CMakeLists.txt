add_llvm_executable(cerebrasstablehlo-opt cerebrasstablehlo-opt.cpp)
llvm_update_compile_flags(cerebrasstablehlo-opt)

target_link_libraries(cerebrasstablehlo-opt
  PRIVATE
  CerebrasStableHLOStablehloImport
  CerebrasHLOFabric
  CerebrasHLOFabricTransforms
  MLIRIR
  MLIRParser
  MLIRSupport
  MLIROptLib
  )

mlir_check_all_link_libraries(cerebrasstablehlo-opt)
