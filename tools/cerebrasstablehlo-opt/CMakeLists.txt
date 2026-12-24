add_llvm_executable(cerebrasstablehlo-opt cerebrasstablehlo-opt.cpp)
llvm_update_compile_flags(cerebrasstablehlo-opt)

target_link_libraries(cerebrasstablehlo-opt
  PRIVATE
  CerebrasStableHLOStablehloImport
  CerebrasStableHLOStablehloImportTransforms
  CerebrasHLOFabric
  CerebrasHLOFabricTransforms
  MLIRFuncDialect
  MLIRFuncInlinerExtension
  MLIRTransforms
  MLIRIR
  MLIRParser
  MLIRSupport
  MLIROptLib
  )

mlir_check_all_link_libraries(cerebrasstablehlo-opt)

install(TARGETS cerebrasstablehlo-opt RUNTIME DESTINATION build/bin)