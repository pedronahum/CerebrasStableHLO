add_llvm_executable(cerebrasstablehlo-translate cerebrasstablehlo-translate.cpp)
llvm_update_compile_flags(cerebrasstablehlo-translate)

target_link_libraries(cerebrasstablehlo-translate
  PRIVATE
  CerebrasStableHLOStablehloImport
  CerebrasStableHLOStablehloImportTransforms
  CerebrasHLOFabric
  CerebrasHLOFabricTransforms
  CerebrasHLOEmit
  MLIRFuncDialect
  MLIRFuncInlinerExtension
  MLIRIR
  MLIRParser
  MLIRPass
  MLIRSupport
  MLIRTransforms
)

mlir_check_all_link_libraries(cerebrasstablehlo-translate)

# Installed under build/bin to match the runtime's derived default
# (<buildRoot>/bin/cerebrasstablehlo-translate; README "Install layout").
install(TARGETS cerebrasstablehlo-translate RUNTIME DESTINATION build/bin)