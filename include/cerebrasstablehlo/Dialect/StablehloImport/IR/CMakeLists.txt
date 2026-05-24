set(LLVM_TARGET_DEFINITIONS StablehloImport.td)
mlir_tablegen(StablehloImportDialect.h.inc -gen-dialect-decls -dialect=stablehlo)
mlir_tablegen(StablehloImportDialect.cpp.inc -gen-dialect-defs -dialect=stablehlo)
add_public_tablegen_target(CerebrasStableHLOStablehloImportIncGen)
