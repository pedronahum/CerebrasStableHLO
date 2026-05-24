add_mlir_dialect_library(CerebrasStableHLOStablehloImport
  StablehloImportDialect.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/cerebrasstablehlo/Dialect/StablehloImport

  DEPENDS
  CerebrasStableHLOStablehloImportIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSupport
  )
