add_mlir_dialect_library(CerebrasStableHLOStablehloImportTransforms
  StablehloToFabric.cpp
  GenericLowering.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/cerebrasstablehlo/Dialect/StablehloImport/Transforms

  DEPENDS
  CerebrasStableHLOStablehloImportTransformsPassIncGen

  LINK_LIBS PUBLIC
  CerebrasHLOFabric
  MLIRFuncDialect
  MLIRIR
  MLIRPass
  MLIRSupport
)
