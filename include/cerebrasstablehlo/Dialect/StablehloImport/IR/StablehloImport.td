#ifndef CEREBRASSTABLEHLO_STABLEHLOIMPORT_TD
#define CEREBRASSTABLEHLO_STABLEHLOIMPORT_TD

include "mlir/IR/OpBase.td"

//===----------------------------------------------------------------------===//
// The StableHLO import dialect (DESIGN.md §2).
//
// A minimal CerebrasStableHLO-side mirror of the `stablehlo` dialect needed
// only to *parse* StableHLO text round-tripped through Python by
// bytecode_to_text.py. We do not link OpenXLA's stablehlo C++ libraries
// (matches CerebrasHLO/D12 for Xern).
//
// Unlike XernImport, StableHLO uses MLIR's builtin tensor type — no custom
// types/attrs needed in v1. `allowUnknownOperations()` lets the parser
// accept every stablehlo.* op generically; the --stablehlo-to-fabric pass
// walks them by name.
//===----------------------------------------------------------------------===//

def StablehloImport_Dialect : Dialect {
  let name = "stablehlo";
  let summary = "Import-side mirror of OpenXLA's stablehlo dialect.";
  let cppNamespace = "::cerebrasstablehlo::stablehloimport";
  let useDefaultTypePrinterParser = 0;
  let useDefaultAttributePrinterParser = 0;
}

#endif // CEREBRASSTABLEHLO_STABLEHLOIMPORT_TD
