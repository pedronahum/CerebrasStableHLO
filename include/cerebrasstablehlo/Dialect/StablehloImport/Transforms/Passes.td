#ifndef CEREBRASSTABLEHLO_STABLEHLOIMPORT_PASSES_TD
#define CEREBRASSTABLEHLO_STABLEHLOIMPORT_PASSES_TD

include "mlir/Pass/PassBase.td"

def StablehloToFabric : Pass<"stablehlo-to-fabric", "::mlir::ModuleOp"> {
  let summary =
      "Lower a StableHLO module to the CerebrasHLO Fabric dialect "
      "(DESIGN.md §3 — S0 covers identity only; broader patterns land in "
      "S1+).";
  let description = [{
    Walks the parsed StableHLO module (the `func.func @main` entry point we
    extract via the StablehloImport dialect's `allowUnknownOperations`) and
    emits a `fabric.program` containing one `fabric.rect` with the host
    boundary ops (`fabric.dist` per input, `fabric.collect` per output).

    The S0 pass only recognizes the literal identity function (`return
    %argN, ...` straight from block args, in input order). Anything richer
    is a loud-fail (DESIGN.md C3) — the pattern matchers for elementwise +
    dot_general + attention land in later phases.

    `fabric-dims` sets the wafer dims attribute on the emitted `fabric.
    program`. The simulator default ([11, 6]) matches CerebrasHLO's
    smallest test setup.
  }];
  let dependentDialects = ["::cerebrashlo::fabric::FabricDialect"];
  let options = [
    Option<"fabricDimsStr", "fabric-dims", "std::string",
           /*default=*/"\"11,6\"",
           "Wafer fabric dims as comma-separated [W,H]. "
           "Sets the `dims` attribute of the emitted fabric.program.">,
    Option<"loweringMode", "lowering", "std::string",
           /*default=*/"\"\"",
           "Which lowering to use: `patterns` (the op-by-op and fused-"
           "pattern kernels), `generic` (per-result straight-line CSL "
           "regions), or `auto` (patterns first, generic when they reject "
           "the program). Empty means $CEREBRASSTABLEHLO_LOWERING, else "
           "`auto`.">,
  ];
}

#endif // CEREBRASSTABLEHLO_STABLEHLOIMPORT_PASSES_TD
