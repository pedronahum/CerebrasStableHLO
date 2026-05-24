//===- StablehloImportDialect.cpp - StableHLO import dialect --------------===//
#include "cerebrasstablehlo/Dialect/StablehloImport/IR/StablehloImport.h"

#include "mlir/Transforms/InliningUtils.h"

#include "cerebrasstablehlo/Dialect/StablehloImport/IR/StablehloImportDialect.cpp.inc"

using namespace cerebrasstablehlo::stablehloimport;

namespace {
// Permissive inliner interface: the stablehlo dialect here is a placeholder
// (we parse stablehlo.* ops generically), so we have no semantic info to
// reason about side-effects. JAX emits helper sub-functions (silu, gelu)
// that we want flattened into @main before pattern matching runs — so we
// unconditionally allow inlining for any op claimed by this dialect.
struct StablehloImportInlinerInterface : public mlir::DialectInlinerInterface {
  using mlir::DialectInlinerInterface::DialectInlinerInterface;
  bool isLegalToInline(mlir::Operation *, mlir::Region *, bool,
                       mlir::IRMapping &) const final {
    return true;
  }
  bool isLegalToInline(mlir::Region *, mlir::Region *, bool,
                       mlir::IRMapping &) const final {
    return true;
  }
  bool isLegalToInline(mlir::Operation *, mlir::Operation *,
                       bool) const final {
    return true;
  }
};
} // namespace

void StablehloImportDialect::initialize() {
  // StableHLO ops are parsed generically; we mirror only the dialect handle
  // so a textual stablehlo.* op resolves to a name. The --stablehlo-to-fabric
  // pass walks ops by name (DESIGN.md §3).
  allowUnknownOperations();
  addInterfaces<StablehloImportInlinerInterface>();
}
