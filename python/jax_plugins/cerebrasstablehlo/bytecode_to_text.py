#!/usr/bin/env python3
"""Convert MLIR bytecode (stdin) to MLIR text (stdout).

Used by the CerebrasStableHLO PJRT plugin to deserialize VHLO portable
artifacts that JAX hands us. Calls JAX's own deserializer (so we always
match the JAX-side stablehlo version) and strips JAX-specific annotations
the CerebrasStableHLO parser doesn't understand.

Ported from MetalHLO's `bytecode_to_text.py`. The textual rewrites below
are reused as-is; some of them (e.g. sharding stripping) are required for
v1 single-device mode (DESIGN.md C6). Add new ones as JAX outputs new
annotations.
"""
import re
import sys


def main():
    bytecode = sys.stdin.buffer.read()
    from jax._src.interpreters.mlir import make_ir_context
    from jaxlib.mlir._mlir_libs import _stablehlo

    ctx = make_ir_context()
    module = _stablehlo.deserialize_portable_artifact(ctx, bytecode)
    # Print in generic operation form so unregistered-dialect ops parse
    # through allowUnknownOperations() on our side.
    text = module.operation.get_asm(print_generic_op_form=True)

    # Strip module attributes
    text = re.sub(r"(module @\S+)\s+attributes\s+\{[^}]*\}", r"\1", text)
    # Strip 'public' visibility
    text = text.replace("func.func public ", "func.func ")
    # Strip result annotations. Generic form uses res_attrs = [{...}, ...]
    # with one entry per function result — replace each `{jax.* = "..."}`
    # with an empty `{}` so the entry count survives.
    text = re.sub(r'\{jax\.\w+\s*=\s*"[^"]*"\}', "{}", text)
    # Strip SDY sharding mesh declarations and annotations (v1: single device)
    text = re.sub(
        r"^\s*sdy\.mesh\s+@\S+\s*=\s*<[^>]*>\s*$", "", text, flags=re.MULTILINE
    )
    text = re.sub(r"\{sdy\.sharding\s*=\s*#sdy\.sharding<[^>]*>\}", "", text)
    # Strip precision_config (not relevant for our compile path)
    text = re.sub(r",\s*precision_config\s*=\s*\[[^\]]*\]", "", text)
    text = re.sub(r",\s*precision\s*=\s*\[[^\]]*\]", "", text)

    # Convert StableHLO typed struct attributes (#stablehlo.NAME<INNER>) to
    # plain dict attributes ({INNER}). The dialect provides no attribute
    # parsing hook in our context, so we strip the type wrapper and let the
    # generic MLIR parser handle the inner contents as a regular dict.
    # Handles balanced angle brackets via repeated substitution.
    prev = None
    while prev != text:
        prev = text
        text = re.sub(
            r"#stablehlo\.[\w]+<([^<>]*)>", r"{\1}", text)
    # Enum-style typed attrs (#stablehlo<comparison_direction LT> etc.) —
    # convert to a plain string literal so the dict around them parses.
    text = re.sub(r"#stablehlo<\w+\s+(\w+)>", r'"\1"', text)

    # Clean up extra whitespace
    text = re.sub(r"\n\s*\n\s*\n", "\n\n", text)

    sys.stdout.write(text)


if __name__ == "__main__":
    main()
