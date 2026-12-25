#!/usr/bin/env python3
"""Convert MLIR bytecode, or pretty-printed MLIR text, (stdin) to generic-form MLIR text (stdout).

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
    data = sys.stdin.buffer.read()
    from jax._src.interpreters.mlir import make_ir_context
    from jaxlib.mlir._mlir_libs import _stablehlo

    ctx = make_ir_context()
    if data[:4] == b"ML\xefR":
        # VHLO portable artifact (what JAX serializes).
        module = _stablehlo.deserialize_portable_artifact(ctx, data)
    else:
        # MLIR text in the dialects' custom (pretty) syntax, as a frontend
        # that emits StableHLO text directly (e.g. Tlaloc) sends it. Parse
        # it with JAX's registered stablehlo/chlo/sdy dialects so the
        # generic-form print below works the same way.
        from jaxlib.mlir import ir
        module = ir.Module.parse(data.decode("utf-8"), context=ctx)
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
    # Strip SDY sharding mesh declarations and annotations (v1: single device).
    # JAX 0.10+ emits these even for single-device single-replica programs.
    # We accept the generic-op form (`"sdy.mesh"() <{...}> : () -> ()`) and
    # the parsed form (`sdy.mesh @name = <...>`) as separate regexes.
    text = re.sub(
        r'^\s*"sdy\.mesh"\(\)\s*<\{[^}]*\}>\s*:\s*\(\)\s*->\s*\(\)\s*$',
        "", text, flags=re.MULTILINE
    )
    text = re.sub(
        r"^\s*sdy\.mesh\s+@\S+\s*=\s*<[^>]*>\s*$", "", text, flags=re.MULTILINE
    )
    # C3 loud-fail: detect non-identity sharding before stripping. Identity
    # (replicated) sharding is a no-op on a single device; anything else
    # silently changes semantics and must be rejected, not stripped.
    # A replicated sharding looks like #sdy.sharding<@mesh, [{}, {}, ...]>
    # (empty per-dimension sharding lists). Any non-empty dimension list
    # means real sharding.
    for m in re.finditer(r"#sdy\.sharding<[^>]*>", text):
        s = m.group(0)
        # Extract the per-dimension sharding lists [{...}, {...}, ...]
        # Non-empty inner dicts mean non-identity sharding.
        inner = re.findall(r"\{([^}]*)\}", s)
        for dim_sharding in inner:
            if dim_sharding.strip():
                sys.stderr.write(
                    "error: non-identity sdy.sharding detected: " + s + "\n"
                    "CerebrasStableHLO v1 is single-device (DESIGN.md C6); "
                    "pjit/shard_map with real sharding is not supported.\n"
                )
                sys.exit(1)
    # `{sdy.sharding = #sdy.sharding<...>}` standalone (e.g. as a list entry
    # in arg_attrs/res_attrs) → `{}` so the list arity is preserved. Empty
    # string would leave `[, , ]` which fails the MLIR parser.
    text = re.sub(r"\{sdy\.sharding\s*=\s*#sdy\.sharding<[^>]*>\}", "{}", text)
    # Same attribute as a key inside a larger dict — drop the entry along
    # with any leading or trailing comma.
    text = re.sub(r",\s*sdy\.sharding\s*=\s*#sdy\.sharding<[^>]*>", "", text)
    text = re.sub(
        r"sdy\.sharding\s*=\s*#sdy\.sharding<[^>]*>\s*,?\s*", "", text)
    # C3 loud-fail: detect non-default precision before stripping. The
    # default is DEFAULT; HIGHEST/HIGH would silently change numerics if
    # stripped. In generic op form the values appear as enum attributes:
    #   precision_config = [#stablehlo<precision DEFAULT>, ...]
    # or as plain strings in the pretty form:
    #   precision_config = ["DEFAULT", "DEFAULT"]
    def _check_precision(attr_name, match):
        for raw in match.group(1).split(","):
            v = raw.strip()
            # Enum form: #stablehlo<precision DEFAULT> → DEFAULT
            em = re.match(r"#stablehlo<precision\s+(\w+)>", v)
            if em:
                v = em.group(1)
            else:
                v = v.strip('"')
            if v and v != "DEFAULT":
                sys.stderr.write(
                    f"error: non-default dot precision '{v}' detected\n"
                    "CerebrasStableHLO does not implement precision_config; "
                    "only DEFAULT is supported (DESIGN.md C3 loud-fail).\n"
                )
                sys.exit(1)
    for m in re.finditer(r"precision_config\s*=\s*\[([^\]]*)\]", text):
        _check_precision("precision_config", m)
    for m in re.finditer(r"(?<!config_)precision\s*=\s*\[([^\]]*)\]", text):
        _check_precision("precision", m)
    # Strip precision_config (not relevant for our compile path)
    text = re.sub(r",\s*precision_config\s*=\s*\[[^\]]*\]", "", text)
    text = re.sub(r",\s*precision\s*=\s*\[[^\]]*\]", "", text)

    # Expand stablehlo.convolution's dimension_numbers from the
    # `#stablehlo.conv<[b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f]>` form into
    # the individual i64 + array<i64: ...> attributes the analyzer reads.
    # Done before the generic #stablehlo.NAME<...> → {...} rewrite below
    # because the conv form isn't a valid dict literal.
    def expand_conv_dn(m):
        i_lay = [s.strip() for s in m.group(1).split(",")]
        k_lay = [s.strip() for s in m.group(2).split(",")]
        o_lay = [s.strip() for s in m.group(3).split(",")]
        i_b = i_lay.index("b")
        i_f = i_lay.index("f")
        i_sp = [j for j, c in enumerate(i_lay) if c not in ("b", "f")]
        k_i = k_lay.index("i")
        k_o = k_lay.index("o")
        k_sp = [j for j, c in enumerate(k_lay) if c not in ("i", "o")]
        o_b = o_lay.index("b")
        o_f = o_lay.index("f")
        o_sp = [j for j, c in enumerate(o_lay) if c not in ("b", "f")]
        parts = [
            f"input_batch_dimension = {i_b} : i64",
            f"input_feature_dimension = {i_f} : i64",
            f"input_spatial_dimensions = array<i64: {', '.join(str(x) for x in i_sp)}>",
            f"kernel_input_feature_dimension = {k_i} : i64",
            f"kernel_output_feature_dimension = {k_o} : i64",
            f"kernel_spatial_dimensions = array<i64: {', '.join(str(x) for x in k_sp)}>",
            f"output_batch_dimension = {o_b} : i64",
            f"output_feature_dimension = {o_f} : i64",
            f"output_spatial_dimensions = array<i64: {', '.join(str(x) for x in o_sp)}>",
        ]
        return ", ".join(parts)
    text = re.sub(
        r"dimension_numbers\s*=\s*#stablehlo\.conv<\[([^\]]+)\]x\[([^\]]+)\]->\[([^\]]+)\]>",
        expand_conv_dn, text)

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
