"""Lit configuration for the CerebrasStableHLO regression tests.

Mirrors CerebrasHLO/test/lit.cfg.py. Discovers .mlir tests under this
directory and substitutes `cerebrasstablehlo-opt`, `FileCheck`, and `not`
from the build / Homebrew LLVM tool directories.
"""
import os

import lit.formats
from lit.llvm import llvm_config

config.name = "CerebrasStableHLO"
config.test_format = lit.formats.ShTest(not llvm_config.use_lit_shell)
config.suffixes = [".mlir"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(
    getattr(config, "cerebrasstablehlo_obj_root",
            os.path.join(os.path.dirname(__file__), "..", "build")),
    "test")

llvm_config.use_default_substitutions()

# Tool search path: prefer the build tree (where `cerebrasstablehlo-opt`
# lands) and the Homebrew LLVM bin (FileCheck / not). Both can be
# overridden by the cmake-generated site config.
tool_dirs = [
    getattr(config, "cerebrasstablehlo_tools_dir",
            os.path.join(os.path.dirname(__file__), "..", "build", "bin")),
    getattr(config, "llvm_tools_dir", "/opt/homebrew/opt/llvm/bin"),
]
tools = ["cerebrasstablehlo-opt", "FileCheck", "not"]
llvm_config.add_tool_substitutions(tools, tool_dirs)
