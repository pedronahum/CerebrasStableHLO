"""CerebrasStableHLO PJRT plugin for JAX.

Registers CerebrasStableHLO as a JAX backend. The plugin compiles StableHLO
bytecode through CerebrasHLO's Fabric dialect and runs it on the Cerebras
Wafer-Scale Engine via the SDK's SdkRuntime (simulator or real device).

Ported from MetalHLO's `python/jax_plugins/metalhlo/__init__.py` — same
structure, name swaps and a `.so` instead of `.dylib` for the Linux build
that runs inside the `cs_sdk` Lima VM.
"""

__version__ = "0.0.1"

import os
import sys
import jax._src.xla_bridge as xb
import jaxlib.xla_client as xla_client


_PLUGIN_NAME = "cerebrasstablehlo"


def initialize():
    """Register the CerebrasStableHLO plugin with JAX's PJRT backend system."""
    # The compiled plugin shells out to a Python helper to deserialize VHLO
    # bytecode into MLIR text (DESIGN.md C5). Pin the helper interpreter to
    # the one running JAX (same venv), and point at the bytecode_to_text.py
    # script that lives alongside this file.
    os.environ.setdefault("CEREBRASSTABLEHLO_PYTHON", sys.executable)
    os.environ.setdefault(
        "CEREBRASSTABLEHLO_BYTECODE_TO_TEXT",
        os.path.join(os.path.dirname(__file__), "bytecode_to_text.py"),
    )

    if xla_client.pjrt_plugin_loaded(_PLUGIN_NAME):
        return

    plugin_dir = os.path.dirname(__file__)
    # plugin_dir = .../python/jax_plugins/cerebrasstablehlo, so the repo root
    # is three levels up.
    repo_root_guess = os.path.abspath(
        os.path.join(plugin_dir, "..", "..", ".."))

    # The CMake build emits the dylib in lib/PJRT/ relative to the build dir.
    # .dylib on macOS; .so on Linux (the Lima VM where the SDK runs).
    # CMake install() places it at <prefix>/lib/PJRT/ (see lib/PJRT/CMakeLists.txt).
    candidates = []
    env_path = os.environ.get("CEREBRASSTABLEHLO_PLUGIN_PATH")
    if env_path:
        candidates.append(env_path)
    for ext in ("so", "dylib"):
        candidates.extend([
            # When the dylib is installed alongside the package itself.
            os.path.join(plugin_dir, f"libPJRTCerebrasStableHLO.{ext}"),
            # CMake install() layout: <prefix>/lib/PJRT/ (repo_root_guess
            # resolves to <prefix> when the package is installed).
            os.path.join(repo_root_guess, "lib", "PJRT",
                         f"libPJRTCerebrasStableHLO.{ext}"),
            # Standard out-of-source build output.
            os.path.join(repo_root_guess, "build", "lib", "PJRT",
                         f"libPJRTCerebrasStableHLO.{ext}"),
            # Older / alternate layout.
            os.path.join(repo_root_guess, "build", "lib",
                         f"libPJRTCerebrasStableHLO.{ext}"),
        ])

    library_path = None
    for path in candidates:
        resolved = os.path.realpath(path)
        if os.path.isfile(resolved):
            library_path = resolved
            break

    if library_path is None:
        raise RuntimeError(
            "Could not find libPJRTCerebrasStableHLO.{so,dylib}. "
            "Build the project first ("
            "cmake -G Ninja -B build && cmake --build build), "
            "or set CEREBRASSTABLEHLO_PLUGIN_PATH to the plugin location."
        )

    xb.register_plugin(
        _PLUGIN_NAME,
        priority=500,
        library_path=library_path,
        options=None,
    )
