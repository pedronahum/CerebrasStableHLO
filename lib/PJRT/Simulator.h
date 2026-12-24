//===- Simulator.h - PJRT plugin's simulator-backend hooks ------*- C++ -*-===//
//
// Bridges the PJRT plugin's Compile/Execute paths to the cslc + SdkRuntime
// chain when `CEREBRASSTABLEHLO_BACKEND=simulator` is set. Both functions
// shell out to subprocesses:
//
//   - Compile: cerebrasstablehlo-translate (host) + cslc_driver.py (inside
//     the cs_sdk Lima VM).
//   - Execute: simulator_run.py (inside the VM, via cs_python), with raw
//     f32 .bin files for inputs/outputs.
//
// On success Compile populates an opaque artifact descriptor the Execute
// path consumes; on failure both functions return a typed error string the
// PJRT plugin surfaces to JAX.
//===----------------------------------------------------------------------===//
#ifndef CEREBRASSTABLEHLO_PJRT_SIMULATOR_H
#define CEREBRASSTABLEHLO_PJRT_SIMULATOR_H

#include <cstdint>
#include <string>
#include <vector>

namespace cerebrasstablehlo {
namespace simulator {

/// True when the env var `CEREBRASSTABLEHLO_BACKEND` selects the simulator.
bool backendEnabled();

/// Timing instrumentation (KNOWN_ISSUES §5): when CEREBRASSTABLEHLO_TIMING_LOG
/// names a file, every simulator compile / execute (and the plugin's
/// bytecode-to-text conversion) appends one JSON line to it. Off otherwise.
bool timingEnabled();
/// Seconds since the epoch (wall clock, sub-millisecond).
double nowSeconds();
/// Appends `jsonLine` plus a newline to the timing log (no-op when off).
void timingAppend(const std::string &jsonLine);

/// Metadata about one host-visible buffer (input or output) extracted
/// from the artifact's manifest.json. The Execute path uses this to map
/// PJRT_Buffer slots to the named symbols cslc emitted.
struct BufferSpec {
  std::string name;
  std::vector<int64_t> shape;
  std::string hostDtype;  // "f32" for now
  int pe_x = 0;
  int pe_y = 0;
};

/// What Compile attaches to the LoadedExecutable for Execute to read.
struct Artifact {
  /// Directory the cslc driver wrote (contains bin/, east/, west/, out.json).
  std::string artifactDir;
  /// manifest.json's absolute path.
  std::string manifestPath;
  /// Per-input / per-output metadata extracted from manifest.json.
  std::vector<BufferSpec> inputs;
  std::vector<BufferSpec> outputs;
  /// Launch function (manifest's "launch" — usually "main").
  std::string launch;
  /// Tier-2 captured-constant metadata (from jax_meta.json):
  ///   `numJaxInputs` = number of `in<i>` entries that come from JAX
  ///   (the rest are pre-baked captured constants whose bytes live in
  ///   `<cslDir>/constants/in<idx>.bin`).
  ///   `capturedConstIdxs` lists those captured indices so Execute can
  ///   look up the right `.bin` file.
  int numJaxInputs = -1;
  std::vector<int> capturedConstIdxs;
  /// Host-visible dtype ("f32" / "i32" / "pred") and shape of every JAX
  /// argument and result, from jax_meta.json. Written by the generic
  /// lowering, which keeps tensors flat on the device and booleans as
  /// 32-bit words; empty for pattern-lowered artifacts (f32 throughout,
  /// manifest shapes).
  std::vector<BufferSpec> jaxInputs;
  std::vector<BufferSpec> jaxOutputs;
  /// Directory holding `manifest.json` and `constants/in<idx>.bin`:
  /// the per-run CSL output dir written by cerebrasstablehlo-translate,
  /// or — when the compile published into the cslc cache — the cache's
  /// sidecar entry `<cache>/meta/<key>` with copies of the same files
  /// (KNOWN_ISSUES §5).
  std::string cslDir;
  /// Content key of the compiled artifact (cslc cache, KNOWN_ISSUES §5);
  /// empty with the cache off.
  std::string contentKey;
  /// Directory under which Execute picks its working directory
  /// (`<execRoot>/sim/exec_<pid>_<n>`): the build root when the compile
  /// published into the cache (its per-run directory is deleted at
  /// compile time), the per-run compile directory otherwise. Empty
  /// means "parent of cslDir" (artifacts built before this field).
  std::string execRoot;
};

/// Compile a StableHLO MLIR module to a cslc artifact.
/// `mlirSource` is the textual MLIR (already converted from VHLO bytecode
/// upstream by `bytecode_to_text.py`).
/// `buildRoot` is a writable directory under the repo (we pick a per-
/// invocation subdir from it). Path must be visible inside the Lima VM.
/// On success, populates `out`. On failure, returns a non-empty error.
/// The cslc cache's directory for `buildRoot` ("" when the cache is off;
/// CEREBRASSTABLEHLO_CSLC_CACHE).
std::string cacheRoot(const std::string &buildRoot);

/// The repository root, derived from the calling binary's own path
/// (dladdr) by walking up until the source-tree marker
/// (lib/PJRT/Simulator.h) is found. Works for both the plugin dylib and
/// the cerebrasstablehlo-sim-compile tool. "" when unknown — callers
/// should then require the relevant env var (CEREBRASSTABLEHLO_REPO_PARENT
/// / CEREBRASSTABLEHLO_BUILD_ROOT) with a loud error instead of falling
/// back to a hardcoded path.
std::string repoRootFromBinary();

/// SHA-256 of the length-prefixed `parts`, as hex.
std::string contentHash(const std::vector<std::string> &parts);

std::string compile(const std::string &mlirSource,
                    const std::string &buildRoot, Artifact &out);

/// Run the artifact with `inputs[i]` as raw f32 bytes for `art.inputs[i]`.
/// Returns `outputs[i]` as raw f32 bytes (sized to match
/// `art.outputs[i].shape`). On failure, returns a non-empty error.
std::string execute(const Artifact &art,
                    const std::vector<std::vector<uint8_t>> &inputs,
                    std::vector<std::vector<uint8_t>> &outputs);

} // namespace simulator
} // namespace cerebrasstablehlo

#endif
