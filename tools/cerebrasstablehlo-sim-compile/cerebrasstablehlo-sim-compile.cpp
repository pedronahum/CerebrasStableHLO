//===- cerebrasstablehlo-sim-compile.cpp - simulator compile, no PJRT ----===//
//
// Runs the PJRT plugin's simulator compile (lib/PJRT/Simulator.cpp:
// translate, then cslc in the VM, through the content-addressed cslc
// cache) on one generic-form MLIR file. Used to fill the cache ahead of a
// test run, many programs at once (tools/tlaloc_lane/prewarm.sh). The same
// environment variables as the plugin apply (CEREBRASSTABLEHLO_CSLC_CACHE,
// CEREBRASSTABLEHLO_FABRIC_DIMS, ...).
//
// usage: cerebrasstablehlo-sim-compile <program.mlir> [build root]
// Prints the artifact directory and its content key; exit 1 on a compile
// error (printed to stderr).
//===----------------------------------------------------------------------===//
#include "../../lib/PJRT/Simulator.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

int main(int argc, char **argv) {
  if (argc < 2 || argc > 3) {
    std::fprintf(stderr, "usage: %s <program.mlir> [build root]\n", argv[0]);
    return 2;
  }
  std::ifstream in(argv[1]);
  if (!in) {
    std::fprintf(stderr, "cannot read %s\n", argv[1]);
    return 2;
  }
  std::stringstream ss;
  ss << in.rdbuf();
  std::string buildRoot;
  if (argc == 3)
    buildRoot = argv[2];
  else if (const char *e = std::getenv("CEREBRASSTABLEHLO_BUILD_ROOT"))
    buildRoot = e;
  else {
    // Default: <repo>/build derived from the binary's own path (was a
    // hardcoded /Users/pedro path).
    std::string root = cerebrasstablehlo::simulator::repoRootFromBinary();
    if (root.empty()) {
      std::fprintf(stderr,
                   "cerebrasstablehlo-sim-compile: cannot determine the "
                   "repository root from the binary path — pass the build "
                   "root as argv[2] or set CEREBRASSTABLEHLO_BUILD_ROOT\n");
      return 2;
    }
    buildRoot = root + "/build";
  }
  cerebrasstablehlo::simulator::Artifact art;
  std::string err =
      cerebrasstablehlo::simulator::compile(ss.str(), buildRoot, art);
  if (!err.empty()) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  std::printf("%s %s\n", art.artifactDir.c_str(), art.contentKey.c_str());
  return 0;
}
