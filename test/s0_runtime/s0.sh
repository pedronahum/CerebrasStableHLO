#!/usr/bin/env bash
# S0 end-to-end orchestrator (DESIGN.md §6 phase S0).
#
# Drives a StableHLO identity .mlir through the entire chain:
#   1. cerebrasstablehlo-translate  -> CSL source (host side)
#   2. cslc                         -> compiled artifact (inside Lima VM)
#   3. cs_python run_identity.py    -> simulator round-trip + verify
#
# Mirrors CerebrasHLO/examples/p1_gemm/p1.sh in structure; the only host
# step is cerebrasstablehlo-translate, the rest happens inside the
# `cs_sdk` Lima VM (only place where `cslc` and the Cerebras SDK Python
# bindings resolve).
set -euo pipefail

REPO_PARENT="${REPO_PARENT:-/Users/pedro/programming}"
THIS_REPO="${REPO_PARENT}/CerebrasStableHLO"
TRANSLATE="${THIS_REPO}/build/bin/cerebrasstablehlo-translate"
VM="${CS_VM:-cs_sdk}"
INPUT_MLIR="${1:-${THIS_REPO}/test/StablehloToFabric/identity.mlir}"
OUT_NAME="${2:-s0_identity}"
# Optional --reference formula for kernel='pipeline' verification —
# pass as REFERENCE=... in the environment, evaluated inside the
# cs_python container with in0/in1/... in scope. Example:
#   REFERENCE='((in0 + in1) * in2).ravel()' bash s0.sh chain.mlir s1_chain
REFERENCE="${REFERENCE:-}"
CSL_DIR="${THIS_REPO}/build/s0_csl/${OUT_NAME}"

mkdir -p "${CSL_DIR}"

echo "[s0] step 1/3: StableHLO -> Fabric -> CSL"
echo "      input:  ${INPUT_MLIR}"
echo "      output: ${CSL_DIR}"
"${TRANSLATE}" "${INPUT_MLIR}" -o "${CSL_DIR}"

# Read the fabric_dims / fabric_offsets the emitter wrote into manifest.json
# so cslc is invoked with the values the device side was built against.
MANIFEST="${CSL_DIR}/manifest.json"
FAB_DIMS=$(python3 -c "import json; m=json.load(open('${MANIFEST}')); print(','.join(map(str, m['fabric_dims'])))")
FAB_OFFS=$(python3 -c "import json; m=json.load(open('${MANIFEST}')); print(','.join(map(str, m['fabric_offsets'])))")

echo "[s0] step 2/3: cslc (inside ${VM})"
echo "      --fabric-dims=${FAB_DIMS}  --fabric-offsets=${FAB_OFFS}"
limactl shell "${VM}" -- bash -lc "cd '${REPO_PARENT}' && \
  python3 CerebrasHLO/runtime/cerebrashlo/cslc_driver.py \
    --source-dir '${CSL_DIR}' --top layout.csl --out out \
    --arch wse3 --fabric-dims '${FAB_DIMS}' --fabric-offsets '${FAB_OFFS}' \
    --channels 1"

echo "[s0] step 3/3: run + verify (cs_python inside ${VM})"
REF_ARG=""
if [[ -n "${REFERENCE}" ]]; then
  REF_ARG="--reference '${REFERENCE}'"
fi
limactl shell "${VM}" -- bash -lc "cd '${REPO_PARENT}' && \
  cs_python CerebrasStableHLO/test/s0_runtime/run_program.py \
    --artifact '${CSL_DIR}/out' --manifest '${CSL_DIR}/manifest.json' \
    ${REF_ARG}"

echo "[s0] done."
