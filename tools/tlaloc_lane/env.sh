# Shared paths for the tlaloc-lane scripts. Override any of them in the environment.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CSH=${CSH:-$(cd "$HERE/../.." && pwd)}                       # CerebrasStableHLO checkout
TLALOC=${TLALOC:-$(cd "$CSH/.." && pwd)/tlaloc}             # sibling tlaloc checkout
WORK=${TLALOC_LANE_WORK:-$HOME/.cache/tlaloc-cerebras-lane}  # corpus, generic text, results
mkdir -p "$WORK"
export JAVA_HOME=${JAVA_HOME:-$(/usr/libexec/java_home -v 21)}
