#!/bin/bash
# usage: sim_server.sh start|stop|status [port]
# The long-lived simulator runner inside the Lima VM
# (python/jax_plugins/cerebrasstablehlo/simulator_server.py; KNOWN_ISSUES §5).
# Point the plugin at it with CEREBRASSTABLEHLO_SIM_SERVER=<port> (default
# port 47110); without a server listening there the plugin falls back to one
# `limactl shell` per execute. Restart it after changing simulator_run.py or
# the CerebrasHLO runtime: it imports them once.
set -u
cmd=${1:-status}
port=${2:-${CEREBRASSTABLEHLO_SIM_SERVER:-47110}}
vm=${CEREBRASSTABLEHLO_VM:-cs_sdk}
parent=${CEREBRASSTABLEHLO_REPO_PARENT:-$(cd "$(dirname "$0")/../.." && pwd)}
log=/tmp/cerebrasstablehlo-sim-server-$port.log
pat="simulator_server.py --port $port"
case $cmd in
  start)
    if (exec 3<>/dev/tcp/127.0.0.1/$port) 2>/dev/null; then
      echo "already running on port $port"; exit 0
    fi
    # setsid -f: the server leaves the ssh session, so limactl returns.
    limactl shell "$vm" -- bash -lc "cd '$parent' && setsid -f cs_python \
      CerebrasStableHLO/python/jax_plugins/cerebrasstablehlo/simulator_server.py \
      --port $port > $log 2>&1 < /dev/null"
    for _ in $(seq 1 60); do
      if (exec 3<>/dev/tcp/127.0.0.1/$port) 2>/dev/null; then
        echo "listening on 127.0.0.1:$port (log in the VM: $log)"; exit 0
      fi
      sleep 0.5
    done
    echo "server did not come up; its log:"; limactl shell "$vm" -- cat "$log"; exit 1 ;;
  stop)
    limactl shell "$vm" -- pkill -f "$pat" && echo stopped || echo "not running" ;;
  status)
    if (exec 3<>/dev/tcp/127.0.0.1/$port) 2>/dev/null; then
      echo "listening on 127.0.0.1:$port"
    else
      echo "not listening on 127.0.0.1:$port"; exit 1
    fi ;;
  *) echo "usage: $0 start|stop|status [port]"; exit 2 ;;
esac
