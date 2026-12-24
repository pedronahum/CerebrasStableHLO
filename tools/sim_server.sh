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
pat="[s]imulator_server.py --port $port"  # [s]: pgrep must not match its own shell
# Shell-escape the values interpolated into the bash -lc/-c strings below
# (paths and ports are untrusted input at this boundary).
printf -v parent_q '%q' "$parent"
printf -v port_q '%q' "$port"
printf -v log_q '%q' "$log"
running() { limactl shell "$vm" -- pgrep -f "$pat" >/dev/null 2>&1; }
case $cmd in
  start)
    if running; then
      echo "already running on port $port"; exit 0
    fi
    # setsid -f: the server leaves the ssh session, so limactl returns.
    limactl shell "$vm" -- bash -lc "cd $parent_q && setsid -f cs_python \
      CerebrasStableHLO/python/jax_plugins/cerebrasstablehlo/simulator_server.py \
      --port $port_q > $log_q 2>&1 < /dev/null"
    # Lima's forwarder on the Mac may accept before (or after) the server
    # listens: check inside the VM.
    for _ in $(seq 1 60); do
      if limactl shell "$vm" -- bash -c "(exec 3<>/dev/tcp/127.0.0.1/$port_q) 2>/dev/null"; then
        echo "listening on 127.0.0.1:$port (log in the VM: $log)"; exit 0
      fi
      sleep 0.5
    done
    echo "server did not come up; its log:"; limactl shell "$vm" -- cat "$log"; exit 1 ;;
  stop)
    if limactl shell "$vm" -- pkill -f "$pat"; then
      for _ in $(seq 1 20); do running || break; sleep 0.5; done
      echo stopped
    else
      echo "not running"
    fi ;;
  status)
    if running; then
      echo "running on port $port"
    else
      echo "not running on port $port"; exit 1
    fi ;;
  *) echo "usage: $0 start|stop|status [port]"; exit 2 ;;
esac
