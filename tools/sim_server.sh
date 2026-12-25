#!/bin/bash
# usage: sim_server.sh start|stop|status [port]
# The long-lived simulator runner inside the Lima VM
# (python/jax_plugins/cerebrasstablehlo/simulator_server.py; KNOWN_ISSUES §5).
# Point the plugin at it with CEREBRASSTABLEHLO_SIM_SERVER=<port> (default
# port 47110); without a server listening there the plugin falls back to one
# `limactl shell` per execute. Restart it after changing simulator_run.py or
# the CerebrasHLO runtime: it imports them once.
#
# Optional shared-secret auth: export CEREBRASSTABLEHLO_SIM_SERVER_TOKEN on
# the Mac before `start`; the plugin sends it with each request and the
# server rejects requests that do not carry it. cs_python runs the server
# inside an Apptainer container with a clean environment (singularity -C),
# so the secret travels as a 0600 file on the shared mount passed via
# --token-file (argv would be visible in the VM's ps; env would be
# scrubbed), not as an environment variable.
set -u
cmd=${1:-status}
port=${2:-${CEREBRASSTABLEHLO_SIM_SERVER:-47110}}
vm=${CEREBRASSTABLEHLO_VM:-cs_sdk}
parent=${CEREBRASSTABLEHLO_REPO_PARENT:-$(cd "$(dirname "$0")/../.." && pwd)}
log=/tmp/cerebrasstablehlo-sim-server-$port.log
pid_file=/tmp/cerebrasstablehlo-sim-server-$port.pid
token_file="$parent/CerebrasStableHLO/build/sim_server_token_$port"
pat="[s]imulator_server.py --port $port"  # [s]: pgrep must not match its own shell
# Shell-escape the values interpolated into the bash -lc/-c strings below
# (paths and ports are untrusted input at this boundary).
printf -v parent_q '%q' "$parent"
printf -v port_q '%q' "$port"
printf -v log_q '%q' "$log"
printf -v pid_file_q '%q' "$pid_file"

# Read the PID from the PID file (inside the VM) and verify the process is
# alive and matches our server pattern. Returns the PID on success, nothing
# on failure. Falls back to pgrep if no PID file exists (backward compat
# with servers started before the PID file was introduced).
server_pid() {
  local pid=""
  # Try PID file first
  pid=$(limactl shell "$vm" -- cat "$pid_file" 2>/dev/null | tr -d '[:space:]')
  if [[ -n "$pid" ]] && limactl shell "$vm" -- kill -0 "$pid" 2>/dev/null; then
    # Verify it's actually our server (not a recycled PID)
    if limactl shell "$vm" -- ps -p "$pid" -o args= 2>/dev/null | grep -q "simulator_server.py --port $port"; then
      echo "$pid"
      return 0
    fi
    # PID file is stale (recycled PID) — remove it
    limactl shell "$vm" -- rm -f "$pid_file" 2>/dev/null
  fi
  # Fallback: pgrep (for servers started before PID file existed)
  pid=$(limactl shell "$vm" -- pgrep -f "$pat" 2>/dev/null | head -1)
  if [[ -n "$pid" ]]; then
    echo "$pid"
    return 0
  fi
  return 1
}

running() { server_pid >/dev/null 2>&1; }

case $cmd in
  start)
    if running; then
      echo "already running on port $port"; exit 0
    fi
    server_args=""
    if [[ -n "${CEREBRASSTABLEHLO_SIM_SERVER_TOKEN:-}" ]]; then
      if ! ( umask 077; printf '%s' "$CEREBRASSTABLEHLO_SIM_SERVER_TOKEN" > "$token_file" ); then
        echo "cannot write token file $token_file"; exit 1
      fi
      printf -v token_file_q '%q' "$token_file"
      server_args="--token-file $token_file_q"
    fi
    # cs_python scrubs the environment (singularity -C), so server-side
    # tuning travels as arguments translated from the Mac-side env vars.
    if [[ -n "${CEREBRASSTABLEHLO_SIM_SERVER_READ_TIMEOUT:-}" ]]; then
      printf -v rt_q '%q' "$CEREBRASSTABLEHLO_SIM_SERVER_READ_TIMEOUT"
      server_args="$server_args --read-timeout $rt_q"
    fi
    if [[ -n "${CEREBRASSTABLEHLO_SIM_SERVER_EXEC_TIMEOUT:-}" ]]; then
      printf -v et_q '%q' "$CEREBRASSTABLEHLO_SIM_SERVER_EXEC_TIMEOUT"
      server_args="$server_args --exec-timeout $et_q"
    fi
    if [[ -n "${CEREBRASSTABLEHLO_SIM_SERVER_ALLOW_ROOTS:-}" ]]; then
      printf -v ar_q '%q' "$CEREBRASSTABLEHLO_SIM_SERVER_ALLOW_ROOTS"
      server_args="$server_args --allow-roots $ar_q"
    fi
    # setsid -f: the server leaves the ssh session, so limactl returns.
    limactl shell "$vm" -- bash -lc "cd $parent_q && setsid -f cs_python \
      CerebrasStableHLO/python/jax_plugins/cerebrasstablehlo/simulator_server.py \
      --port $port_q $server_args > $log_q 2>&1 < /dev/null"
    # Lima's forwarder on the Mac may accept before (or after) the server
    # listens: check inside the VM.
    for _ in $(seq 1 60); do
      if limactl shell "$vm" -- bash -c "(exec 3<>/dev/tcp/127.0.0.1/$port_q) 2>/dev/null"; then
        # Capture the server's PID into the PID file for precise stop/status.
        pid=$(limactl shell "$vm" -- pgrep -f "$pat" 2>/dev/null | head -1)
        if [[ -n "$pid" ]]; then
          limactl shell "$vm" -- bash -c "echo $pid > $pid_file_q"
        fi
        echo "listening on 127.0.0.1:$port (log in the VM: $log)"
        if [[ -z "${CEREBRASSTABLEHLO_SIM_SERVER_TOKEN:-}" ]]; then
          echo "note: no CEREBRASSTABLEHLO_SIM_SERVER_TOKEN set — the server accepts any local request (paths confined to $parent and /tmp). Export it before start to require auth."
        fi
        exit 0
      fi
      sleep 0.5
    done
    echo "server did not come up; its log:"; limactl shell "$vm" -- cat "$log"; exit 1 ;;
  stop)
    pid=$(server_pid)
    if [[ -n "$pid" ]]; then
      # Kill by exact PID, not pkill -f pattern (avoids killing unrelated
      # processes that happen to match the pattern).
      limactl shell "$vm" -- kill "$pid" 2>/dev/null
      for _ in $(seq 1 20); do
        limactl shell "$vm" -- kill -0 "$pid" 2>/dev/null || break
        sleep 0.5
      done
      # Force-kill if still alive after graceful timeout
      if limactl shell "$vm" -- kill -0 "$pid" 2>/dev/null; then
        limactl shell "$vm" -- kill -9 "$pid" 2>/dev/null
      fi
      limactl shell "$vm" -- rm -f "$pid_file" 2>/dev/null
      rm -f "$token_file"
      echo stopped
    else
      echo "not running"
    fi ;;
  status)
    pid=$(server_pid)
    if [[ -n "$pid" ]]; then
      echo "running on port $port (pid $pid)"
    else
      echo "not running on port $port"; exit 1
    fi ;;
  *) echo "usage: $0 start|stop|status [port]"; exit 2 ;;
esac
