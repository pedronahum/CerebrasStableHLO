"""A long-lived simulator runner (KNOWN_ISSUES §5, ROADMAP step 2).

Each simulator execute used to start `limactl shell`, Apptainer, Python,
numpy and the SDK afresh: 0.85 s before the simulator starts. This server
pays that once. It runs under `cs_python` inside the VM, in the common
parent of CerebrasHLO and CerebrasStableHLO (tools/sim_server.sh starts
it), imports everything, and listens on 127.0.0.1:<port>, which Lima
forwards to the Mac. The plugin (CEREBRASSTABLEHLO_SIM_SERVER=<port>)
sends one request per execute: a JSON line {"argv": [simulator_run.py
arguments], "token": <optional shared secret>}. The server forks; the
child runs simulator_run.main(argv) with its output in
<work-dir>/run.log and answers {"rc": <exit code>, "log": <that output
when rc != 0>}. One child per request: runs are isolated from each other
and may go in parallel (each in its own --work-dir).

Hardening (audit findings 6-7): the request line is bounded in size and
read time, so a client that connects and never sends (or sends without a
newline) cannot pin a forked child forever — 64 such children would
exhaust max_children and stop the server accepting runs. argv is
validated: argument count/length caps, and every path-valued option must
resolve inside the allowed roots, because the server writes run.log and
the simulator outputs at those paths — an unauthenticated caller must
not be able to point them anywhere on the filesystem. When a shared
secret is configured, every request must carry the same token (the
plugin sends it when the Mac-side CEREBRASSTABLEHLO_SIM_SERVER_TOKEN is
set; tools/sim_server.sh passes it to the server).

Configuration (command-line arguments, because cs_python runs this inside
an Apptainer container with a clean environment — singularity -C — so
environment variables do not survive; env vars are accepted as fallback
for runs outside the container):
  --token-file <path>   file holding the shared secret (whitespace-
                        trimmed); unreadable file = fail to start.
                        Env fallback: CEREBRASSTABLEHLO_SIM_SERVER_TOKEN.
  --read-timeout <s>    seconds to read the request line (default 30;
                        0 = off). Env fallback:
                        CEREBRASSTABLEHLO_SIM_SERVER_READ_TIMEOUT.
  --allow-roots <a:b>   extra allowed path prefixes, colon-separated
                        (default roots: the server's cwd and /tmp).
                        Env fallback: CEREBRASSTABLEHLO_SIM_SERVER_ALLOW_ROOTS.
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import signal
import socketserver
import sys
import time
import traceback

# Everything a run imports, imported once here (the forked children
# inherit it).
sys.path.insert(0, os.path.abspath("CerebrasHLO/runtime"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy  # noqa: E402,F401
import simulator_run  # noqa: E402
from cerebrashlo import sdk_runtime  # noqa: E402,F401

ROOT = os.path.realpath(os.getcwd())

MAX_LINE = 1 << 20  # request line cap (real requests are a few hundred bytes)
MAX_ARGV = 64       # argument count cap
MAX_ARG = 4096      # per-argument length cap
PATH_ARGS = ("--artifact", "--manifest", "--input-dir", "--output-dir",
             "--work-dir", "--timing-out")

# Set by main() before serve_forever(); forked children inherit them.
TOKEN = ""
READ_TIMEOUT = 30.0
EXEC_TIMEOUT = 3600.0  # per-run execution deadline (seconds; 0 = off)
ALLOWED_ROOTS = [ROOT, "/tmp"]


def _confined(path):
    """True when `path` is absolute and resolves inside an allowed root."""
    if not isinstance(path, str) or not os.path.isabs(path):
        return False
    rp = os.path.realpath(path)
    return any(rp == r or rp.startswith(r + os.sep) for r in ALLOWED_ROOTS)


def _validate_argv(argv):
    """Return an error string, or None when argv is safe to run.

    The server writes run.log and the simulator outputs at the path-valued
    options, so a caller must not be able to point them outside the
    allowed roots; the count/length caps bound resource use per request.
    Both `--opt value` and `--opt=value` forms are checked.
    """
    if not isinstance(argv, list) or not argv:
        return "argv must be a non-empty list"
    if len(argv) > MAX_ARGV:
        return "too many arguments"
    for a in argv:
        if not isinstance(a, str) or not a or len(a) > MAX_ARG:
            return "bad argument"
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in PATH_ARGS:
            if i + 1 >= len(argv):
                return a + " needs a value"
            if not _confined(argv[i + 1]):
                return a + " path outside allowed roots"
            i += 2
            continue
        key, eq, val = a.partition("=")
        if eq and key in PATH_ARGS and not _confined(val):
            return key + " path outside allowed roots"
        i += 1
    return None


def _path_arg(argv, name):
    """The value of a path option, in either `--opt v` or `--opt=v` form."""
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        key, eq, val = a.partition("=")
        if eq and key == name:
            return val
    return None


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        t0 = time.time()
        # Bound the read: a client that connects and never sends a line
        # must not pin a forked child forever.
        if READ_TIMEOUT > 0:
            self.connection.settimeout(READ_TIMEOUT)
        try:
            line = self.rfile.readline(MAX_LINE + 1)
        except TimeoutError:
            self._reply(2, "request read timeout")
            return
        except OSError:
            return  # client went away mid-request
        finally:
            try:
                self.connection.settimeout(None)
            except OSError:
                pass
        if not line:
            return  # clean EOF (e.g. the sim_server.sh status probe)
        if len(line) > MAX_LINE:
            self._reply(2, "request too large")
            return
        try:
            req = json.loads(line)
            argv = req["argv"]
            token = req.get("token", "")
        except (ValueError, KeyError, TypeError, AttributeError):
            self._reply(2, "bad request")
            return
        # Optional shared-secret auth, checked before anything else: when
        # a token is configured, every request must carry it.
        # compare_digest avoids a timing oracle.
        if TOKEN and not hmac.compare_digest(str(token), TOKEN):
            self._reply(2, "unauthorized")
            return
        err = _validate_argv(argv)
        if err:
            self._reply(2, err)
            return
        # ACK handshake (Tier 1.4): tell the client the request was
        # received and validated BEFORE running the simulator. The client
        # uses this to distinguish "server never got the request" (safe
        # to fall back to direct execution) from "server accepted but did
        # not finish" (must NOT fall back — the child may still be writing
        # to the shared work directories).
        try:
            self.wfile.write(b"ACK\n")
            self.wfile.flush()
        except OSError:
            return  # client went away; nothing to run for
        work = _path_arg(argv, "--work-dir")
        if work:
            work = os.path.realpath(work)
        log_path = os.path.join(work or "/tmp", "run.log")
        rc = 1
        try:
            os.chdir(ROOT)
            fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(fd, 1)
            os.dup2(fd, 2)
            os.close(fd)
            # Per-run execution deadline: a simulator run that hangs (e.g.
            # cslc waiting on a lock) must not pin a forked child forever.
            # Best-effort: SIGALRM interrupts Python code between bytecodes;
            # a child blocked in a C extension may not respond until the C
            # call returns. The client-side CEREBRASSTABLEHLO_SERVER_TIMEOUT
            # is the hard backstop.
            if EXEC_TIMEOUT > 0:
                def _on_alarm(signum, frame):
                    raise TimeoutError("execution deadline exceeded")
                signal.signal(signal.SIGALRM, _on_alarm)
                signal.setitimer(signal.ITIMER_REAL, EXEC_TIMEOUT)
            try:
                rc = simulator_run.main(argv, t0=t0)
            finally:
                if EXEC_TIMEOUT > 0:
                    signal.setitimer(signal.ITIMER_REAL, 0)
        except TimeoutError:
            rc = 3
            try:
                with open(log_path, "a") as f:
                    f.write(f"\nEXEC TIMEOUT after {EXEC_TIMEOUT}s\n")
            except OSError:
                pass
        except SystemExit as e:
            rc = e.code if isinstance(e.code, int) else 1
        except BaseException:
            traceback.print_exc()
            rc = 1
        sys.stdout.flush()
        sys.stderr.flush()
        log = ""
        if rc != 0:
            try:
                with open(log_path, errors="replace") as f:
                    log = f.read()[-20000:]
            except OSError:
                pass
        self._reply(rc, log)

    def _reply(self, rc, log):
        try:
            self.wfile.write((json.dumps({"rc": rc, "log": log}) + "\n").encode())
            self.wfile.flush()
        except OSError:
            pass  # client went away; nothing left to report to


class Server(socketserver.ForkingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    # Children are reaped as they finish; keep up to this many at once.
    max_children = 64


def main() -> int:
    global TOKEN, READ_TIMEOUT, EXEC_TIMEOUT, ALLOWED_ROOTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=47110)
    ap.add_argument("--token-file", default=None,
                    help="file holding the shared secret requests must carry")
    ap.add_argument("--read-timeout", type=float, default=None,
                    help="seconds to read one request line (default 30; 0=off)")
    ap.add_argument("--exec-timeout", type=float, default=None,
                    help="seconds before a run is killed (default 3600; 0=off)")
    ap.add_argument("--allow-roots", default=None,
                    help="extra allowed path prefixes, colon-separated")
    args = ap.parse_args()

    # Token: --token-file wins; env var is the fallback for runs outside
    # the container. An unreadable token file fails the start (fail
    # closed) rather than silently running without auth.
    if args.token_file:
        try:
            with open(args.token_file) as f:
                TOKEN = f.read().rstrip("\r\n")
        except OSError as e:
            print(f"simulator server: cannot read token file "
                  f"{args.token_file}: {e}", file=sys.stderr, flush=True)
            return 1
    else:
        TOKEN = os.environ.get("CEREBRASSTABLEHLO_SIM_SERVER_TOKEN", "")

    if args.read_timeout is not None:
        READ_TIMEOUT = args.read_timeout
    else:
        try:
            READ_TIMEOUT = float(os.environ.get(
                "CEREBRASSTABLEHLO_SIM_SERVER_READ_TIMEOUT", "30"))
        except ValueError:
            READ_TIMEOUT = 30.0

    if args.exec_timeout is not None:
        EXEC_TIMEOUT = args.exec_timeout
    else:
        try:
            EXEC_TIMEOUT = float(os.environ.get(
                "CEREBRASSTABLEHLO_SIM_SERVER_EXEC_TIMEOUT", "3600"))
        except ValueError:
            EXEC_TIMEOUT = 3600.0

    extra = args.allow_roots
    if extra is None:
        extra = os.environ.get("CEREBRASSTABLEHLO_SIM_SERVER_ALLOW_ROOTS", "")
    ALLOWED_ROOTS = [ROOT, "/tmp"] + [os.path.realpath(r)
                                     for r in extra.split(":") if r]

    with Server(("127.0.0.1", args.port), Handler) as srv:
        print(f"simulator server: pid {os.getpid()} on 127.0.0.1:{args.port}, "
              f"root {ROOT}", flush=True)
        if TOKEN:
            print("simulator server: token auth ENABLED", flush=True)
        else:
            print("simulator server: no token set — any local process can "
                  "submit runs (paths confined to "
                  + ", ".join(ALLOWED_ROOTS) + "); set "
                  "CEREBRASSTABLEHLO_SIM_SERVER_TOKEN on the Mac before "
                  "`sim_server.sh start` to require auth", flush=True)
        print(f"simulator server: read timeout {READ_TIMEOUT}s, "
              f"exec timeout {EXEC_TIMEOUT}s, "
              f"allowed roots: {', '.join(ALLOWED_ROOTS)}", flush=True)
        srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
