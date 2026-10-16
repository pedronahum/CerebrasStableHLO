"""A long-lived simulator runner (KNOWN_ISSUES §5, ROADMAP step 2).

Each simulator execute used to start `limactl shell`, Apptainer, Python,
numpy and the SDK afresh: 0.85 s before the simulator starts. This server
pays that once. It runs under `cs_python` inside the VM, in the common
parent of CerebrasHLO and CerebrasStableHLO (tools/sim_server.sh starts
it), imports everything, and listens on 127.0.0.1:<port>, which Lima
forwards to the Mac. The plugin (CEREBRASSTABLEHLO_SIM_SERVER=<port>)
sends one request per execute: a JSON line {"argv": [simulator_run.py
arguments]}. The server forks; the child runs simulator_run.main(argv) with
its output in <work-dir>/run.log and answers {"rc": <exit code>, "log":
<that output when rc != 0>}. One child per request: runs are isolated from
each other and may go in parallel (each in its own --work-dir).
"""
from __future__ import annotations

import argparse
import json
import os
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

ROOT = os.getcwd()


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        t0 = time.time()
        line = self.rfile.readline()
        try:
            argv = json.loads(line)["argv"]
        except (ValueError, KeyError, TypeError):
            self._reply(2, "bad request")
            return
        work = None
        if "--work-dir" in argv:
            work = argv[argv.index("--work-dir") + 1]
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
            rc = simulator_run.main(argv, t0=t0)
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
        self.wfile.write((json.dumps({"rc": rc, "log": log}) + "\n").encode())
        self.wfile.flush()


class Server(socketserver.ForkingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    # Children are reaped as they finish; keep up to this many at once.
    max_children = 64


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=47110)
    args = ap.parse_args()
    with Server(("127.0.0.1", args.port), Handler) as srv:
        print(f"simulator server: pid {os.getpid()} on 127.0.0.1:{args.port}, "
              f"root {ROOT}", flush=True)
        srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
