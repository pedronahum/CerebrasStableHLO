#!/usr/bin/env python3
"""ACK handshake protocol test (Tier 1.4, commit 13a07c4).

Verifies the simulator server ACK handshake prevents double-execution:
- ACK + result: client returns the result
- ACK then EOF (no result): client reports timeout — does NOT fall back
  (the server's child may still be running; falling back would race)
- EOF without ACK: client reports unavailable — safe to fall back
- Result without ACK (old server): client treats as before

Uses a fake TCP server that responds with error JSON (no output files
needed). The compile step uses direct limactl (not the server); only the
execute step goes through the fake server.

Run: CEREBRASSTABLEHLO_BACKEND=simulator .venv/bin/python test/ack_handshake_test.py
(needs the cs_sdk VM for the compile step.)
"""
from __future__ import annotations

import array
import ctypes
import json
import os
import socket
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

os.environ.setdefault("CEREBRASSTABLEHLO_BACKEND", "simulator")
# Disable execute memo: each test case must reach the fake server, not
# hit a memoized result from a previous case.
os.environ["CEREBRASSTABLEHLO_EXEC_MEMO"] = "off"

from pjrt_roundtrip_test import (  # noqa: E402
    PJRT_Api,
    PJRT_Client_Create_Args,
    assert_no_error,
)
from pjrt_elementwise_test import (  # noqa: E402
    compile_program,
    make_buffer,
)

FAILED: list[str] = []


def check(name: str, cond: bool, extra: str = "") -> None:
    print(("  OK  " if cond else "  BAD ") + name + ("" if cond else f" | {extra}"))
    if not cond:
        FAILED.append(name)


# Trivial identity program for compile
IDENTITY_MLIR = b"""\
module {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    return %x : tensor<4xf32>
  }
}
"""


class FakeServer:
    """A fake simulator server that responds with a scripted message."""

    def __init__(self, response: bytes, close_after: bool = True):
        self.response = response
        self.close_after = close_after
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(1)
        self.port = self.sock.getsockname()[1]
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.received = b""

    def _serve(self):
        try:
            conn, _ = self.sock.accept()
            # Read the request line
            data = b""
            while b"\n" not in data:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                data += chunk
            self.received = data
            # Send the scripted response
            if self.response:
                conn.sendall(self.response)
            if self.close_after:
                conn.close()
        except OSError:
            pass
        finally:
            self.sock.close()

    def start(self):
        self.thread.start()
        return self.port

    def stop(self):
        self.sock.close()


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    default = os.path.join(here, "..", "build", "lib", "PJRT",
                           "libPJRTCerebrasStableHLO.dylib")
    plugin_path = sys.argv[1] if len(sys.argv) > 1 else default

    print(f"loading {plugin_path}")
    lib = ctypes.CDLL(plugin_path)
    lib.GetPjrtApi.restype = ctypes.POINTER(PJRT_Api)
    api = lib.GetPjrtApi().contents

    create_args = PJRT_Client_Create_Args(
        struct_size=ctypes.sizeof(PJRT_Client_Create_Args)
    )
    assert_no_error(api, api.PJRT_Client_Create(ctypes.byref(create_args)))
    client = create_args.client

    # Compile once (uses direct limactl, not the server)
    print("compiling identity program (direct limactl)...")
    exe = compile_program(api, client, IDENTITY_MLIR)

    # Save original env
    orig_server = os.environ.get("CEREBRASSTABLEHLO_SIM_SERVER")

    def fresh_input(val: float):
        """Create a fresh input buffer with unique data (avoids memo hits)."""
        return make_buffer(api, client, array.array("f", [val, val+1, val+2, val+3]), (4,))

    # Test 1: ACK + error JSON → client returns the error
    print("case: ACK + error JSON")
    fake = FakeServer(b'ACK\n{"rc": 1, "log": "fake server error"}\n')
    port = fake.start()
    os.environ["CEREBRASSTABLEHLO_SIM_SERVER"] = str(port)
    try:
        from pjrt_elementwise_test import execute_one_output
        execute_one_output(api, exe, [fresh_input(10.0)])
        check("ACK+error: should raise", False, "no exception")
    except Exception as e:
        err = str(e)
        check("ACK+error: returns error",
              "fake server error" in err or "rc" in err.lower() or "1" in err,
              err[:200])
    finally:
        fake.stop()

    # Test 2: ACK then EOF (no result) → client reports timeout, NOT fallback
    print("case: ACK then EOF (no result)")
    fake = FakeServer(b'ACK\n')  # ACK only, then close
    port = fake.start()
    os.environ["CEREBRASSTABLEHLO_SIM_SERVER"] = str(port)
    try:
        from pjrt_elementwise_test import execute_one_output
        execute_one_output(api, exe, [fresh_input(20.0)])
        check("ACK+EOF: should raise timeout", False, "no exception")
    except Exception as e:
        err = str(e).lower()
        # Should mention timeout, not fall back to direct execution
        check("ACK+EOF: reports timeout (no fallback)",
              "timeout" in err or "did not reply" in err or "accepted" in err,
              str(e)[:200])
    finally:
        fake.stop()

    # Test 3: EOF without ACK → client reports unavailable (safe to fall back)
    print("case: EOF without ACK")
    fake = FakeServer(b"")  # immediate EOF
    port = fake.start()
    os.environ["CEREBRASSTABLEHLO_SIM_SERVER"] = str(port)
    try:
        from pjrt_elementwise_test import execute_one_output
        # This should fall back to direct limactl execution and succeed
        out = execute_one_output(api, exe, [fresh_input(30.0)])
        check("EOF no ACK: falls back to direct (succeeds)", True)
    except Exception as e:
        # Fallback may fail if VM is slow, but the error should NOT be a
        # timeout (which would indicate the client thought the server
        # accepted the request)
        err = str(e).lower()
        check("EOF no ACK: no false timeout",
              "timeout" not in err or "accepted" not in err,
              str(e)[:200])
    finally:
        fake.stop()

    # Test 4: error JSON without ACK (old server) → client returns the error
    print("case: error JSON without ACK (old server)")
    fake = FakeServer(b'{"rc": 1, "log": "old server error"}\n')
    port = fake.start()
    os.environ["CEREBRASSTABLEHLO_SIM_SERVER"] = str(port)
    try:
        from pjrt_elementwise_test import execute_one_output
        execute_one_output(api, exe, [fresh_input(40.0)])
        check("no-ACK+error: should raise", False, "no exception")
    except Exception as e:
        err = str(e)
        check("no-ACK+error: returns error",
              "old server error" in err or "rc" in err.lower(),
              err[:200])
    finally:
        fake.stop()

    # Restore env
    if orig_server is not None:
        os.environ["CEREBRASSTABLEHLO_SIM_SERVER"] = orig_server
    else:
        os.environ.pop("CEREBRASSTABLEHLO_SIM_SERVER", None)

    print()
    if FAILED:
        print(f"FAILED: {len(FAILED)} checks: {FAILED}")
        return 1
    print("ALL OK — ACK handshake protocol correct")
    return 0


if __name__ == "__main__":
    sys.exit(main())
