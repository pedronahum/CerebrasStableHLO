#!/usr/bin/env cs_python
"""Runs a compiled PE probe: writes `inp` (64 u32 words), calls compute(),
prints `res` (64 u32 words) as one JSON line."""
import argparse
import json
import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import (  # pylint: disable=no-name-in-module
    SdkRuntime, MemcpyDataType, MemcpyOrder)

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--inp", required=True, help="JSON list of up to 64 u32 words")
a = ap.parse_args()
words = np.zeros(64, dtype=np.uint32)
vals = json.loads(a.inp)
words[:len(vals)] = np.array(vals, dtype=np.uint64).astype(np.uint32)
rt = SdkRuntime(a.name)
rt.load()
rt.run()
kw = dict(streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
          order=MemcpyOrder.ROW_MAJOR, nonblock=False)
rt.memcpy_h2d(rt.get_id("inp"), words, 0, 0, 1, 1, 64, **kw)
rt.launch("compute", nonblock=False)
out = np.zeros(64, dtype=np.uint32)
rt.memcpy_d2h(out, rt.get_id("res"), 0, 0, 1, 1, 64, **kw)
rt.stop()
print("PROBE_RESULT " + json.dumps([int(x) for x in out]))
