"""usage: timing.py [--wall SECONDS] [--top N] <timing.jsonl>...

Summarizes the plugin's timing log (CEREBRASSTABLEHLO_TIMING_LOG, KNOWN_ISSUES
§5): where a run's wall time went, split into
  compile  = bytecode-to-text helper (convert) + cerebrasstablehlo-translate
             + cslc in the VM,
  launch   = per-execute overhead outside simulation: limactl / bash / flock /
             Apptainer + Python start (vm_s - py_s + startup), imports, the SDK
             import, reading inputs, SdkRuntime load minus the simulator's own
             init, stop,
  simulate = the simulator's own seconds (sim.log "Simulation used"), plus
             host<->device memcpy and launch wall not covered by them,
and lists the slowest programs. --wall: the class's total wall time, to show
what the JVM / Gradle side took (wall - everything logged). Repeated compiles
of the same program text are counted; cslc cache hits and execute memo hits
(KNOWN_ISSUES §5, ROADMAP step 2) are counted separately."""
import argparse, collections, hashlib, json, os


def load(paths):
    ev = []
    for p in paths:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    ev.append(json.loads(line))
    return ev


def program_hash(d):
    try:
        with open(os.path.join(d, 'program.mlir'), 'rb') as f:
            return hashlib.sha1(f.read()).hexdigest()[:12]
    except OSError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--wall', type=float, default=None)
    ap.add_argument('--top', type=int, default=5)
    a = ap.parse_args()
    ev = load(a.logs)
    conv = [e for e in ev if e['ev'] == 'convert']
    comp = [e for e in ev if e['ev'] == 'compile']
    exe = [e for e in ev if e['ev'] == 'execute']

    s = collections.Counter()
    s['convert'] = sum(e['total_s'] for e in conv)
    s['translate'] = sum(e['translate_s'] for e in comp)
    s['cslc'] = sum(e['cslc_s'] for e in comp)
    per_prog = collections.defaultdict(lambda: collections.Counter())
    memo_hits = [e for e in exe if e.get('memo') == 'hit']
    s['memo'] = sum(e['total_s'] for e in memo_hits)
    exe = [e for e in exe if e.get('memo') != 'hit']
    cache_hits = sum(1 for e in comp if e.get('cslc_cache') == 'hit')
    for e in exe:
        p = e.get('py') or {}
        sim = p.get('sim_s', 0.0)
        sim_init = p.get('sim_init_s', 0.0)
        # Outside Python's main: limactl, bash -l, flock, Apptainer, Python.
        outside = e['vm_s'] - p.get('py_s', 0.0)
        launch = (outside + p.get('imports', 0) + p.get('import_sdk', 0)
                  + p.get('read_inputs', 0) + p.get('stop', 0)
                  + max(0.0, p.get('load', 0) - sim_init)
                  + e['stage_s'] + e['read_s'])
        io = p.get('h2d', 0) + p.get('launch', 0) + p.get('d2h', 0)
        s['launch'] += launch
        s['sim'] += sim + sim_init
        s['io_not_sim'] += max(0.0, io - sim)
        s['cycles'] += p.get('cycles', 0)
        s['exec_total'] += e['total_s']
        pp = per_prog[e['dir']]
        pp['n'] += 1; pp['total'] += e['total_s']; pp['sim'] += sim
        pp['cycles'] += p.get('cycles', 0); pp['tiles'] = p.get('simulated_tiles', 0)
        pp['fabric'] = p.get('fabric', '?')

    hashes = collections.Counter(program_hash(e['dir']) for e in comp)
    dup = sum(n - 1 for h, n in hashes.items() if h)
    compile_s = s['convert'] + s['translate'] + s['cslc']
    simulate_s = s['sim'] + s['io_not_sim']
    logged = compile_s + s['exec_total'] + s['memo']
    print(f"programs compiled: {len(comp)} ({dup} repeats of an earlier "
          f"program text; {cache_hits} cslc cache hits), executes: "
          f"{len(exe) + len(memo_hits)} ({len(memo_hits)} memo hits, "
          f"{s['memo']:.1f} s), conversions: {len(conv)}")
    print(f"compile  {compile_s:9.1f} s  (convert {s['convert']:.1f}, translate "
          f"{s['translate']:.1f}, cslc {s['cslc']:.1f}; "
          f"{s['cslc'] / max(1, len(comp)):.1f} s per cslc)")
    print(f"launch   {s['launch']:9.1f} s  ({s['launch'] / max(1, len(exe)):.2f} s "
          f"per execute)")
    print(f"simulate {simulate_s:9.1f} s  (simulator {s['sim']:.1f} s for "
          f"{s['cycles']:,} cycles = {s['cycles'] / max(1e-9, s['sim']):,.0f} "
          f"cyc/s; memcpy/launch wall beyond it {s['io_not_sim']:.1f})")
    print(f"logged   {logged:9.1f} s")
    if a.wall is not None:
        print(f"wall     {a.wall:9.1f} s  (JVM / Gradle / reference side: "
              f"{a.wall - logged:.1f} s)")
    print(f"slowest programs by execute time:")
    for d, pp in sorted(per_prog.items(), key=lambda kv: -kv[1]['total'])[:a.top]:
        print(f"  {pp['total']:8.1f} s  {pp['n']:3d} runs  sim {pp['sim']:8.1f} s "
              f"{pp['cycles']:>12,} cyc  {pp['tiles']:4d} tiles  fabric "
              f"{pp['fabric']:>6}  {d}")


if __name__ == '__main__':
    main()
