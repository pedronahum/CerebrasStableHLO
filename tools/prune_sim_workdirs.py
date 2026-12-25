#!/usr/bin/env python3
"""Age-based pruning of simulator work directories (KNOWN_ISSUES §5).

The simulator's compile publishes into the cslc cache and deletes its
per-run directory; a successful execute deletes its working directory.
What accumulates is what older versions left behind, crashed or killed
runs, and failed executes — under <build>/sim (compile_* / exec_*) and
the execute memo (<build>/cslc_cache/memo/). This tool removes the entries
whose newest mtime (recursive) is older than a threshold.

DRY RUN by default: it lists what it would delete and the bytes involved.
Pass --apply to actually delete. Never run it while a compile, execute or
regress is in flight — the age threshold is the only protection for a
running process's fresh directories.

usage: prune_sim_workdirs.py [--build-root DIR] [--days N] [--memo-days N]
                             [--cache-days N] [--apply]
  --build-root  simulator build root (default: <repo>/build)
  --days        age threshold in days for build/sim work dirs (default 1;
                0 disables)
  --memo-days   age threshold in days for cslc_cache/memo entries
                (default 7; 0 disables)
  --cache-days  age threshold in days for cslc_cache content-hash entries
                and meta/ sidecars (default 7; 0 disables). Pruning these
                only causes cache misses on the next compile — safe.
"""
import argparse
import os
import shutil
import sys
import time


def newest_mtime(path):
    """Newest mtime of `path` and everything under it (recursive)."""
    newest = os.lstat(path).st_mtime
    for root, dirs, files in os.walk(path):
        for name in dirs + files:
            try:
                m = os.lstat(os.path.join(root, name)).st_mtime
            except OSError:
                continue
            if m > newest:
                newest = m
    return newest


def tree_bytes(path):
    total = 0
    for root, dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def has_candidate_ancestor(path, paths):
    """True when an ancestor of `path` is itself a candidate (removing the
    ancestor takes this path with it, so it must not be counted separately)."""
    parent = os.path.dirname(path)
    while parent and parent != path:
        if parent in paths:
            return True
        path, parent = parent, os.path.dirname(parent)
    return False


def prune(candidates, cutoff, apply, label):
    """candidates: iterable of (path, kind). Returns (kept, dropped, bytes)."""
    kept = dropped = 0
    freed = 0
    for path, kind in candidates:
        try:
            newest = newest_mtime(path)
        except OSError:
            kept += 1
            continue
        if newest >= cutoff:
            kept += 1
            continue
        size = tree_bytes(path)
        dropped += 1
        freed += size
        if apply:
            try:
                shutil.rmtree(path)
            except OSError as e:
                print(f"  ! could not remove {path}: {e}", file=sys.stderr)
                kept += 1
                dropped -= 1
                freed -= size
    print(f"{label}: {dropped} removed ({freed / 2**20:.1f} MiB), "
          f"{kept} kept (too new or unreadable)"
          + ("" if apply else "  [dry run — pass --apply to delete]"))
    return dropped, freed


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--build-root", default=os.path.join(repo, "build"))
    ap.add_argument("--days", type=float, default=1.0)
    ap.add_argument("--memo-days", type=float, default=7.0)
    ap.add_argument("--cache-days", type=float, default=7.0)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    # Tier 2.3: resolve the build root and reject symlinked roots.
    # Every candidate path must resolve inside the real build root —
    # otherwise a symlinked build/sim or build/cslc_cache/memo could make
    # the pruner delete files outside the intended tree.
    build_root = os.path.realpath(args.build_root)
    if os.path.islink(args.build_root):
        print(f"BAD: --build-root {args.build_root} is a symlink; refusing "
              f"to prune through it", file=sys.stderr)
        return 2

    def _contained(path):
        """True when path's realpath is inside the real build root."""
        rp = os.path.realpath(path)
        return rp == build_root or rp.startswith(build_root + os.sep)

    now = time.time()
    total_freed = 0

    if args.days > 0:
        sim = os.path.join(build_root, "sim")
        cands = []
        if os.path.isdir(sim) and not os.path.islink(sim) and _contained(sim):
            for name in sorted(os.listdir(sim)):
                p = os.path.join(sim, name)
                if not os.path.isdir(p) or os.path.islink(p) or not _contained(p):
                    continue
                if name.startswith(("compile_", "exec_")):
                    cands.append((p, "workdir"))
                # exec dirs of older versions nested inside compile dirs
                nested = os.path.join(p, "sim")
                if name.startswith("compile_") and os.path.isdir(nested) \
                        and not os.path.islink(nested) and _contained(nested):
                    for n2 in sorted(os.listdir(nested)):
                        p2 = os.path.join(nested, n2)
                        if n2.startswith("exec_") and os.path.isdir(p2) \
                                and not os.path.islink(p2) and _contained(p2):
                            cands.append((p2, "workdir"))
        paths = {p for p, _ in cands}
        cands = [(p, k) for p, k in cands
                 if not has_candidate_ancestor(p, paths)]
        cutoff = now - args.days * 86400
        _, freed = prune(cands, cutoff, args.apply,
                         f"build/sim work dirs older than {args.days}d")
        total_freed += freed

    if args.memo_days > 0:
        memo = os.path.join(build_root, "cslc_cache", "memo")
        cands = []
        if os.path.isdir(memo) and not os.path.islink(memo) and _contained(memo):
            for name in sorted(os.listdir(memo)):
                p = os.path.join(memo, name)
                if os.path.isdir(p) and not os.path.islink(p) \
                        and _contained(p) and not name.startswith(".tmp"):
                    cands.append((p, "memo"))
        paths = {p for p, _ in cands}
        cands = [(p, k) for p, k in cands
                 if not has_candidate_ancestor(p, paths)]
        cutoff = now - args.memo_days * 86400
        _, freed = prune(cands, cutoff, args.apply,
                         f"cslc_cache/memo entries older than {args.memo_days}d")
        total_freed += freed

    if args.cache_days > 0:
        cache = os.path.join(build_root, "cslc_cache")
        cands = []
        if os.path.isdir(cache) and not os.path.islink(cache) \
                and _contained(cache):
            for name in sorted(os.listdir(cache)):
                p = os.path.join(cache, name)
                if not os.path.isdir(p) or os.path.islink(p) \
                        or not _contained(p):
                    continue
                # Content-hash entries: 64-char hex directory names.
                # These are cached compile outputs keyed by content hash;
                # pruning only causes a cache miss on the next compile.
                if len(name) == 64 and all(c in "0123456789abcdef"
                                           for c in name):
                    cands.append((p, "cache"))
                # meta/ sidecars: keyed by their own content hash.
                elif name == "meta":
                    for n2 in sorted(os.listdir(p)):
                        p2 = os.path.join(p, n2)
                        if os.path.isdir(p2) and not os.path.islink(p2) \
                                and _contained(p2) \
                                and not n2.startswith(".tmp"):
                            cands.append((p2, "meta"))
        paths = {p for p, _ in cands}
        cands = [(p, k) for p, k in cands
                 if not has_candidate_ancestor(p, paths)]
        cutoff = now - args.cache_days * 86400
        _, freed = prune(cands, cutoff, args.apply,
                         f"cslc_cache content-hash + meta entries older than "
                         f"{args.cache_days}d")
        total_freed += freed

    print(f"total: {total_freed / 2**20:.1f} MiB"
          + (" freed" if args.apply else " reclaimable (dry run)"))


if __name__ == "__main__":
    main()
