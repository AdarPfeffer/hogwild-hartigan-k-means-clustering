"""compare_bestof_rows.py -- compare new best-of rows with existing ones on the same cells.

A post-run REPORT, never a gate: it always exits 0 (except on bad arguments). Used at the end of
jobs/run_bestof_online_h200.job, run_bestof_online_h200_fill.job and Part B of
run_bestof_cpu_retime.job, and runnable locally on fetched files (plain .csv or .csv.gz).

    python minibatch_hartigan_tests/experiments/compare_bestof_rows.py \
        --new 'GLOB[,GLOB...]' --ref 'GLOB[,GLOB...]' \
        --pair NEW_IMPL:REF_IMPL [--pair ...] --cols COL[,COL...] [--exact]

Rows are matched on (d, N, K, proportion, dataset_id). init_scheme is NOT in the key, so pass
reference files of the SAME scheme. Where the reference holds a cell twice (overlapping parts),
the first file in glob order wins and the duplicate count is reported.

--exact compares the CSV TEXT of each column. bestof_init_benchmark writes every float with
'%.9g', so a re-run of the same deterministic implementation on the same inputs must reproduce
every quality column character for character (merged tables written by pandas use repr floats,
so use --exact only against part files the driver wrote). Without --exact, each column is
compared as a float: the fraction of cells that agree exactly and the largest absolute
difference.
"""
import argparse
import csv
import glob
import gzip
import math
import sys


def _expand(spec):
    out = []
    for pat in (s.strip() for s in spec.split(",") if s.strip()):
        out.extend(sorted(glob.glob(pat)))
    return out


def _key(row):
    return (int(row["d"]), int(row["N"]), int(row["K"]),
            round(float(row["proportion"]), 9), int(row["dataset_id"]))


def _load(paths, impls):
    rows, dups, cols = {}, 0, set()
    for path in paths:
        opener = gzip.open if path.endswith(".gz") else open   # the shipped tables are .csv.gz
        with opener(path, "rt", newline="") as fh:
            rd = csv.DictReader(fh)
            cols |= set(rd.fieldnames or [])
            for r in rd:
                if r.get("impl") not in impls:
                    continue
                try:
                    k = (r["impl"],) + _key(r)
                except (KeyError, ValueError, TypeError):
                    continue                   # a truncated final line
                if k in rows:
                    dups += 1
                    continue
                rows[k] = r
    return rows, dups, cols


def _f(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return math.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--pair", action="append", required=True, help="NEW_IMPL:REF_IMPL")
    ap.add_argument("--cols", required=True)
    ap.add_argument("--exact", action="store_true")
    a = ap.parse_args()
    pairs = [tuple(p.split(":", 1)) for p in a.pair]
    if any(len(p) != 2 for p in pairs):
        raise SystemExit("--pair must be NEW_IMPL:REF_IMPL")
    cols = [c.strip() for c in a.cols.split(",") if c.strip()]
    new_paths, ref_paths = _expand(a.new), _expand(a.ref)
    print(f"compare: new {len(new_paths)} file(s), ref {len(ref_paths)} file(s): {ref_paths}")
    if not new_paths or not ref_paths:
        print("compare: nothing to compare (a side has no files)")
        return
    new, dn, new_cols = _load(new_paths, {p[0] for p in pairs})
    ref, dr, ref_cols = _load(ref_paths, {p[1] for p in pairs})
    print(f"compare: duplicate cells ignored -- new {dn}, ref {dr}")
    for ni, ri in pairs:
        keys = [k for k in new if k[0] == ni]
        matched = [(new[k], ref[(ri,) + k[1:]]) for k in keys if (ri,) + k[1:] in ref]
        print(f"compare {ni} vs {ri}: {len(keys)} new rows, {len(matched)} with a reference row")
        for c in cols:
            if not matched:
                break
            absent = [side for side, have in (("new", new_cols), ("ref", ref_cols)) if c not in have]
            if absent:
                print(f"  {c:16s} column absent on the {' and '.join(absent)} side -- not compared")
                continue
            if a.exact:
                bad = [(_key(n), n.get(c), r.get(c)) for n, r in matched if n.get(c) != r.get(c)]
                print(f"  {c:16s} identical text in {len(matched) - len(bad)}/{len(matched)}"
                      + (f"; first differences {bad[:3]}" if bad else ""))
            else:
                eq, worst, worst_key, one_nan = 0, 0.0, None, []
                for n, r in matched:
                    x, y = _f(n.get(c)), _f(r.get(c))
                    if x == y or (math.isnan(x) and math.isnan(y)):
                        eq += 1
                        continue
                    if math.isnan(x) or math.isnan(y):
                        one_nan.append(_key(n))        # NaN on one side only
                        continue
                    diff = abs(x - y)
                    if diff > worst:
                        worst, worst_key = diff, _key(n)
                print(f"  {c:16s} equal in {eq}/{len(matched)}; max |difference| {worst:.3g}"
                      + (f" at {worst_key}" if worst_key else "")
                      + (f"; {len(one_nan)} NaN-vs-value, first at {one_nan[0]}" if one_nan else ""))


if __name__ == "__main__":
    sys.exit(main())
