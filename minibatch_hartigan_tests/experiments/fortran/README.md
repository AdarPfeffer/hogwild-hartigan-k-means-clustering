# Fortran AS 136 (Hartigan–Wong): the CPU baseline, and the float32 control

`as136.f` is Algorithm AS 136 (Hartigan & Wong 1979, *Applied Statistics* 28(1):100–108): online
Hartigan with optimal-transfer (OPTRA) and quick-transfer (QTRAN) passes and live sets. The file
is John Burkardt's 2008 FORTRAN77 translation, with local hooks added for timing and for
switching the live-set guard on and off (common blocks `/hgn_out/`, `/hgn_stage/` and
`/hgn_cfg/`, set and read through `hartigan_fortran_ext.f`). These two files are the sources the
benchmark data were produced with.

## Build (needs `gfortran`)

```bash
make lib        # libas136.so            used by ../bestof_init_benchmark.py (impls fortran_ls, fortran_nols)
make lib-fp     # libfp136.so            used by fp_precision_compare.py
make fp-audit   #                        checks the generated float64/float32 sources differ only in width
make lib-ref    # libas136_ref{64,32}.so used by fp_untouched_check.py
```

The compile flags in the `Makefile` are exactly those recorded in the Slurm logs. The shared
libraries are build products and are not committed.

## Files

| File | Role |
|---|---|
| `as136.f`, `hartigan_fortran_ext.f` | AS 136 and the hook setters/getters |
| `hartigan_fortran_ctypes.py` | `run_kmns(...)` and `last_stage_times()`: ctypes wrapper used by the runtime benchmark |
| `gen_fp_variants.py` | generates `fp_as136_dp.f` / `fp_as136_sp.f` from `as136.f` (renamed units, one trace call per committed transfer; the `_sp` file demotes `double precision` to `real`) |
| `fp_audit.py` | inverts the precision transform on `fp_as136_sp.f` and requires an exact match with `fp_as136_dp.f` |
| `fp_trace.f` | records every accepted transfer (stage, point, from, to) for the float64/float32 comparison |
| `fp_hartigan_ctypes.py` | ctypes wrapper for the two generated variants |
| `fp_precision_compare.py` | the 13,500-run float64 vs float32 sweep → `../../results/precision/` |
| `fp_untouched_check.py` | replays the non-terminating seeds on the **unmodified** `as136.f`, compiled with and without `-freal-8-real-4` |

Slurm jobs: `../jobs/run_bestof_cpu*.job` and `../jobs/run_bestof_fortran_optra.job` (runtime
benchmark, `make lib`), `../jobs/run_fp_precision.job` and `../jobs/run_fp_untouched.job`
(precision evidence).

## Live sets and the fixed-point audit (`fp_movers`)

`optra` applies AS 136's live-set test per candidate cluster, as in the 1979 original: besides its
recorded runner-up, point I is compared with a cluster L only when its own cluster L1 or L itself
is in the live set (`live(l1)` or `live(l)`; a cluster is live if it changed within the last M
optimal-transfer steps or in the last quick-transfer stage). A pair in which neither cluster has
changed since point I was last examined is skipped, because that comparison would come out as
before. `fortran_ls` runs AS 136 with the live-set guard (`uselive=1`) and is the baseline in the
paper's runtime figures; `fortran_nols` runs it without (`uselive=0`), examining every candidate
on every pass, which is more work (the runner-up cluster it records for QTRAN can differ, so the
two settings can end at different fixed points). The precision study uses `uselive=0`, and its
untouched-source control repeats the non-terminating cases with both settings.

The runtime benchmark audits every returned state, untimed: `fp_movers` counts the points that
would lower the loss by moving under the Hartigan criterion (own cost `d²·n/(n−1)` against
candidate cost `d²·n/(n+1)`, singletons pinned). A Hartigan fixed point has `fp_movers = 0`.

## Per-stage timing

Each AS 136 outer pass is OPTRA (every point against every cluster: the step that corresponds to
one online epoch) followed, unless OPTRA converged, by QTRAN (repeated sweeps that test each
point against its second-best cluster only). `kmns` times the two stages separately (common block
`/hgn_stage/`, read by `last_stage_times()` in `hartigan_fortran_ctypes.py`). For `fortran_ls`
and `fortran_nols` the benchmark's per-iteration time (`singleit_*_s`) is the time spent in OPTRA
per OPTRA pass: every OPTRA call but the last is a full pass over the points, and the last, which
stops once M points in a row have not moved, counts as the fraction of the points it visited.
`qtran_frac_mean` is the share of the pass loop spent in QTRAN.
