# Simultaneous and Hogwild Hartigan k-means: code and data

Code, raw results and figure/table scripts for the paper's numerical experiments:

* **Simultaneous Hartigan failure modes** (paper Section 5.1) — how often Hartigan's criterion applied to
  the whole dataset at once ends in an empty cluster or an infinite loop.
* **Hogwild Hartigan runtime and quality** (Section 5.2 and the Appendix) — certified
  Hogwild Hartigan on CPU (Numba) and GPU (JAX) against Online Hartigan (Numba on CPU, JAX on
  GPU) and Burkardt's double-precision Fortran implementation of AS 136, and Lloyd's algorithm for quality.
* **Precision** (Section 4.2.3) — AS 136 in float64 vs float32.

Every result file the paper draws on is shipped, gzipped, next to the script that plots or
tabulates it, and the Slurm job that produced it is in the matching `experiments/jobs/`.

## Layout

```
simultaneous_hartigan_tests/
  experiments/            batch_hartigan.py, run_simulation.py, run_base_v2.ipynb      (low d, NumPy)
                          batch_hartigan_jax.py, run_simulation_jax.py, merge_jax_shards.py,
                          audit_jax_vs_numpy.py                                  (high and low d, JAX)
    jobs/                 run_simulation_jax.job (high d), run_simulation_lowd_jax.job (low d)
  results/
    data/                 results_jax.csv.gz (high d), results_lowd_jax_xladefault.csv.gz (low d),
                          results_v2.csv.gz (low d, NumPy)
    figures/              main_{zero,loop}_rate.png, failure_{zero,loop}_rate_jax.png
    main_failure_plots.ipynb, make_failure_plots_jax.py

hogwild_hartigan_tests/
  experiments/            bestof_init_benchmark.py   the runtime/quality benchmark driver
                          mini_batch.py, streamed_hartigan.py          Numba Hogwild / Online
                          jax_minibatch_hartigan.py, _lloyd.py,
                          _common_functions_for_minibatch.py           JAX Hogwild / Lloyd
                          jax_streamed_hartigan.py,
                          common_functions_for_streamed.py             JAX Online
                          init_schemes.py, merge_bestof_csv.py, compare_bestof_rows.py
    fortran/              AS 136 + ctypes wrappers + the float64/float32 study (see its README)
    tests/                correctness tests and the pre-flight gates the jobs run
    jobs/                 the Slurm jobs behind every shipped data file
  results/
    data/random_centroid/     bestof_cpu_full, bestof_jaxtime_rc_29208159, bestof_online_jax_rc_f64,
                              bestof_lloyd_34835661
    data/random_partition/    bestof_rpart_cpu_26508322, bestof_jaxtime_rp_29208159,
                              bestof_online_jax_rp_f64, bestof_rpart_lloyd_34835661  (all .csv.gz)
    runtime/              the five runtime figures
    quality/              the three random-centroid quality tables (.tex)
    random_partition/     the random-partition runtime figure and quality table
    precision/            float64 vs float32 AS 136 data + control log (see its README)
    analysis.ipynb, make_quality_tables_tex.py
```

## Paper → files

| Paper | Produced by | File |
|---|---|---|
| Fig. `fig:empty-clusters-low-d` (Appendix) | `simultaneous_hartigan_tests/results/main_failure_plots.ipynb` | `simultaneous_hartigan_tests/results/figures/main_zero_rate.png` |
| Fig. `fig:empty-cluster-high-d` | `simultaneous_hartigan_tests/results/make_failure_plots_jax.py` | `simultaneous_hartigan_tests/results/figures/failure_zero_rate_jax.png` |
| Fig. `fig:infinite-loops-low-d` (Appendix) | `main_failure_plots.ipynb` | `simultaneous_hartigan_tests/results/figures/main_loop_rate.png` |
| Fig. `fig:infinite-loops-high-d` | `make_failure_plots_jax.py` | `simultaneous_hartigan_tests/results/figures/failure_loop_rate_jax.png` |
| Fig. `fig:runtime-to-convergence` | `hogwild_hartigan_tests/results/analysis.ipynb` | `hogwild_hartigan_tests/results/runtime/runtime_to_convergence_f64.png` |
| Fig. `fig:runtime-per-it` | `analysis.ipynb` | `hogwild_hartigan_tests/results/runtime/runtime_per_iteration_f64.png` |
| Tab. `tab:quality_mean_of_50` | `hogwild_hartigan_tests/results/make_quality_tables_tex.py` | `hogwild_hartigan_tests/results/quality/quality_mean_of_50.tex` |
| Tab. `tab:quality_bestof50` | `make_quality_tables_tex.py` | `hogwild_hartigan_tests/results/quality/quality_bestof50.tex` |
| Fig. `fig:iteration-counts` (Appendix) | `analysis.ipynb` | `hogwild_hartigan_tests/results/runtime/iterations_to_convergence_f64.png` |
| Fig. `fig:heatmap-runtime` (Appendix) | `analysis.ipynb` | `hogwild_hartigan_tests/results/runtime/jax_speedup_heatmap_vs_as136.png` |
| Fig. `fig:runtime-by-p` (Appendix) | `analysis.ipynb` | `hogwild_hartigan_tests/results/runtime/runtime_to_convergence_by_batch_fraction_f64.png` |
| Tab. `tab:quality_by_batch_fraction_mean` (Appendix) | `make_quality_tables_tex.py` | `hogwild_hartigan_tests/results/quality/quality_by_batch_fraction_mean.tex` |
| Fig. `fig:random-partition-runtime` (Appendix) | `analysis.ipynb` | `hogwild_hartigan_tests/results/random_partition/runtime_to_convergence_random_partition.png` |
| Tab. `tab:quality_mean_of_50_rp` (Appendix) | `make_quality_tables_tex.py` | `hogwild_hartigan_tests/results/random_partition/quality_mean_of_50_rp.tex` |
| Section 4.2.3 (Precision) | `hogwild_hartigan_tests/experiments/fortran/fp_precision_compare.py`, `fp_untouched_check.py` | `hogwild_hartigan_tests/results/precision/` |

## Data

| File | Rows | Contents | Job → hardware |
|---|---|---|---|
| `simultaneous_hartigan_tests/results/data/results_v2.csv.gz` | 372,400 | one row per regime (K × d × σ² × b × τ² = 14 × 14 × 10 × 19 × 10), 1,000 datasets each | `simultaneous_hartigan_tests/experiments/run_simulation.py` (no Slurm job; launched from `run_base_v2.ipynb`) |
| `simultaneous_hartigan_tests/results/data/results_lowd_jax_xladefault.csv.gz` | 14,896 | one row per regime (14 K × 14 d × 4 (σ², τ²) × 19 b), 1,000 datasets each: the JAX re-run of `results_v2` at 4 of its 100 (σ², τ²) pairs, matching it there to within sampling noise; the low-d figures use it | `run_simulation_lowd_jax.job` (4 shards, concatenated) |
| `simultaneous_hartigan_tests/results/data/results_jax.csv.gz` | 5,320 | one row per regime (14 K × 5 d × 4 (σ², τ²) × 19 b), 1,000 datasets each | `run_simulation_jax.job` (4 shards, merged with `merge_jax_shards.py`) |
| `.../random_centroid/bestof_cpu_full.csv.gz` | 104,400 | `numba_online_ls`, `fortran_ls`, `fortran_nols` (13,500 each), `numba_mb_cert` (63,900) | Numba rows: `run_bestof_cpu.job`, `run_bestof_cpu_finish.job`, `run_bestof_cpu_recpu.job` and `run_bestof_cpu_retime.job`; Fortran rows: `run_bestof_fortran_optra.job` (merged, the later job's rows first) → AMD EPYC 9655 |
| `.../random_centroid/bestof_jaxtime_rc_29208159.csv.gz` | 50,400 | `jax_mb_cert`, float64, grid batch fractions | `run_bestof_jaxtime_h200.job` task 0 → NVIDIA H200 |
| `.../random_centroid/bestof_online_jax_rc_f64.csv.gz` | 13,500 | `jax_online_exact` (Online Hartigan in JAX, run to exact convergence), float64 | `run_bestof_online_h200.job` task 0, with `run_bestof_online_h200_fill.job` (merged) → NVIDIA H200 |
| `.../random_centroid/bestof_lloyd_34835661.csv.gz` | 13,500 | `jax_lloyd`, float64 | `run_bestof_lloyd_h200.job` task 0 → NVIDIA H200 |
| `.../random_partition/bestof_rpart_cpu_26508322.csv.gz` | 63,900 | `numba_online_ls` (13,500), `numba_mb_cert` (50,400) | `run_bestof_rpart_cpu.job` → AMD EPYC |
| `.../random_partition/bestof_jaxtime_rp_29208159.csv.gz` | 50,400 | `jax_mb_cert`, float64 | `run_bestof_jaxtime_h200.job` task 1 → NVIDIA H200 |
| `.../random_partition/bestof_online_jax_rp_f64.csv.gz` | 13,500 | `jax_online_exact`, float64 | `run_bestof_online_h200.job` task 1, with `run_bestof_online_h200_fill.job` (merged) → NVIDIA H200 |
| `.../random_partition/bestof_rpart_lloyd_34835661.csv.gz` | 13,500 | `jax_lloyd`, float64 | `run_bestof_lloyd_h200.job` task 1 → NVIDIA H200 |

Every shipped `.csv.gz` decompresses to exactly the file the analysis was run on. The five files
`bestof_jaxtime_*`, `bestof_*lloyd_*` and `results_lowd_jax_xladefault` are the jobs' part files concatenated under one header,
so their rows are byte-for-byte what the jobs wrote; `bestof_cpu_full` and `bestof_online_jax_*`
were merged with `merge_bestof_csv.py` and `results_jax` with `merge_jax_shards.py` (all through
pandas; in `bestof_cpu_full` a proportion of `-1` reads `-1.0`). Each Hogwild Hartigan row is one dataset at one batch
fraction (`proportion`; −1 for algorithms without one) and summarizes its 50 starting partitions:
`nmi_*`, `sse_*`, `nmi_at_min_sse` (quality), `conv_*_s` (time to convergence, including
initialization), `singleit_*_s` (post-initialization time per iteration or epoch; for AS 136,
the time per OPTRA pass, the step that compares every point with every cluster), `n_iters_*`,
`certified_frac`, `empty_frac`, `cert_budget`, `capped_frac`, and in the files that have it
`qtran_frac_mean` (AS 136 only: the share of the post-initialization time spent in QTRAN). pandas reads the `.csv.gz` files
directly.

## Reproducing the figures and tables from the shipped data

```bash
pip install -r requirements.txt

cd simultaneous_hartigan_tests/results
jupyter nbconvert --to notebook --execute --inplace main_failure_plots.ipynb   # figures/main_*.png
python make_failure_plots_jax.py                                               # figures/failure_*_jax.png
cd ../../hogwild_hartigan_tests/results
jupyter nbconvert --to notebook --execute --inplace analysis.ipynb             # runtime/, random_partition/
python make_quality_tables_tex.py --check                                      # quality/, random_partition/
```

These overwrite the shipped figures and tables in place. With the package versions in
`requirements.txt`, the PNGs and `.tex` tables come out byte-identical.

## Re-running the experiments

All Hogwild, Lloyd and JAX Simultaneous Hartigan data were produced on a Slurm cluster.
The jobs in `*/experiments/jobs/` are submitted from the repository root
(`sbatch hogwild_hartigan_tests/experiments/jobs/<job>.job`). They assume the repository is at
`$HOME/kmeans-paper-repo` (override with `REPO=...`), a conda environment named
`kmeans-jax-gpu`, and the cluster's own partitions and modules — edit those lines for another
cluster. The GPU jobs ran with jax/jaxlib 0.10.2 (CUDA 12), equinox 0.13.8, cryojax 0.5.6,
jaxtyping 0.3.11, numba 0.60.0 and numpy 2.0.2 (Python 3.11); `jax_online_exact` and its gate
(`experiments/tests/gate_jax_online_exact.py`) need equinox and cryojax, which
`requirements.txt` (the figure-regeneration environment) leaves out. The Hogwild and precision jobs write fresh outputs next to the shipped ones as plain
`.csv` parts, and `--resume` only looks at those parts, never at the shipped `.csv.gz` files.
`run_simulation_jax.job` writes its shard CSVs into `simultaneous_hartigan_tests/experiments/`; the merge
command in its header writes `simultaneous_hartigan_tests/results/data/results_jax.csv`.
`run_simulation_lowd_jax.job` (submitted with `--array=0-3`) writes `results_lowd_jax_xladefault_shard{0..3}.csv`
into `simultaneous_hartigan_tests/experiments/` as well. The shipped `results_lowd_jax_xladefault.csv.gz` is those
four files concatenated under one header; from `simultaneous_hartigan_tests/experiments/`:

```bash
{ cat results_lowd_jax_xladefault_shard0.csv; tail -q -n +2 results_lowd_jax_xladefault_shard{1,2,3}.csv; } > ../results/data/results_lowd_jax_xladefault.csv
```

Local checks (CPU only, minutes):

```bash
cd simultaneous_hartigan_tests/experiments && python audit_jax_vs_numpy.py && cd ../..   # NumPy vs JAX parity gate
python hogwild_hartigan_tests/experiments/tests/test_live_sets.py
python hogwild_hartigan_tests/experiments/tests/test_jax_hartigan.py
python hogwild_hartigan_tests/experiments/tests/test_fp64_precision_isolation.py
JAX_ENABLE_X64=1 python hogwild_hartigan_tests/experiments/tests/gate_jax_compile_in_clock.py random_centroid --allow-cpu
KMEANS_SMOKE=1 python hogwild_hartigan_tests/experiments/bestof_init_benchmark.py \
    --backend-group cpu --impls numba_online_ls,numba_mb_cert --csv smoke.csv
```

`run_base_v2.ipynb` runs the NumPy low-dimensional study's unit tests, a smoke sweep, and (behind a flag)
the full sweep.

**Determinism.**
* Hogwild Hartigan study: datasets, starting partitions and batch draws are seeded per
  `(d, N, K, dataset, start, batch fraction)`, so any cell can be re-run on its own.
* JAX: the shipped rows come from a JAX version in which `jax_threefry_partitionable` defaults to
  `True`. On older JAX (e.g. 0.4.30) set `JAX_THREEFRY_PARTITIONABLE=1` to get the same random
  stream. With it, re-running regimes of the high-dimensional Simultaneous Hartigan sweep on CPU
  reproduces their `results_jax.csv` rows exactly. Re-running regimes of the low-dimensional JAX sweep
  on CPU reproduces their `results_lowd_jax_xladefault.csv` rows exactly.
* The NumPy low-dimensional Simultaneous Hartigan sweep (`results_v2`) draws its per-trial seeds from NumPy's unseeded
  global generator, so a re-run reproduces the grid and the rates up to Monte-Carlo noise, not
  the exact counts.

**Fortran.** The `fortran_ls` / `fortran_nols` implementations and the precision study need
`gfortran` (`make lib`, `make lib-fp`, `make lib-ref` in `hogwild_hartigan_tests/experiments/fortran/`).
