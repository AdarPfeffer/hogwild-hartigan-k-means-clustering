"""Pre-flight gate for jobs/run_bestof_online_h200.job (also run by run_bestof_lloyd_h200.job):
jax_online_exact and jax_lloyd, H200, float64.

    python minibatch_hartigan_tests/experiments/tests/gate_jax_online_exact.py random_centroid
    python minibatch_hartigan_tests/experiments/tests/gate_jax_online_exact.py random_partition
    (add --allow-cpu to run it without a GPU, e.g. on a laptop)

Runs on the card the job times on, before any timed row is written. Any failed check raises, and
the job (set -e) stops before a shard launches. It listens for compile events the same way as
gate_jax_compile_in_clock.py (the jax_mb_cert gate).

  A  float64 on an H200: x64 took effect, arrays are float64, the device is an H200.
  B  no XLA compile inside a timed call, for BOTH impls the job times (jax_online_exact in
     phase 1, jax_lloyd in phase 2), on cells either side of n = 100, after the warm-up that
     process_dataset runs -- and the warm-up of EVERY (impl, cell) did compile, so B cannot pass
     vacuously for one impl on the strength of the other. Prints jax_online_exact's measured
     microseconds per point-visit, the quantity the job's cost estimate rests on.
  C  random_partition only: the online run starts from the supplied partition -- the carry
     handed to the epoch loop has exactly those labels, their counts as cluster sizes, and
     their block means as centres (against numpy float64, relative 1e-12).
  D  exact convergence: every gate start of jax_online_exact ends on a zero-move epoch
     (capped == 0), loses no cluster, has n_iters >= 1 and 0 < singleit_s <= conv_s.
  E  parity with numba_online_ls, an independent float64 implementation of the same
     deterministic algorithm (same point order, same Hartigan weights, same singleton pin, same
     first-minimum tie-break), on the same datasets and the same starts, including one-point
     clusters (n = 32, 51 at K = 16). The two differ only in float64 rounding (reduction order,
     the centre-update formula, the operation order of the Hartigan weight), so they must end on
     the IDENTICAL partition with the IDENTICAL epoch count. Allowed: at most MAX_MISMATCH of the
     paired starts may end on a different partition, and each of those must be a genuine fixed
     point of its own final state under an independent float64 ruler (direct squared
     differences, no GEMM expansion).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))   # experiments/ (bestof_init_benchmark and friends)

import bestof_init_benchmark as B          # sets the single-thread env and import paths
import jax
import jax.numpy as jnp
from jax import monitoring

_EVENTS = []


def _listen_duration(event, duration_secs, **kwargs):
    if "compil" in event:          # /jax/core/compile/* (trace, lowering, backend compile) and
        _EVENTS.append(event)      # /jax/compilation_cache/* (persistent-cache lookups and hits)


def _listen_event(event, **kwargs):
    if "compil" in event:
        _EVENTS.append(event)


# Both listener kinds, matched broadly, as in gate_jax_compile_in_clock.py. If none fires, the
# per-cell warm-up assertion in B fails rather than letting the gate pass vacuously.
monitoring.register_event_duration_secs_listener(_listen_duration)
monitoring.register_event_listener(_listen_event)

TIMED_IMPLS = ("jax_online_exact", "jax_lloyd")
CELLS = [(100, 83, 4), (100, 134, 8), (1000, 565, 16)]    # both sides of n = 100
N_TIMED = 10
PARITY_CELLS = [(100, 32, 16), (100, 51, 16), (100, 217, 8), (100, 1473, 16),
                (1000, 565, 16), (10000, 350, 4)]
PARITY_INITS = 20                  # 120 paired starts per scheme
MAX_MISMATCH = 2                   # of 120; the expected count is 0


def _cell(d, n, K, dataset_id=0):
    return B.generate_dataset(n, d, K, B.dataset_seed(d, n, K, dataset_id))


def hartigan_movers(data, centers, labels, K):
    """Points that would still move under Hartigan's criterion, given this state. An independent
    float64 ruler: direct squared differences (no ||x||^2 + ||c||^2 - 2x.c expansion), numpy
    arithmetic, the same weights and singleton pin as both implementations."""
    data = np.asarray(data, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    labels = np.asarray(labels)
    pops = np.bincount(labels, minlength=K).astype(np.float64)
    sq = np.stack([((data - centers[k]) ** 2).sum(axis=1) for k in range(K)], axis=1)
    w = sq * (pops / (pops + 1.0))[None, :]
    rows = np.arange(len(data))
    own = pops[labels]
    w[rows, labels] = np.where(own <= 1, -1.0,
                               sq[rows, labels] * (own / np.maximum(own - 1.0, 1.0)))
    return int(np.sum(np.argmin(w, axis=1) != labels))


def check_compile_and_exactness(scheme):
    """B and D."""
    for impl in TIMED_IMPLS:
        _backend, _algo, swept, runner = B.IMPLS[impl]
        assert not swept, impl
        for d, n, K in CELLS:
            data, truth = _cell(d, n, K)
            prep = B._prepare(data, truth, [impl])
            before = len(_EVENTS)
            B._warm_jax_runner(impl, runner, scheme, prep, d, n, K, 0, 0, -1.0, swept)
            warm = len(_EVENTS) - before
            assert warm > 0, (f"{impl} d={d} n={n} K={K}: the warm-up compiled nothing -- the "
                              f"listener is not seeing this impl's compiles")
            before = len(_EVENTS)
            us_per_point = []
            for init_id in range(N_TIMED):
                r = runner(scheme, prep, K, B.init_seed(d, n, K, 0, init_id), -1.0, 0, -1)
                assert r["n_iters"] >= 1, r
                if impl == "jax_online_exact":
                    assert 0.0 < r["singleit_s"] <= r["conv_s"], r
                    assert r["capped"] == 0.0, f"no zero-move epoch within the budget: {r}"
                    assert r["empty"] == 0.0, f"lost a cluster: {r}"
                    us_per_point.append(1e6 * r["singleit_s"] / n)
            inside = _EVENTS[before:]
            assert not inside, (f"{impl}: {len(inside)} compile event(s) INSIDE timed calls at "
                                f"d={d} n={n} K={K}: {sorted(set(inside))}")
            rate = (f"; {np.median(us_per_point):.1f} us per point-visit (median)"
                    if us_per_point else "")
            print(f"  B {impl:16s} d={d:5d} n={n:5d} K={K:2d}: warm-up compiled ({warm} "
                  f"events), {N_TIMED} timed starts, 0 compiles inside the clock{rate}")
    print("  D every jax_online_exact gate start ended on a zero-move epoch, no cluster lost")


def check_partition_entry(scheme):
    """C."""
    from init_schemes import select_init_partition
    ctx = B._jax_online_ctx()
    runner = B.IMPLS["jax_online_exact"][3]
    for d, n, K in CELLS:
        data, truth = _cell(d, n, K)
        prep = B._prepare(data, truth, ["jax_online_exact"])
        i_seed = B.init_seed(d, n, K, 0, 0)
        seen, orig = [], ctx["resume"]

        def spy(carry, *args):
            seen.append(carry)
            return orig(carry, *args)

        ctx["resume"] = spy
        try:
            runner(scheme, prep, K, i_seed, -1.0, 0, -1)
        finally:
            ctx["resume"] = orig
        p = select_init_partition(scheme, data, K, i_seed)
        c0 = seen[0]
        assert np.array_equal(np.asarray(c0.labels), p), \
            "online run did NOT start from the supplied partition"
        assert np.array_equal(np.asarray(c0.cluster_sizes), np.bincount(p, minlength=K)), \
            "cluster sizes are not the partition's counts"
        means = np.stack([data[p == k].mean(axis=0) for k in range(K)])
        rel = float(np.max(np.abs(np.asarray(c0.centers) - means)) / np.max(np.abs(means)))
        assert rel < 1e-12, f"centres are not the partition's block means (rel {rel:.2e})"
        print(f"  C d={d:5d} n={n:5d} K={K:2d}: starts from the supplied partition "
              f"(labels, sizes; block means to rel {rel:.1e})")


def check_parity(scheme):
    """E."""
    import streamed_hartigan as SH       # the module run_numba_online_ls imports from
    ctx = B._jax_online_ctx()
    jx_runner = B.IMPLS["jax_online_exact"][3]
    nb_runner = B.IMPLS["numba_online_ls"][3]
    jx_out, nb_out = [], []
    orig_resume, orig_nb = ctx["resume"], SH.run_hartigan_kmeans_ls_timed

    def jx_spy(*args):
        out = orig_resume(*args)
        jx_out.append(out)
        return out

    def nb_spy(*args, **kwargs):
        out = orig_nb(*args, **kwargs)
        nb_out.append(out)
        return out

    same = total = 0
    iter_mismatch, bad_mismatch, mismatches = [], [], []
    max_dnmi = 0.0
    ctx["resume"], SH.run_hartigan_kmeans_ls_timed = jx_spy, nb_spy
    try:
        for d, n, K in PARITY_CELLS:
            data, truth = _cell(d, n, K)
            prep = B._prepare(data, truth, ["jax_online_exact"])
            cell_same = 0
            for init_id in range(PARITY_INITS):
                i_seed = B.init_seed(d, n, K, 0, init_id)
                rj = jx_runner(scheme, prep, K, i_seed, -1.0, 0, -1)
                rn = nb_runner(scheme, prep, K, i_seed, -1.0, 0, -1)
                assert rj["capped"] == 0.0, f"jax_online_exact did not converge: {rj}"
                cj = jx_out[-1]
                lj, ln = np.asarray(cj.labels), np.asarray(nb_out[-1][1])
                total += 1
                tag = (d, n, K, init_id)
                if np.array_equal(lj, ln):
                    same += 1
                    cell_same += 1
                    if rj["n_iters"] != rn["n_iters"]:
                        iter_mismatch.append((tag, rj["n_iters"], rn["n_iters"]))
                else:
                    movers = hartigan_movers(data, np.asarray(cj.centers), lj, K)
                    mismatches.append((tag, movers))
                    if movers:
                        bad_mismatch.append((tag, movers))
                max_dnmi = max(max_dnmi, abs(rj["nmi"] - rn["nmi"]))
            print(f"  E d={d:5d} n={n:5d} K={K:2d}: identical final partition in "
                  f"{cell_same}/{PARITY_INITS} starts")
    finally:
        ctx["resume"], SH.run_hartigan_kmeans_ls_timed = orig_resume, orig_nb
    print(f"  E identical partitions {same}/{total}; epoch counts differ on "
          f"{len(iter_mismatch)} of those; max |NMI difference| {max_dnmi:.2e}; "
          f"different partitions: {mismatches or 'none'}")
    assert not iter_mismatch, f"same partition, different epoch count: {iter_mismatch}"
    assert not bad_mismatch, (f"jax_online_exact ended off a fixed point (movers under the "
                              f"float64 ruler): {bad_mismatch}")
    assert total - same <= MAX_MISMATCH, (f"jax_online_exact and numba_online_ls end on different "
                                          f"partitions in {total - same}/{total} starts "
                                          f"(allowed {MAX_MISMATCH})")


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    scheme = sys.argv[1]
    from init_schemes import ASSIGNMENT_SCHEMES
    kind = jax.devices()[0].device_kind
    if "--allow-cpu" not in sys.argv:
        assert jax.default_backend() == "gpu", jax.default_backend()
        assert "H200" in kind, f"expected an H200, got {kind!r}"
    assert jax.config.read("jax_enable_x64"), "JAX_ENABLE_X64=1 did not take effect"
    assert jnp.asarray([1.0]).dtype == jnp.float64, jnp.asarray([1.0]).dtype
    print(f"  A float64 confirmed: {jnp.asarray([1.0]).dtype} on {kind} ({jax.devices()})")
    check_compile_and_exactness(scheme)            # first: the warm-up must see a cold process
    if scheme in ASSIGNMENT_SCHEMES:
        check_partition_entry(scheme)
    check_parity(scheme)
    print(f"ONLINE/LLOYD GATE PASSED ({scheme})")


if __name__ == "__main__":
    main()
