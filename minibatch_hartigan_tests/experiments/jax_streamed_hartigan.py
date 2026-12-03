import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from common_functions_for_streamed import (
    assign_clusters,
    compute_centers,
    compute_loss,
    KMeansSolution,
)


class _HartiganCarry(eqx.Module):
    centers: Float[Array, "K d"]
    cluster_sizes: Int[Array, " K"]
    old_labels: Int[Array, " n"]
    labels: Int[Array, " n"]
    loss: Float[Array, ""]
    counter: Int[Array, ""]


def _remove_point_from_center(center, data_point, cluster_population):
    return center + (center - data_point) / (cluster_population - 1)
    # return (center * cluster_population - data_point) / (cluster_population - 1.0)


def _add_point_to_center(center, data_point, cluster_population):
    return center - (center - data_point) / (cluster_population + 1)
    # return (center * cluster_population + data_point) / (cluster_population + 1.0)


def _locally_update_centers(centers, cluster_sizes, old_label, new_label, data_point):
    centers = centers.at[old_label].set(
        _remove_point_from_center(
            centers[old_label],
            data_point,
            cluster_sizes[old_label],
        )
    )
    centers = centers.at[new_label].set(
        _add_point_to_center(
            centers[new_label],
            data_point,
            cluster_sizes[new_label],
        )
    )
    return centers


@eqx.filter_vmap(in_axes=(None, 0, 0, 0))
def weight_distance(label, cluster_id, cluster_size, distance):
    return jax.lax.cond(
        label == cluster_id,
        lambda x: jax.lax.cond(
            cluster_size <= 1,
            lambda y: -1.0,
            lambda y: y * cluster_size / (cluster_size - 1.0),
            x,
        ),
        lambda x: x * cluster_size / (cluster_size + 1.0),
        distance,
    )


def hartigan_update_label(centers, cluster_sizes, label_point, data_point):
    distances = jnp.sum((data_point[None, ...] - centers) ** 2, axis=-1)
    distances = weight_distance(
        label_point, jnp.arange(centers.shape[0]), cluster_sizes, distances
    )
    return jnp.argmin(distances)


def hartigan_update_labels(labels, cluster_sizes, centers, data):
    def body_fun(i, val):
        labels, centers, cluster_sizes = val

        old_label = labels[i]
        new_label = hartigan_update_label(centers, cluster_sizes, labels[i], data[i])
        labels = labels.at[i].set(new_label)

        pred = jnp.not_equal(old_label, new_label)
        centers = jax.lax.cond(
            pred,
            lambda x: _locally_update_centers(
                x,
                cluster_sizes,
                old_label,
                new_label,
                data[i],
            ),
            lambda x: x,
            centers,
        )

        cluster_sizes = cluster_sizes.at[old_label].add(-1)
        cluster_sizes = cluster_sizes.at[new_label].add(1)

        return (labels, centers, cluster_sizes)

    return jax.lax.fori_loop(0, data.shape[0], body_fun, (labels, centers, cluster_sizes))


def _hartigan_kmeans_step(
    carry: _HartiganCarry,
    data: Float[Array, "n d"],
) -> _HartiganCarry:
    labels, centers, cluster_sizes = hartigan_update_labels(
        carry.labels, carry.cluster_sizes, carry.centers, data
    )
    # loss is NOT read by the stop condition; carry it unchanged and compute it once after
    # the loop (see run_hartigan_kmeans_exact) instead of doing an O(n*d) reduction every pass.
    return _HartiganCarry(
        centers=centers,
        cluster_sizes=cluster_sizes,
        labels=labels,
        old_labels=carry.labels,
        loss=carry.loss,
        counter=carry.counter + 1,
    )


# @eqx.filter_jit
def _hart_kmeans_stop_condition(
    carry: _HartiganCarry,
    max_iters: Int[Array, " "],
) -> Bool[Array, ""]:
    # Number of points that changed cluster in the last epoch. Online Hartigan visits every
    # point exactly once per epoch, so this net epoch-boundary count IS the true number of
    # moves. Converge only when an epoch moves no point (the classic fixed point).
    moved = jnp.sum(carry.labels != carry.old_labels)
    cond1 = moved > 0                                  # keep going while any point moved
    cond2 = jnp.greater_equal(max_iters, carry.counter)

    return cond1 & cond2


def _run_streamed_hartigan(data, init_centers, max_iters):
    """Shared streamed (online) Hartigan driver: the run stops once an epoch moves no point
    (an exact fixed point) or the budget runs out."""
    init_labels = assign_clusters(init_centers, data)
    cluster_sizes = jnp.bincount(init_labels, length=init_centers.shape[0])
    init_centers = compute_centers(data, init_labels, init_centers.shape[0])

    # old_labels = init_labels - 1 so all n points "moved" -> the first epoch always runs.
    carry = _HartiganCarry(
        centers=init_centers,
        cluster_sizes=cluster_sizes,
        labels=init_labels,
        old_labels=init_labels - 1,
        loss=jnp.asarray(0.0),
        counter=jnp.asarray(0),
    )
    carry = jax.lax.while_loop(
        cond_fun=lambda x: _hart_kmeans_stop_condition(x, max_iters=max_iters),
        body_fun=lambda c: _hartigan_kmeans_step(c, data),
        init_val=carry,
    )
    # Loss computed once from the final state (not on every pass).
    final_loss = compute_loss(data, carry.centers, carry.labels)
    return KMeansSolution(
        centers=carry.centers,
        labels=carry.labels,
        loss=final_loss,
        n_iterations=carry.counter,
    )


@eqx.filter_jit
def run_hartigan_kmeans_exact(
    data: Float[Array, "n d"],
    init_centers: Float[Array, "K d"],
    max_iters: Int[Array, ""] = jnp.asarray(1000),
) -> KMeansSolution:
    """Original online (streamed) Hartigan: converge ONLY at an exact fixed point — a full
    epoch that moves zero points. The classic stopping rule."""
    return _run_streamed_hartigan(data, init_centers, max_iters)


# ---------------------------------------------------------------------------------------
# Timing helpers. They split the fused driver into its post-init state and its epoch loop so
# a Python driver (bestof_init_benchmark.py) can build the init OUTSIDE a clock and time only
# the passes (single-iter) or one pass (epoch-2). streamed_init_carry reproduces
# _run_streamed_hartigan's init lines exactly, and resume_streamed_hartigan runs its
# while_loop from a supplied carry -> bit-identical trajectory to run_hartigan_kmeans_* built
# from the same init.
# ---------------------------------------------------------------------------------------
@eqx.filter_jit
def streamed_init_carry(
    data: Float[Array, "n d"],
    init_centers: Float[Array, "K d"],
) -> _HartiganCarry:
    """The post-Lloyd-init state the epoch loop starts from (assign + populations +
    recompute). Same lines as _run_streamed_hartigan's init block."""
    init_labels = assign_clusters(init_centers, data)
    cluster_sizes = jnp.bincount(init_labels, length=init_centers.shape[0])
    centers = compute_centers(data, init_labels, init_centers.shape[0])
    return _HartiganCarry(
        centers=centers,
        cluster_sizes=cluster_sizes,
        labels=init_labels,
        old_labels=init_labels - 1,
        loss=jnp.asarray(0.0),
        counter=jnp.asarray(0),
    )


@eqx.filter_jit
def streamed_init_carry_from_labels(
    data: Float[Array, "n d"],
    init_labels: Int[Array, " n"],
    n_clusters: int,
) -> _HartiganCarry:
    """The state the epoch loop starts from when the start is a PARTITION, not centroids.

    `init_labels` IS the starting grouping: the cluster sizes are its counts and the centres
    its block means, and no nearest-centroid assignment runs. That assignment exists only to
    manufacture a grouping from centroids, because Hartigan's criterion weights by cluster size
    and cannot be evaluated before one exists; a partition-defined scheme supplies the grouping,
    so running it anyway would discard it (see init_schemes.ASSIGNMENT_SCHEMES). Otherwise the
    same lines as streamed_init_carry, so resume_streamed_hartigan runs the identical epoch loop
    from it. `n_clusters` is a STATIC python int (filter_jit treats non-array arguments as
    static; bincount and compute_centers need K at trace time).
    """
    cluster_sizes = jnp.bincount(init_labels, length=n_clusters)
    centers = compute_centers(data, init_labels, n_clusters)
    return _HartiganCarry(
        centers=centers,
        cluster_sizes=cluster_sizes,
        labels=init_labels,
        old_labels=init_labels - 1,
        loss=jnp.asarray(0.0),
        counter=jnp.asarray(0),
    )


@eqx.filter_jit
def resume_streamed_hartigan(
    carry: _HartiganCarry,
    data: Float[Array, "n d"],
    max_iters: Int[Array, ""],
) -> _HartiganCarry:
    """The epoch while_loop of _run_streamed_hartigan from a supplied carry. `max_iters` is a
    traced array — matching the fused driver's compilation. Returns the final carry (read
    .counter for n_iters)."""
    return jax.lax.while_loop(
        cond_fun=lambda x: _hart_kmeans_stop_condition(x, max_iters=max_iters),
        body_fun=lambda c: _hartigan_kmeans_step(c, data),
        init_val=carry,
    )


# the single epoch step, jitted, for the epoch-2 isolated-first-pass measurement
streamed_epoch_step = eqx.filter_jit(_hartigan_kmeans_step)
