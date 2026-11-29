from functools import partial
from typing import Tuple

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from _common_functions_for_minibatch import (
    assign_clusters,
    compute_centroids,
    compute_loss,
)


@jax.jit
def _fill_empty_clusters(
    data: Float[Array, "n d"],
    labels: Int[Array, " n"],
    assign_centroids: Float[Array, "K d"],
    centroids: Float[Array, "K d"],
) -> Float[Array, "K d"]:
    """Give every cluster the assignment left empty one point -- the standard rule
    (scikit-learn's Lloyd; MATLAB kmeans' default EmptyAction 'singleton').

    Lloyd moves every point at once, so all members of a cluster can leave it in the same
    pass, each for a closer centroid. compute_centroids then returns the zero vector for that
    cluster, and without this rule a run could end with fewer than K clusters. Instead each
    empty cluster takes one of the points farthest from the centroid they were just assigned
    to (`assign_centroids`; the farthest goes to the lowest-numbered empty cluster). That
    point becomes a one-point cluster, and the clusters those points came from are re-averaged
    without them. The loss still falls: a moved point's cost drops to zero and its old cluster
    loses a far point. A cluster never gives away its only point.

    A pass with no empty cluster returns `centroids` itself (lax.cond), so a run in which no
    cluster ever empties is bit-identical to Lloyd without this rule.
    """
    n, n_clusters = labels.shape[0], centroids.shape[0]
    counts = jnp.zeros((n_clusters,), jnp.int32).at[labels].add(1)
    empty = counts == 0

    def fill(_):
        cn = jnp.sum(assign_centroids * assign_centroids, axis=1)               # (K,)
        xc = jnp.matmul(data, assign_centroids.T, precision="highest")          # (n, K)
        own = (jnp.take_along_axis(cn[None, :] - 2.0 * xc, labels[:, None], axis=1)[:, 0]
               + jnp.sum(data * data, axis=1))       # squared distance to its own centroid
        own = jnp.where(counts[labels] > 1, own, -jnp.inf)   # one-point clusters keep theirs
        far = jnp.argsort(-own)                              # farthest first; ties: lower index
        rank = jnp.cumsum(empty) - 1                         # 0, 1, ... over the empty clusters
        take = jnp.where(empty, far[jnp.clip(rank, 0, n - 1)], n)    # n = no point (dropped)
        moved = labels.at[take].set(jnp.arange(n_clusters), mode="drop")
        return compute_centroids(data, moved, n_clusters)

    return jax.lax.cond(jnp.any(empty), fill, lambda _: centroids, None)


@jax.jit
def _kmeans_step(
    carry: Tuple[
        Float[Array, "K d"],
        Int[Array, " n"],
        Int[Array, " n"],
        Float[Array, " max_steps"],
        Int,
    ],
    data: Float[Array, "n d"],
) -> Tuple[
    Float[Array, "K d"],
    Int[Array, " n"],
    Int[Array, " n"],
    Float[Array, " max_steps"],
    Int,
]:
    centroids, old_labels, _, loss, counter = carry

    labels = assign_clusters(centroids, data)
    centroids = _fill_empty_clusters(
        data, labels, centroids, compute_centroids(data, labels, centroids.shape[0]))
    # loss carried unchanged; the stop condition never reads it, so it is computed once after
    # the loop (run_lloyd_kmeans) instead of every pass. Callers that want a per-step loss
    # should compute it from the returned (centroids, labels).
    return (centroids, labels, old_labels, loss, counter + 1)


def _kmeans_stop_condition(
    carry: Tuple[
        Float[Array, "K d"],
        Int[Array, " n"],
        Int[Array, " n"],
        Float[Array, " max_steps"],
        Int,
    ],
    max_steps: Int,
) -> Bool:
    _, labels, old_labels, loss, counter = carry

    cond1 = jnp.any(labels != old_labels)
    cond2 = counter <= max_steps

    return cond1 & cond2


@partial(jax.jit, static_argnums=(2,))
def _run_lloyd_inner(data, init_centroids, max_iters):
    init_labels = assign_clusters(init_centroids, data)
    init_centroids = _fill_empty_clusters(
        data, init_labels, init_centroids,
        compute_centroids(data, init_labels, init_centroids.shape[0]))

    # old_labels seeded to init_labels - 1 so the first pass can't trip the stop condition;
    # loss/counter as concrete jax scalars so the while_loop carry types stay fixed
    # (mirrors _run_minibatch_hartigan_inner).
    carry = (init_centroids, init_labels, init_labels - 1, jnp.asarray(0.0), jnp.asarray(0))
    return jax.lax.while_loop(
        cond_fun=lambda c: _kmeans_stop_condition(c, max_steps=max_iters),
        body_fun=lambda c: _kmeans_step(c, data),
        init_val=carry,
    )


@partial(jax.jit, static_argnums=(2, 3))
def _run_lloyd_inner_from_labels(data, init_labels, n_clusters, max_iters):
    # Starting from a PARTITION. Lloyd's step from a grouping is "recompute the centroids,
    # then reassign", so the partition's block means are the first centroids and the loop's
    # first pass reassigns every point to the nearest of them -- an ordinary Lloyd iteration,
    # counted like the rest. _run_lloyd_inner instead has to manufacture a grouping from
    # centroids first; that assignment is init there and is not counted. Kept as a separate
    # function so the centroid path's traced graph is untouched.
    init_centroids = compute_centroids(data, init_labels, n_clusters)
    carry = (init_centroids, init_labels, init_labels - 1, jnp.asarray(0.0), jnp.asarray(0))
    return jax.lax.while_loop(
        cond_fun=lambda c: _kmeans_stop_condition(c, max_steps=max_iters),
        body_fun=lambda c: _kmeans_step(c, data),
        init_val=carry,
    )


def run_lloyd_kmeans(
    data: Float[Array, "n d"],
    init_centroids: Float[Array, "K d"],
    max_iters: Int = 1000,
    init_labels=None,
) -> Tuple[Float[Array, "K d"], Int[Array, " n"], Float, Int]:
    """
    Run Lloyd's k-means clustering algorithm from a given initial set of cluster centers,
    or from a given initial partition. A cluster that a pass leaves with no points takes the
    point farthest from its centroid (the standard rule; see _fill_empty_clusters), so every
    run ends with K non-empty clusters.

    **Arguments:**
        data: The data to cluster, shape (n, d).
        init_centroids: The initial centroids, shape (K, d). When `init_labels` is given it
            only carries K and its values are never read (the convention of
            run_minibatch_hartigan_kmeans_certified).
        max_iters: The maximum number of iterations to run the algorithm.
        init_labels: Optional starting partition, shape (n,), labels in [0, K). When given it
            IS the starting state: the first centroids are its block means, and no
            nearest-centroid assignment runs before the first iteration.
    **Returns:**
        centroids: The final centroids, shape (K, d).
        labels: The cluster labels for each data point, shape (n,).
        loss: The final k-means loss.
        counter: The number of iterations performed. From a partition this counts the first
            reassignment; from centroids the assignment that builds the first grouping is
            init and is not counted.
    """
    # data/init are TRACED args to the jitted inner (max_iters static), so the while_loop
    # compiles once per (shape, max_iters) and is reused across calls — no per-call
    # recompile, and the data array is never baked into the HLO as a constant.
    if init_labels is None:
        centroids, assigments, _, _loss, counter = _run_lloyd_inner(
            data, init_centroids, max_iters)
    else:
        centroids, assigments, _, _loss, counter = _run_lloyd_inner_from_labels(
            data, jnp.asarray(init_labels), init_centroids.shape[0], max_iters)
    loss = compute_loss(data, centroids, assigments)   # computed once from the final state
    return centroids, assigments, loss, counter
