import equinox as eqx
import jax.numpy as jnp
from cryojax.jax_util import filter_bmap
from jaxtyping import Array, Float, Int


class KMeansSolution(eqx.Module):
    centers: Float[Array, "K d"]
    labels: Int[Array, " n"]
    loss: Float[Array, " "]
    n_iterations: Int[Array, " "]

    def transform(self, data: Float[Array, "n d"]) -> Int[Array, " n"]:
        """
        Assign each data point to the nearest center.

        **Arguments:**
            data: The data to cluster, shape (n, d).
        **Returns:**
            labels: The cluster labels for each data point, shape (n,).
        """
        return assign_clusters(self.centers, data)


def compute_loss(
    data: Float[Array, "n d"],
    centers: Float[Array, "K d"],
    labels: Int[Array, " n"],
) -> Float[Array, " "]:
    """
    Compute the loss function for k-means clustering.

    **Arguments:**
        data: The data to cluster, shape (n, d).
        centers: The centers of the clusters, shape (K, d).
        labels: The cluster labels for each data point, shape (n,).
    **Returns:**
        loss: The loss function value.
    """
    return jnp.sum(jnp.square(data - centers[labels]))


def assign_clusters(
    centers: Float[Array, "K d"], data: Float[Array, "n d"], *, batch_size: int = 1000
) -> Int[Array, " n"]:
    """
    Assign each data point to the nearest center.

    **Arguments:**
        centers: The centers of the clusters, shape (K, d).
        data: The data to cluster, shape (n, d).
    **Returns:**
        labels: The cluster labels for each data point, shape (n,).
    """
    return filter_bmap(
        lambda x: _assign_data_point_to_cluster(centers, x),
        xs=data,
        batch_size=batch_size,
    )


@eqx.filter_vmap(in_axes=(None, 0))
def _assign_data_point_to_cluster(
    centers: Float[Array, "K d"], data_point: Float[Array, " d"]
) -> Int[Array, ""]:
    # squared distance (drop the monotonic sqrt: argmin is identical, one op cheaper)
    distances = jnp.sum(jnp.square(data_point - centers), axis=-1)
    return jnp.argmin(distances)


@eqx.filter_vmap(in_axes=(0, None, None))
def _compute_center(cluster, data, labels):
    num = jnp.sum(
        data,
        axis=0,
        where=jnp.where(labels == cluster, True, False)[:, None],
    )
    den = jnp.sum(jnp.where(labels == cluster, True, False)) + 1e-16
    return num / den


def compute_centers(
    data: Float[Array, "n d"],
    labels: Int[Array, " n"],
    n_clusters: Int[Array, ""] | int,
) -> Float[Array, "K d"]:
    """
    Update the centers of the clusters, given the data and cluster labels.

    **Arguments:**
        data: The data to cluster, shape (n, d).
        labels: The cluster labels for each data point, shape (n,).
        n_clusters: The number of clusters.
    **Returns:**
        centers: The updated centers, shape (K, d).
    """

    return _compute_center(jnp.arange(n_clusters), data, labels)


def compute_centers_in_place(
    centers: Float[Array, "K d"], data: Float[Array, "n d"], labels: Int[Array, " n"]
):
    return _compute_center(jnp.arange(centers.shape[0]), data, labels)
