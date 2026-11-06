## Code adapted from STHD: https://github.com/yi-zhang/STHD
## low neighbor count detection to mask some spots with local continuous low count in neighbors.

import matplotlib.pyplot as plt
import numpy as np
from numba import njit


def background_detector(
    adata, layer=None, threshold=50, n_neighs=4, n_rings=4, coord_type="grid"
):
    """Compute neighbor using spatial, default n_neighs =4, n_rings=2
    Add columns in adata.obs: 'neighbor_agg_counts', 'neighbor_agg_log_counts', 'low_count_region'
    Params
    ----------
    adata: scanpy obj with spatial coords
    threshold
        low count filter thresold. e.g. 50 cutoff for aggregated neighbor counts
    layer
        layer in adata used for neighbor counter filtering. should be the layer with raw counts. e.g. layer='count', defaul: adata.X
    n_rings = 2
        # number of rings to check on neighbors
    n_neighs
        For square shape, n_neighs=4. and coord_type = 'grid'
    coord_type
        For square shape, n_neighs=4. and coord_type = 'grid'

    """
    if layer == "count":
        adataX = adata.layers["count"]
    else:
        adataX = adata.X
    X = adata.obs.shape[0]  # n of spot
    D_raw = np.squeeze(
        np.asarray(adataX.sum(axis=1))
    )  # [X] per spot counts. IMPORTANT: DO NOT use .to_df - slow
    # print(D_raw[:10])
    p_background = D_raw.copy()
    sq.gr.spatial_neighbors(
        adata,
        spatial_key="spatial_grid",
        coord_type=coord_type,
        n_neighs=n_neighs,
        n_rings=n_rings,
    )
    A_csr = adata.obsp["spatial_distances"]  # [X, X]
    Acsr_row = A_csr.indptr
    Acsr_col = A_csr.indices
    Acsr_val = A_csr.data
    aggregate_neighbor(D_raw, p_background, Acsr_row, Acsr_col, Acsr_val, X)
    adata.obs["neighbor_agg_counts"] = p_background
    adata.obs["neighbor_agg_log_counts"] = np.log(p_background + 1)
    adata.obs["low_count_region"] = (p_background < threshold).astype(int)
    return adata

@njit
def csr_obtain_column_val_for_row(row, column, val, i):
    # get row i's non-zero items' column index
    row_start = row[i]
    row_end = row[i + 1]
    column_indices = column[row_start:row_end]
    values = val[row_start:row_end]
    return column_indices, values


@njit
def aggregate_neighbor(D_raw, p_background, row, column, val, X):
    for a in range(X):
        neighbors, distances = csr_obtain_column_val_for_row(row, column, val, a)
        for i in range(len(neighbors)):
            neighbor = neighbors[i]
            distance = distances[i]
            p_background[a] += D_raw[neighbor] / (distance + 1)
