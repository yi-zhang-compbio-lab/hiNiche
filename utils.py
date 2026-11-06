# -*- coding: utf-8 -*-
"""
Utility functions for hiNiche.

Sections
--------
1. Sparse helpers
2. Graph construction (spot / cell / niche KNN graphs)
3. Hierarchy construction (spot -> cell -> niche assignment matrices)
4. Mini-batch construction (spatial blocks, per-block subgraphs cached to disk)
5. Cell-level mini-batch construction (image-based data, no spots)
6. Post-training utilities (embedding merging, spot reassignment)
7. Poisson likelihood helpers
8. Plotting

Notation
--------
S_s2c : sparse [N_spot, N_cell]   spot-to-cell assignment
S_s2n : sparse [N_spot, N_niche]  spot-to-niche assignment
S_c2n : sparse [N_cell, N_niche]  cell-to-niche assignment
"""
import os
from collections import Counter

import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

import torch
import torch.nn.functional as F

from sklearn.neighbors import NearestNeighbors, BallTree
from sklearn.metrics import pairwise_distances
from sklearn.decomposition import TruncatedSVD
from scipy.spatial import KDTree
from scipy.ndimage import gaussian_filter

from tqdm import tqdm

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.colors import to_rgba, to_rgb
from matplotlib.lines import Line2D
from skimage.measure import find_contours


# =====================================================================
# 1. Sparse helpers
# =====================================================================

def sp_to_torch_sparse(x):
    """Convert a scipy sparse matrix or dense array to a coalesced torch sparse COO tensor (float32)."""
    if sp.issparse(x):
        x_sparse = torch.sparse_coo_tensor(
            torch.tensor(x.nonzero()).long(),
            torch.tensor(x.data, dtype=torch.float32),
            size=x.shape
        ).coalesce()
        return x_sparse
    else:
        x_sparse = torch.tensor(x, dtype=torch.float32).to_sparse()
        return x_sparse


# =====================================================================
# 2. Graph construction
# =====================================================================

def build_knn_graph(spatial_coords, k):
    """Build an undirected KNN graph without self-loops.

    Args:
        spatial_coords: [N, D] node coordinates (or features).
        k:              number of neighbors per node (excluding itself).

    Returns:
        List of (source, target) edges; both directions are included and
        duplicates are removed.
    """
    nbrs = NearestNeighbors(n_neighbors=k+1).fit(spatial_coords)
    _, indices = nbrs.kneighbors(spatial_coords)

    edge_list = []
    for i, neighbors in enumerate(indices):
        for j in neighbors:
            if i != j:  # skip self
                edge_list.append((int(i), int(j)))
                edge_list.append((int(j), int(i)))
    # remove duplicate edges
    edge_list = list(set(edge_list))

    return edge_list

def build_spot_knn_graph(spatial_coords, k):
    """Spot-level KNN graph built on spot coordinates."""
    spot_edges = build_knn_graph(spatial_coords, k)
    print(f"[Log] {len(spot_edges)} edges generated from {len(spatial_coords)} nodes (k={k})")
    return spot_edges


def build_cell_knn_graph(spatial_coords_px, S_s2c, k=4):
    """Cell-level KNN graph; each cell centroid is the mean coordinate of its spots.

    Args:
        spatial_coords_px: [N_spot, 2] spot coordinates.
        S_s2c:             sparse [N_spot, N_cell] spot-to-cell assignment.
        k:                 number of neighbors per cell.

    Returns:
        Edge list in the same format as `build_knn_graph`.
    """
    S_s2c = S_s2c.coalesce()
    rows, cols = S_s2c.indices().cpu().numpy()
    N_cell = S_s2c.size(1)
    coords = np.asarray(spatial_coords_px)          # plain ndarray (avoid AnnData views)

    cell_centroids = np.zeros((N_cell, 2))
    cell_counts    = np.zeros(N_cell)
    np.add.at(cell_centroids, cols, coords[rows])   # vectorized accumulation
    np.add.at(cell_counts,    cols, 1)

    valid = cell_counts > 0
    cell_centroids[valid] /= cell_counts[valid, None]

    cell_edges = build_knn_graph(cell_centroids, k)
    print(f"[Log] {len(cell_edges)} edges generated from {N_cell} nodes (k={k})")
    return cell_edges

# =====================================================================
# 3. Hierarchy construction (spot -> cell -> niche)
# =====================================================================

def spot2cell_nuclieseg(
    spatial_coords_px,
    labels_sparse,
    max_spots_per_cell=100,
    min_spots_per_cell=3
):
    """Build the spot-to-cell assignment from a nuclei segmentation mask.

    Each spot is assigned to the nucleus label at its pixel location. Cells
    with too many or too few spots are removed. A histogram of spots per
    cell before / after filtering is also drawn (closed without display).

    Args:
        spatial_coords_px:  [N_spot, 2] spot pixel coordinates (x, y).
        labels_sparse:      [H, W] nuclei label image (0 = background).
        max_spots_per_cell: cells with more spots are removed.
        min_spots_per_cell: cells with fewer spots are removed.

    Returns:
        S:               torch sparse [N_spot, N_valid_cells] spot-to-cell assignment.
        background_mask: np.ndarray [N_spot] bool, True if the spot falls on
                         background or on a filtered-out cell.
    """
    N_spot = spatial_coords_px.shape[0]
    height, width = labels_sparse.shape

    # Pass 1: count spots per raw cell label
    raw_label_counter = Counter()
    spot_raw_labels = np.zeros(N_spot, dtype=np.int64)

    for i, (x, y) in enumerate(spatial_coords_px):
        x, y = round(x), round(y)

        if x < 0 or x >= width or y < 0 or y >= height:
            continue

        label = labels_sparse[y, x]
        spot_raw_labels[i] = label

        if label != 0:
            raw_label_counter[label] += 1

    raw_labels_sorted = sorted(raw_label_counter.keys())
    spot_counts_per_cell_before = np.array(
        [raw_label_counter[l] for l in raw_labels_sorted], dtype=int
    )

    # Keep cells whose spot count is within [min, max]
    valid_cell_labels = [
        l for l in raw_labels_sorted
        if min_spots_per_cell <= raw_label_counter[l] <= max_spots_per_cell
    ]

    filtered_cell_labels_too_large = set(
        l for l in raw_labels_sorted if raw_label_counter[l] > max_spots_per_cell
    )
    filtered_cell_labels_too_small = set(
        l for l in raw_labels_sorted if raw_label_counter[l] < min_spots_per_cell
    )
    filtered_cell_labels = filtered_cell_labels_too_large | filtered_cell_labels_too_small

    spot_counts_per_cell_after = np.array(
        [raw_label_counter[l] for l in valid_cell_labels], dtype=int
    )

    print(f"[Log] Active Cells (before filtering): {len(raw_labels_sorted)}")
    print(f"[Log] Valid Cells ({min_spots_per_cell} <= spots <= {max_spots_per_cell}): {len(valid_cell_labels)}")
    print(f"[Log] Filtered Cells (< {min_spots_per_cell} spots): {len(filtered_cell_labels_too_small)}")
    print(f"[Log] Filtered Cells (> {max_spots_per_cell} spots): {len(filtered_cell_labels_too_large)}")

    # Raw label -> new column index
    cell_map = {label: idx for idx, label in enumerate(valid_cell_labels)}
    N_cells = len(valid_cell_labels)

    # Pass 2: build the filtered S
    rows, cols, vals = [], [], []
    background_mask = np.zeros(N_spot, dtype=bool)

    for i in range(N_spot):
        label = spot_raw_labels[i]

        if label == 0:
            background_mask[i] = True
            continue

        if label in filtered_cell_labels:
            background_mask[i] = True
            continue

        rows.append(i)
        cols.append(cell_map[label])
        vals.append(1)

    S = sp.coo_matrix((vals, (rows, cols)), shape=(N_spot, N_cells))
    S = sp_to_torch_sparse(S)

    # Histograms before / after filtering
    fig, axes = plt.subplots(1, 2, figsize=(6, 3), dpi=300)

    # before
    if len(spot_counts_per_cell_before) > 0:
        axes[0].hist(
            spot_counts_per_cell_before,
            bins=min(20, len(np.unique(spot_counts_per_cell_before))),
            color="#f28fb0",
            edgecolor="white",
            alpha=0.8
        )
        axes[0].axvline(spot_counts_per_cell_before.mean(), color='red', linestyle='--', label=f'Mean: {spot_counts_per_cell_before.mean():.1f}')
        axes[0].set_title("Before filtering")
        axes[0].set_xlabel("Spot counts per nuclei")
        axes[0].set_ylabel("Nuclei counts")
        axes[0].legend()

    # after
    if len(spot_counts_per_cell_after) > 0:
        axes[1].hist(
            spot_counts_per_cell_after,
            bins=min(20, len(np.unique(spot_counts_per_cell_after))),
            color="#f28fb0",
            edgecolor="white",
            alpha=0.8
        )
        axes[1].axvline(spot_counts_per_cell_after.mean(), color='red', linestyle='--', label=f'Mean: {spot_counts_per_cell_after.mean():.1f}')

        axes[1].set_title("After filtering")
        axes[1].set_xlabel("Spot counts per nuclei")
        axes[1].set_ylabel("Nuclei counts")
        axes[1].legend()

    plt.tight_layout()
    plt.close()

    return S, background_mask

def spot2niche_by_cell_knn(spatial_coords, S_s2c, k_niche):
    """KNN-based niche construction: each niche = a center cell and its k nearest cells (including itself).

    Compared with the radius version (`spot2niche_by_cell`), every niche has
    exactly `k_niche` member cells regardless of local density, so the number
    of non-zeros in S_c2n grows linearly with the number of cells instead of
    with radius^2.

    Args:
        spatial_coords: [N_spot, 2] spot coordinates.
        S_s2c:          sparse [N_spot, N_cell] spot-to-cell assignment.
        k_niche:        number of nearest cells per niche (including the center cell).
    Returns:
        S_s2n [N_spot, N_active], spot_niche_mask [N_spot] bool (True = spot in no niche),
        active_niche_indices (global cell index of each niche center),
        S_c2n [N_cell, N_active] exact cell-to-niche membership.
    """
    S_s2c = S_s2c.coalesce()
    indices = S_s2c.indices()
    rows, cols = indices[0].cpu().numpy(), indices[1].cpu().numpy()

    N_spot = spatial_coords.shape[0]
    N_cell = S_s2c.size(1)

    # 1. Cell centroids
    cell_centroids = np.zeros((N_cell, 2))
    cell_counts = np.zeros(N_cell)
    np.add.at(cell_centroids, cols, spatial_coords[rows])
    np.add.at(cell_counts, cols, 1)
    valid_cells = cell_counts > 0
    cell_centroids[valid_cells] /= cell_counts[valid_cells, np.newaxis]

    # 2. Build the tree on valid cells only; each niche takes k nearest cells (including itself)
    valid_idx = np.where(valid_cells)[0]                 # niche centers = valid cells
    if len(valid_idx) == 0:
        print("[Warning] No valid cells found.")
        return torch.sparse_coo_tensor(size=(N_spot, 0)), np.ones(N_spot, dtype=bool), valid_idx
    tree = BallTree(cell_centroids[valid_idx])
    k = int(min(k_niche, len(valid_idx)))
    knn = tree.query(cell_centroids[valid_idx], k=k, return_distance=False)   # [N_active, k], indices into valid_idx

    active_niche_indices = valid_idx                     # niche j <-> global cell valid_idx[j]
    N_active = len(active_niche_indices)

    # 3. Cell-to-niche membership M [N_cell, N_active]: M[c, j] = 1 iff cell c is among the k nearest cells of niche j
    niche_cols   = np.repeat(np.arange(N_active), k)     # niche column index
    member_cells = valid_idx[knn.reshape(-1)]            # global index of member cells
    M = torch.sparse_coo_tensor(
        torch.tensor(np.stack([member_cells, niche_cols]), dtype=torch.long),
        torch.ones(member_cells.shape[0], dtype=torch.float32),
        (N_cell, N_active)
    ).coalesce()

    # 4. S_s2n = binarize(S_s2c @ M): a spot belongs to niche j iff its cell is a member of niche j
    S_s2n = torch.sparse.mm(S_s2c, M).coalesce()
    S_s2n = torch.sparse_coo_tensor(
        S_s2n.indices(), (S_s2n.values() > 0).float(), S_s2n.shape).coalesce()

    # 5. Spot-level background mask: spots that belong to no niche
    has_niche = torch.zeros(N_spot, dtype=torch.bool)
    if S_s2n.indices().numel() > 0:
        has_niche[S_s2n.indices()[0].unique()] = True
    spot_niche_mask = (~has_niche).numpy()

    print(f"[Log] Active Niches: {N_active}, Cells per Niche (k): {k}")
    # M is the exact cell-to-niche matrix (S_c2n_all); passing it to
    # build_subgraph_data avoids the dense solve in estimate_S.
    return S_s2n, spot_niche_mask, active_niche_indices, M

def spot2cell_from_assignment(cell_assignment,
                              max_spots_per_cell=100,
                              min_spots_per_cell=3):
    """Filter and rebuild an existing spot-to-cell assignment matrix.

    Same contract as `spot2cell_nuclieseg`, but starts from a precomputed sparse
    assignment (N_spot x N_cell; non-zero = spot belongs to cell, 0 = background).
    Cells are filtered by spot count, columns are re-indexed and values binarized.

    Args:
        cell_assignment:    sparse or dense [N_spot, N_cell] assignment matrix.
        max_spots_per_cell: cells with more spots are removed.
        min_spots_per_cell: cells with fewer spots are removed.

    Returns:
        S:               torch sparse [N_spot, N_valid_cells].
        background_mask: np.ndarray [N_spot] bool, True = background or filtered out.
    """
    S_in = sp.csr_matrix(cell_assignment)
    S_in.eliminate_zeros()
    N_spot, N_cell = S_in.shape

    # Spots per cell = number of non-zeros in each column
    spots_per_cell = S_in.getnnz(axis=0)
    valid_cols = np.where((spots_per_cell >= min_spots_per_cell) &
                          (spots_per_cell <= max_spots_per_cell))[0]

    print(f"[Log] Active Cells (before filtering): {int((spots_per_cell > 0).sum())}")
    print(f"[Log] Valid Cells ({min_spots_per_cell} <= spots <= {max_spots_per_cell}): {len(valid_cols)}")
    print(f"[Log] Filtered Cells (< {min_spots_per_cell} spots): {int(((spots_per_cell > 0) & (spots_per_cell < min_spots_per_cell)).sum())}")
    print(f"[Log] Filtered Cells (> {max_spots_per_cell} spots): {int((spots_per_cell > max_spots_per_cell).sum())}")

    # Keep valid cells only, re-index columns, binarize values
    S_sub = S_in[:, valid_cols]
    background_mask = np.asarray(S_sub.getnnz(axis=1)).ravel() == 0   # spots not assigned to any cell after filtering

    S_coo = S_sub.tocoo()
    S = sp_to_torch_sparse(sp.coo_matrix((np.ones(S_coo.nnz), (S_coo.row, S_coo.col)),
                                         shape=(N_spot, len(valid_cols))))
    return S, background_mask

def spot2cell_bin(spatial_coords, size=4):
    """Aggregate small bins into larger bins (e.g. 2 um -> 8 um).

    Args:
        spatial_coords: np.ndarray [N, 2] or pd.DataFrame with grid coordinates
                        (array_row, array_col).
        size:           aggregation factor, e.g. 4 merges 4x4 = 16 small bins into one large bin.

    Returns:
        S:             torch sparse [N_small, N_large] aggregation matrix mapping small bins to large bins.
        binned_coords: pd.DataFrame with the coordinates of the large bins (array_row, array_col).
    """

    # Parse input
    if isinstance(spatial_coords, pd.DataFrame):
        array_row = spatial_coords['array_row'].values
        array_col = spatial_coords['array_col'].values
    else:
        array_row = spatial_coords[:, 0]
        array_col = spatial_coords[:, 1]

    N_small = len(array_row)

    # Large-bin coordinates
    binned_row = array_row // size
    binned_col = array_col // size

    # Unique ID for each large bin
    binned_ids = list(zip(binned_row, binned_col))
    unique_bins = sorted(set(binned_ids))
    bin_to_idx = {b: i for i, b in enumerate(unique_bins)}
    N_large = len(unique_bins)

    # Sparse aggregation matrix S [N_small, N_large]
    rows = torch.arange(N_small, dtype=torch.long)
    cols = torch.tensor([bin_to_idx[(r, c)] for r, c in binned_ids], dtype=torch.long)
    vals = torch.ones(N_small, dtype=torch.float32)

    S = torch.sparse_coo_tensor(
        torch.stack([rows, cols]),
        vals,
        (N_small, N_large)
    ).coalesce()

    # Coordinates of the aggregated bins
    binned_coords = pd.DataFrame({
        'array_row': [b[0] for b in unique_bins],
        'array_col': [b[1] for b in unique_bins]
    })
    print(f"[Log] Active Cells: {N_large}")

    return S, binned_coords

def spot2niche_bin(spatial_coords, cell_background_mask, niche_size=16):
    """Assign spots to square grid niches and drop niches that contain no cells.

    Args:
        spatial_coords:       [N_spot, 2] spot coordinates.
        cell_background_mask: [N_spot] cell-level background mask (True = no cell).
        niche_size:           side length of each niche.

    Returns:
        S_s2d:                 torch sparse [N_spot, N_valid_niche].
        niche_background_mask: np.ndarray [N_spot], True if the spot's niche has no cell.
    """
    cell_background_mask = np.array(cell_background_mask)
    N_spot = spatial_coords.shape[0]

    # === Step 1: raw niche id of each spot ===
    min_x, min_y = spatial_coords[:,0].min(), spatial_coords[:,1].min()
    coords_aligned = spatial_coords - np.array([min_x, min_y])

    niche_x = (coords_aligned[:, 0] // niche_size).astype(int)
    niche_y = (coords_aligned[:, 1] // niche_size).astype(int)
    max_x = niche_x.max() + 1

    raw_niche_ids = niche_y * max_x + niche_x

    # === Step 2: check whether each niche contains any cell ===
    unique_niches = np.unique(raw_niche_ids)
    niche_has_cell = {}

    for d in unique_niches:
        spots_in_niche = np.where(raw_niche_ids == d)[0]
        # keep the niche if any of its spots is non-background
        has_cell = np.any(~cell_background_mask[spots_in_niche])
        niche_has_cell[d] = has_cell

    # === Step 3: re-index valid niches ===
    valid_niches = [d for d in unique_niches if niche_has_cell[d]]
    niche_remap = {old: new for new, old in enumerate(valid_niches)}
    N_valid_niche = len(valid_niches)

    # === Step 4: build S_s2d and niche_background_mask ===
    rows, cols, vals = [], [], []
    niche_background_mask = np.zeros(N_spot, dtype=bool)

    for i in range(N_spot):
        raw_d = raw_niche_ids[i]
        if raw_d in niche_remap:
            rows.append(i)
            cols.append(niche_remap[raw_d])
            vals.append(1)
        else:
            # this spot's niche contains no cell
            niche_background_mask[i] = True

    S_s2d = sp.coo_matrix((vals, (rows, cols)), shape=(N_spot, N_valid_niche))
    S_s2d = sp_to_torch_sparse(S_s2d)

    return S_s2d, niche_background_mask

def build_cell_niche_mapping_knn(cell_coords, k_niche, min_neighbors=0):
    """KNN-based cell-to-niche mapping (image-based data): each niche = a center cell and its k nearest cells.

    Compared with `build_cell_niche_mapping_radius`, every niche has exactly k
    cells regardless of density, so nnz(S_c2n) = k * N_cell (linear) instead
    of growing with radius^2.

    Args:
        cell_coords:   np.ndarray [N_cell, 2].
        k_niche:       number of nearest cells per niche (including the center).
        min_neighbors: kept for signature compatibility with the radius version; ignored.

    Returns:
        Same contract and order as `build_cell_niche_mapping_radius`:
        S_c2n [N_cell, N_active], active_niche_indices, niche_background_mask.
    """
    N_cell = cell_coords.shape[0]
    if N_cell == 0:
        return torch.sparse_coo_tensor(size=(0, 0)), np.array([]), np.ones(0, dtype=bool)

    # 1. Each cell is a niche center; take its k nearest cells (including itself)
    cell_tree = BallTree(cell_coords)
    k = int(min(k_niche, N_cell))
    knn = cell_tree.query(cell_coords, k=k, return_distance=False)   # [N_cell, k], row = niche center

    active_niche_indices = np.arange(N_cell)     # every cell is a niche center
    N_active = N_cell

    # 2. S_c2n[c, j] = 1 iff cell c is among the k nearest cells of niche j (center cell j)
    niche_cols_idx = np.repeat(np.arange(N_active), k)   # niche j
    cell_rows_idx  = knn.reshape(-1)                     # member cell c
    S_c2n = torch.sparse_coo_tensor(
        torch.tensor(np.stack([cell_rows_idx, niche_cols_idx]), dtype=torch.long),
        torch.ones(cell_rows_idx.shape[0], dtype=torch.float32),
        (N_cell, N_active)
    ).coalesce()

    # 3. Background mask: cells in no niche (essentially empty with KNN,
    #    since every cell is at least in its own niche)
    in_niche = np.zeros(N_cell, dtype=bool)
    in_niche[np.unique(cell_rows_idx)] = True
    niche_background_mask = ~in_niche

    print(f"[Log] Active niches: {N_active}, Cells per niche (k): {k}")
    return S_c2n, active_niche_indices, niche_background_mask

def build_cell_niche_mapping(spatial_coords_px, niche_size=16):
    """Grid-based cell-to-niche mapping from cell centroid positions.

    Args:
        spatial_coords_px: np.ndarray [N_cell, 2] cell centroid pixel coordinates (x, y).
        niche_size:        side length of each niche (pixels).

    Returns:
        S_c2n:                 torch sparse [N_cell, N_niche] cell-to-niche matrix.
        niche_background_mask: np.ndarray [N_niche] bool, True if the niche contains no cell.
    """
    N_cell = len(spatial_coords_px)

    # Shift to local coordinates (minimum = 0)
    coords = spatial_coords_px - spatial_coords_px.min(axis=0)

    # Spatial extent
    x_max = int(np.ceil(coords[:, 0].max())) + 1
    y_max = int(np.ceil(coords[:, 1].max())) + 1

    # Niche grid
    n_x = int(np.ceil(x_max / niche_size))
    n_y = int(np.ceil(y_max / niche_size))
    N_niche = n_x * n_y

    print(f"[Log] Spatial range: {x_max} x {y_max}")
    print(f"[Log] Niche grid: {n_x} x {n_y} = {N_niche} niches")
    print(f"[Log] Niche size: {niche_size} px")

    # Niche of each cell
    cell_x = coords[:, 0].astype(int)
    cell_y = coords[:, 1].astype(int)

    cell_niche_x = np.clip(cell_x // niche_size, 0, n_x - 1)
    cell_niche_y = np.clip(cell_y // niche_size, 0, n_y - 1)

    # niche_id = by * n_x + bx
    cell_niche_id = cell_niche_y * n_x + cell_niche_x

    # Sparse S_c2n
    rows = np.arange(N_cell)
    cols = cell_niche_id
    vals = np.ones(N_cell, dtype=np.float32)

    S_c2n = sp.coo_matrix((vals, (rows, cols)), shape=(N_cell, N_niche))

    # Convert to torch sparse tensor
    S_c2n_torch = torch.sparse_coo_tensor(
        torch.tensor(np.array([rows, cols]), dtype=torch.long),
        torch.tensor(vals, dtype=torch.float32),
        size=(N_cell, N_niche)
    ).coalesce()

    # niche_background_mask
    niche_cell_counts = np.array(S_c2n.sum(axis=0)).flatten()
    niche_background_mask = niche_cell_counts == 0

    print(f"[Log] Total cells: {N_cell}")
    print(f"[Log] Niches with cells: {np.sum(~niche_background_mask)}")
    print(f"[Log] Background niches: {np.sum(niche_background_mask)}")

    return S_c2n_torch, niche_background_mask


# =====================================================================
# 4. Mini-batch construction (sequencing-based data)
# =====================================================================

def make_block_masks(spatial_coords, Patch_size=512, halo=32, S_s2c=None, S_s2n=None):
    """Split the slide into square spatial blocks and build per-block masks.

    Each spot belongs to exactly one block ("core"); the "all" mask additionally
    includes a halo of width `halo` around the block. Cell / niche masks are
    derived from the spot masks through S_s2c / S_s2n.

    Args:
        spatial_coords: [N_spot, 2] spot grid coordinates.
        Patch_size:     block side length (same unit as spatial_coords).
        halo:           halo width around each block.
        S_s2c:          sparse [N_spot, N_cell].
        S_s2n:          sparse [N_spot, N_niche].

    Returns:
        result:    dict of dense bool tensors [n_blocks, N_entity] with keys
                   {spot,cell,niche}_level_{all,core}.
        block_ids: list of (bx, by) block coordinates.
    """
    coords = spatial_coords - spatial_coords.min(axis=0)
    x, y = coords[:, 0].astype(int), coords[:, 1].astype(int)

    x_max_global = x.max() + 1
    y_max_global = y.max() + 1

    n_x = int(np.ceil(x_max_global / Patch_size))
    n_y = int(np.ceil(y_max_global / Patch_size))
    block_ids = [(bx, by) for bx in range(n_x) for by in range(n_y)]
    n_blocks = len(block_ids)
    n_spots = len(x)

    spot_block_x = np.clip(x // Patch_size, 0, n_x - 1)
    spot_block_y = np.clip(y // Patch_size, 0, n_y - 1)
    arange = np.arange(n_spots)

    print(f"[Log] Generating spot masks for {n_blocks} blocks...")

    # === core: each spot belongs to exactly one block (linear block index i = bx * n_y + by) ===
    core_lin = spot_block_x * n_y + spot_block_y
    spot_masks_core = np.zeros((n_blocks, n_spots), dtype=bool)
    spot_masks_core[core_lin, arange] = True

    # === all (with halo): only check the blocks neighboring each spot ===
    rad = int(np.ceil(halo / Patch_size))    # number of blocks spanned by the halo, usually 1
    spot_masks_all = np.zeros((n_blocks, n_spots), dtype=bool)
    for dx in range(-rad, rad + 1):
        bx = spot_block_x + dx
        for dy in range(-rad, rad + 1):
            by = spot_block_y + dy
            valid = (bx >= 0) & (bx < n_x) & (by >= 0) & (by < n_y)
            # halo extent of block (bx, by), clipped to the slide
            x_min = np.maximum(bx * Patch_size - halo, 0)
            x_max = np.minimum((bx + 1) * Patch_size + halo, x_max_global)
            y_min = np.maximum(by * Patch_size - halo, 0)
            y_max = np.minimum((by + 1) * Patch_size + halo, y_max_global)
            inside = valid & (x >= x_min) & (x < x_max) & (y >= y_min) & (y < y_max)
            sel = np.where(inside)[0]
            if sel.size:
                spot_masks_all[bx[sel] * n_y + by[sel], sel] = True

    spot_masks_all = torch.from_numpy(spot_masks_all)
    spot_masks_core = torch.from_numpy(spot_masks_core)

    # === cell / niche masks (sparse matmul) ===
    cell_masks_all, cell_masks_core = compute_entity_masks_matmul(
        spot_masks_all, spot_masks_core, S_s2c)
    niche_masks_all, niche_masks_core = compute_entity_masks_matmul(
        spot_masks_all, spot_masks_core, S_s2n)

    result = {
        "spot_level_all": spot_masks_all,
        "spot_level_core": spot_masks_core,
        "cell_level_all": cell_masks_all,
        "cell_level_core": cell_masks_core,
        "niche_level_all": niche_masks_all,
        "niche_level_core": niche_masks_core,
    }

    return result, block_ids

def compute_entity_masks_matmul(spot_masks_all, spot_masks_core, S):
    """Propagate block masks to a higher level: an entity is in a block if any of its spots is.

    Uses sparse matmul to avoid large dense float64 matrices.

    Args:
        spot_masks_all, spot_masks_core: bool tensors [n_blocks, N_spot].
        S:                               sparse [N_spot, N_entity].

    Returns:
        (entity_all, entity_core): bool tensors [n_blocks, N_entity].
    """
    S_sp = S.coalesce()
    idx = S_sp.indices().numpy()
    val = S_sp.values().numpy()
    S_scipy = sp.csr_matrix((val, (idx[0], idx[1])), shape=S_sp.shape)

    # Block masks as sparse float32 (each block covers only a few spots)
    M_all  = sp.csr_matrix(spot_masks_all.numpy()).astype(np.float32)
    M_core = sp.csr_matrix(spot_masks_core.numpy()).astype(np.float32)

    entity_all  = (M_all  @ S_scipy) > 0        # sparse @ sparse
    entity_core = (M_core @ S_scipy) > 0

    return (torch.from_numpy(entity_all.toarray()),
            torch.from_numpy(entity_core.toarray()))

def batch_S(S, row_mask, col_mask):
    """Extract the sub-matrix of S selected by row_mask and col_mask (indices re-mapped).

    Args:
        S:        torch sparse [N_row, N_col].
        row_mask: torch.BoolTensor [N_row].
        col_mask: torch.BoolTensor [N_col].

    Returns:
        S_sub: torch sparse [N_row_sub, N_col_sub].
    """
    S = S.coalesce()
    rows, cols = S.indices()
    values = S.values()

    # Keep entries whose row and column are both selected
    keep = row_mask[rows] & col_mask[cols]
    rows_keep, cols_keep, vals_keep = rows[keep], cols[keep], values[keep]

    # Re-map rows
    row_idx = torch.where(row_mask)[0]
    row_map = torch.zeros(S.size(0), dtype=torch.long)
    row_map[row_idx] = torch.arange(len(row_idx))
    rows_remap = row_map[rows_keep]

    # Re-map columns
    col_idx = torch.where(col_mask)[0]
    col_map = torch.zeros(S.size(1), dtype=torch.long)
    col_map[col_idx] = torch.arange(len(col_idx))
    cols_remap = col_map[cols_keep]

    # Build the sub-matrix
    S_sub = torch.sparse_coo_tensor(
        torch.stack([rows_remap, cols_remap]),
        vals_keep,
        (len(row_idx), len(col_idx))
    ).coalesce()

    return S_sub

def estimate_S(S1, S2):
    """Least-squares estimate of S3 such that S1 @ S3 ~= S2.

    Used to estimate S_c2n from S_s2c (S1) and S_s2n (S2) when the exact
    cell-to-niche matrix is not available. Solves (S1^T S1 + eps I) S3 = S1^T S2
    densely, so it is O(K^3) in the number of cells.

    Returns:
        S3 as a torch sparse tensor [K1, K2].
    """
    lhs = (S1.t() @ S1).to_dense()     # [K1, K1]
    rhs = (S1.t() @ S2).to_dense()     # [K1, K2]

    reg = 1e-8 * torch.eye(lhs.shape[0])
    S3 = torch.linalg.solve(lhs + reg, rhs)
    S3 = sp_to_torch_sparse(S3)
    return S3

class BatchObj():
    """Container for one mini-batch (spatial block); saved to / loaded from disk as a .pt file."""

    def __init__(self):
        self.x_input = None

        self.S = {}           # assignment matrices within the block, e.g. "s2c", "c2n"
        self.D_inv_S = {}
        self.F = {}           # precomputed Poisson log-likelihood per level (core units only)
        self.n_raw = {}       # raw counts of core units per level (for the mixture likelihood)

        self.adj = {}         # spot-level adjacency over all nodes in the block
        self.adj_core = {}    # adjacency restricted to core nodes, per level

        self.background_mask = {} # background mask of each level

        self.node_idx = {}    # global node (spot/cell/niche) indices in this batch
        self.core_mask = {}   # core node (spot/cell/niche) mask in this batch

    def _move_to_device(self, obj, device):
        if torch.is_tensor(obj):
            return obj.to(device)
        elif isinstance(obj, dict):
            return {k: self._move_to_device(v, device) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._move_to_device(v, device) for v in obj]
        elif isinstance(obj, tuple):
            return tuple(self._move_to_device(v, device) for v in obj)
        else:
            return obj

    def to(self, device):
        """Move all tensors in the batch to `device` (in place) and return self."""
        self.x_input = self._move_to_device(self.x_input, device)

        self.S = self._move_to_device(self.S, device)
        self.D_inv_S = self._move_to_device(self.D_inv_S, device)
        self.F = self._move_to_device(self.F, device)
        self.n_raw = self._move_to_device(self.n_raw, device)

        self.adj = self._move_to_device(self.adj, device)
        self.adj_core = self._move_to_device(self.adj_core, device)

        self.background_mask = self._move_to_device(self.background_mask, device)

        self.node_idx = self._move_to_device(self.node_idx, device)
        self.core_mask = self._move_to_device(self.core_mask, device)

        return self

def _csr_rows_to_torch(X_csr, rows_np, n_cols):
    """Slice a subset of rows from a CSR matrix into a torch sparse tensor; O(nnz of selected rows)."""
    sub = X_csr[rows_np].tocoo()
    return torch.sparse_coo_tensor(
        torch.from_numpy(np.vstack([sub.row, sub.col])).long(),
        torch.from_numpy(sub.data).float(),
        (len(rows_np), n_cols),
    ).coalesce()

def _csr_induced_to_torch(A_csr, idx_np):
    """Induced subgraph A[idx][:, idx] as a torch sparse tensor."""
    sub = A_csr[idx_np][:, idx_np].tocoo()
    return torch.sparse_coo_tensor(
        torch.from_numpy(np.vstack([sub.row, sub.col])).long(),
        torch.from_numpy(sub.data).float(),
        (len(idx_np), len(idx_np)),
    ).coalesce()

def build_subgraph_data(adata, ref_matrix, spot_edges, cell_edges, niche_edges,
                        S_s2c_all, S_s2n_all, S_c2n_all, background_mask, batch_mask, block_ids, save_dir):
    """Build per-block subgraph data and save each block to disk as a .pt file.

    Blocks are written one at a time (not accumulated in memory) to keep the
    memory peak low. Empty blocks are skipped.

    Args:
        adata:           AnnData with obsm["X_input"] (model input) and obsm["X_mle"] (raw counts).
        ref_matrix:      [G, T] reference expression profiles; None skips likelihood precomputation.
        spot_edges, cell_edges, niche_edges: edge lists of the three graphs.
        S_s2c_all:       sparse [N_spot, N_cell].
        S_s2n_all:       sparse [N_spot, N_niche].
        S_c2n_all:       exact sparse [N_cell, N_niche]; if None it is estimated with `estimate_S`.
        background_mask: dict of per-spot background masks.
        batch_mask, block_ids: output of `make_block_masks`.
        save_dir:        directory for the block files.

    Returns:
        List of saved file paths (can be fed to the training data loader).
    """
    os.makedirs(save_dir, exist_ok=True)

    if ref_matrix is not None:
        lambda_gt = torch.tensor(ref_matrix, dtype=torch.float32)

    # ========== 1. Global data as scipy CSR (fast row / subgraph slicing) ==========
    X_input_csr = adata.obsm["X_input"].tocsr()
    X_mle_csr   = adata.obsm["X_mle"].tocsr()
    n_in_cols, n_mle_cols = X_input_csr.shape[1], X_mle_csr.shape[1]

    N_spot = X_input_csr.shape[0]
    N_cell = S_s2c_all.size(1)

    def build_adj_csr(edges, n_nodes):
        e = np.asarray(edges)
        return sp.coo_matrix(
            (np.ones(e.shape[0], dtype=np.float32), (e[:, 0], e[:, 1])),
            shape=(n_nodes, n_nodes),
        ).tocsr()

    N_niche = S_s2n_all.size(1)
    adj_spot_csr  = build_adj_csr(spot_edges,  N_spot)
    adj_cell_csr  = build_adj_csr(cell_edges,  N_cell)
    adj_niche_csr = build_adj_csr(niche_edges, N_niche)   # niche graph

    # ========== 2. Batch masks ==========
    spot_masks_all,  spot_masks_core  = batch_mask["spot_level_all"],  batch_mask["spot_level_core"]
    cell_masks_all,  cell_masks_core  = batch_mask["cell_level_all"],  batch_mask["cell_level_core"]
    niche_masks_all, niche_masks_core = batch_mask["niche_level_all"], batch_mask["niche_level_core"]

    # ========== 3. Iterate over blocks, build and save each one ==========
    saved_paths = []
    n_saved = 0
    for i in tqdm(range(len(block_ids)), desc="[Log] Building & saving mini-batches"):
        spot_mask_all,  spot_mask_core  = spot_masks_all[i],  spot_masks_core[i]
        cell_mask_all,  cell_mask_core  = cell_masks_all[i],  cell_masks_core[i]
        niche_mask_all, niche_mask_core = niche_masks_all[i], niche_masks_core[i]

        spot_idx,  spot_idx_core  = torch.where(spot_mask_all)[0],  torch.where(spot_mask_core)[0]
        cell_idx,  cell_idx_core  = torch.where(cell_mask_all)[0],  torch.where(cell_mask_core)[0]
        niche_idx, niche_idx_core = torch.where(niche_mask_all)[0], torch.where(niche_mask_core)[0]

        # Skip empty blocks
        if len(spot_idx_core) == 0 or len(cell_idx_core) == 0 or len(niche_idx_core) == 0:
            continue

        Batch = BatchObj()
        spot_np = spot_idx.numpy()
        cell_np = cell_idx.numpy()

        # --- Spot ---
        Batch.node_idx["spot"]  = spot_idx
        Batch.core_mask["spot"] = torch.isin(spot_idx, spot_idx_core)

        x_sparse_b     = _csr_rows_to_torch(X_input_csr, spot_np, n_in_cols)
        x_raw_sparse_b = _csr_rows_to_torch(X_mle_csr,   spot_np, n_mle_cols)
        Batch.x_input = x_sparse_b

        if ref_matrix is not None:
            x_depth = x_raw_sparse_b.sum(dim=1).to_dense()
            Batch.F["spot"] = precompute_F(x_raw_sparse_b, x_depth, lambda_gt)[Batch.core_mask["spot"]]

        adj_spot_b = _csr_induced_to_torch(adj_spot_csr, spot_np)
        Batch.adj["spot"]      = adj_spot_b
        Batch.adj_core["spot"] = filter_adj_by_core(adj_spot_b, Batch.core_mask["spot"])

        # --- Cell ---
        Batch.node_idx["cell"]  = cell_idx
        Batch.core_mask["cell"] = torch.isin(cell_idx, cell_idx_core)

        adj_cell_b = _csr_induced_to_torch(adj_cell_csr, cell_np)
        Batch.adj_core["cell"] = filter_adj_by_core(adj_cell_b, Batch.core_mask["cell"])

        # --- Niche ---
        Batch.node_idx["niche"]  = niche_idx
        Batch.core_mask["niche"] = torch.isin(niche_idx, niche_idx_core)

        # niche contrastive learning uses its own graph (not the cell graph)
        adj_niche_b = _csr_induced_to_torch(adj_niche_csr, niche_idx.numpy())
        Batch.adj_core["niche"] = filter_adj_by_core(adj_niche_b, Batch.core_mask["niche"])

        # --- Assignment matrices ---
        S_s2c_b = batch_S(S_s2c_all, spot_mask_all, cell_mask_all)
        S_s2n_b = batch_S(S_s2n_all, spot_mask_all, niche_mask_all)
        if S_c2n_all is not None:
            # exact cell-to-niche given: slice it per block, skipping the O(K^3) dense solve in estimate_S
            S_c2n_b = batch_S(S_c2n_all, cell_mask_all, niche_mask_all)
        else:
            S_c2n_b = estimate_S(S_s2c_b, S_s2n_b)

        D_inv_S_s2c_b = compute_D_inv_S_fast(S_s2c_b)
        D_inv_S_s2n_b = compute_D_inv_S_fast(S_s2n_b)

        Batch.S["s2c"] = S_s2c_b
        Batch.S["c2n"] = S_c2n_b

        # --- Cell / niche likelihood terms (counts aggregated from spots) ---
        if ref_matrix is not None:
            x_raw = torch.sparse.mm(D_inv_S_s2c_b, x_raw_sparse_b)
            x_depth = x_raw.sum(dim=1).to_dense()
            Batch.F["cell"] = precompute_F(x_raw.to_sparse(), x_depth, lambda_gt)[Batch.core_mask["cell"]]

            x_raw = torch.sparse.mm(D_inv_S_s2n_b, x_raw_sparse_b)
            x_depth = x_raw.sum(dim=1).to_dense()
            Batch.F["niche"] = precompute_F(x_raw.to_sparse(), x_depth, lambda_gt)[Batch.core_mask["niche"]]
            # Raw counts of core niches (for the mixture likelihood; larger than F, so niche level only).
            # x_raw is sparse and cannot be bool-indexed -> densify, select core rows, convert back.
            Batch.n_raw["niche"] = x_raw.to_dense()[Batch.core_mask["niche"]].to_sparse()

        # --- Background mask ---
        for key in background_mask.keys():
            Batch.background_mask[key] = background_mask[key][spot_mask_all.numpy()]

        # ===== Save to disk =====
        Batch = Batch.to("cpu")   # make sure everything is on CPU before saving
        path = os.path.join(save_dir, f"block_{n_saved:05d}.pt")
        torch.save(Batch, path)
        saved_paths.append(path)
        n_saved += 1

        # Free memory explicitly to limit the peak
        del Batch, x_sparse_b, x_raw_sparse_b, adj_spot_b, adj_cell_b, adj_niche_b
        del S_s2c_b, S_s2n_b, S_c2n_b, D_inv_S_s2c_b, D_inv_S_s2n_b
        if ref_matrix is not None:
            del x_raw          # only defined in the likelihood branch

    print(f"[Log] Saved {n_saved} blocks → {save_dir}")
    return saved_paths


def compute_core_mask_fast(node_idx, node_idx_core):
    """Vectorized core mask: True for entries of node_idx that are in node_idx_core."""
    max_idx = max(node_idx.max().item(), node_idx_core.max().item()) + 1
    is_core = torch.zeros(max_idx, dtype=torch.bool)
    is_core[node_idx_core] = True
    return is_core[node_idx]


def build_idx_map_fast(node_idx, N):
    """Vectorized global -> local index map of length N."""
    idx_map = torch.zeros(N, dtype=torch.long)
    idx_map[node_idx] = torch.arange(len(node_idx))
    return idx_map


def extract_sparse_rows_fast(indices, values, node_idx, idx_map, num_cols):
    """Extract the rows `node_idx` of a sparse matrix given by (indices, values)."""
    rows, cols = indices[0], indices[1]

    max_idx = idx_map.shape[0]
    in_batch = torch.zeros(max_idx, dtype=torch.bool)
    in_batch[node_idx] = True

    mask = in_batch[rows]
    sub_rows = idx_map[rows[mask]]
    sub_cols = cols[mask]
    sub_vals = values[mask]

    return torch.sparse_coo_tensor(
        torch.stack([sub_rows, sub_cols]),
        sub_vals,
        (len(node_idx), num_cols)
    ).coalesce()


def extract_sparse_adj_fast(indices, values, node_idx, idx_map):
    """Extract the induced subgraph on `node_idx` from a sparse adjacency given by (indices, values)."""
    src, dst = indices[0], indices[1]

    max_idx = idx_map.shape[0]
    in_batch = torch.zeros(max_idx, dtype=torch.bool)
    in_batch[node_idx] = True

    mask = in_batch[src] & in_batch[dst]
    sub_src = idx_map[src[mask]]
    sub_dst = idx_map[dst[mask]]
    sub_vals = values[mask]

    return torch.sparse_coo_tensor(
        torch.stack([sub_src, sub_dst]),
        sub_vals,
        (len(node_idx), len(node_idx))
    ).coalesce()


def compute_D_inv_S_fast(S):
    """Compute D^{-1} @ S^T, where D = diag(column sums of S).

    Multiplying the result by lower-level features gives the mean over each
    higher-level unit's members, e.g. D_inv_S(S_s2c) @ X_spot = per-cell mean.

    Args:
        S: sparse [N_small, N_large].

    Returns:
        Sparse [N_large, N_small].
    """
    counts = torch.sparse.sum(S, dim=0).to_dense()
    D_inv = 1.0 / (counts + 1e-8)

    S = S.coalesce()
    rows, cols = S.indices()
    values = S.values()

    # D_inv @ S.T: swap rows and cols, scale values by D_inv[cols]
    new_values = values * D_inv[cols]

    return torch.sparse_coo_tensor(
        torch.stack([cols, rows]),  # transpose
        new_values,
        (S.size(1), S.size(0))
    ).coalesce()



def filter_adj_by_core(adj, core_mask):
    """Keep only core-core edges of a sparse adjacency and re-index to core nodes."""
    adj = adj.coalesce()
    rows, cols = adj.indices()
    values = adj.values()

    # Keep core-core edges only
    keep = core_mask[rows] & core_mask[cols]

    # Re-map indices
    core_idx = torch.where(core_mask)[0]
    idx_map = torch.zeros(len(core_mask), dtype=torch.long)
    idx_map[core_idx] = torch.arange(len(core_idx))

    adj_core = torch.sparse_coo_tensor(
        torch.stack([idx_map[rows[keep]], idx_map[cols[keep]]]),
        values[keep],
        (len(core_idx), len(core_idx))
    ).coalesce()

    return adj_core


# =====================================================================
# 5. Mini-batch construction (image-based data, no spots)
# =====================================================================

def make_cell_block_masks(spatial_coords_px, block_size=512, halo=32, S_c2n=None, single_patch=True):
    """Build per-block cell / niche masks from cell coordinates (cell-level version, no spots).

    Args:
        spatial_coords_px: [N_cell, 2] cell coordinates.
        block_size:        block side length.
        halo:              halo width around each block.
        S_c2n:             sparse [N_cell, N_niche].
        single_patch:      if True, do not split; the whole slide is one block.

    Returns:
        result:    dict with keys {cell,niche}_level_{all,core}.
        block_ids: list of (bx, by) block coordinates.
    """
    # === Shift to local coordinates ===
    coords = spatial_coords_px - spatial_coords_px.min(axis=0)
    x, y = coords[:, 0].astype(int), coords[:, 1].astype(int)
    n_cells = len(x)

    # ===== Single-patch mode =====
    if single_patch:
        block_ids = [(0, 0)]
        cell_masks_all = torch.ones((1, n_cells), dtype=torch.bool)
        cell_masks_core = torch.ones((1, n_cells), dtype=torch.bool)

        niche_masks_all, niche_masks_core = compute_entity_masks_matmul(
            cell_masks_all, cell_masks_core, S_c2n
        )

        result = {
            "cell_level_all": cell_masks_all,
            "cell_level_core": cell_masks_core,
            "niche_level_all": niche_masks_all,
            "niche_level_core": niche_masks_core,
        }
        return result, block_ids

    # ===== Block mode =====
    x_min_global, x_max_global = x.min(), x.max() + 1
    y_min_global, y_max_global = y.min(), y.max() + 1

    n_x = int(np.ceil((x_max_global - x_min_global) / block_size))
    n_y = int(np.ceil((y_max_global - y_min_global) / block_size))
    block_ids = [(bx, by) for bx in range(n_x) for by in range(n_y)]
    n_blocks = len(block_ids)

    cell_block_x = x // block_size
    cell_block_y = y // block_size

    print(f"[Log] Generating cell masks for {n_blocks} blocks...")
    cell_masks_all = np.zeros((n_blocks, n_cells), dtype=bool)
    cell_masks_core = np.zeros((n_blocks, n_cells), dtype=bool)

    for i, (bx, by) in enumerate(tqdm(block_ids, desc="[Log] Building cell block masks")):
        x_min = max(bx * block_size - halo, 0)
        x_max = min((bx + 1) * block_size + halo, x_max_global)
        y_min = max(by * block_size - halo, 0)
        y_max = min((by + 1) * block_size + halo, y_max_global)

        cell_masks_all[i] = (x >= x_min) & (x < x_max) & (y >= y_min) & (y < y_max)
        cell_masks_core[i] = (cell_block_x == bx) & (cell_block_y == by)

    cell_masks_all = torch.BoolTensor(cell_masks_all)
    cell_masks_core = torch.BoolTensor(cell_masks_core)

    niche_masks_all, niche_masks_core = compute_entity_masks_matmul(
        cell_masks_all, cell_masks_core, S_c2n
    )

    result = {
        "cell_level_all": cell_masks_all,
        "cell_level_core": cell_masks_core,
        "niche_level_all": niche_masks_all,
        "niche_level_core": niche_masks_core,
    }
    return result, block_ids

def _as_csr(X):
    """Convert a dense or sparse matrix to scipy CSR."""
    return X.tocsr() if sp.issparse(X) else sp.csr_matrix(X)

def build_cell_subgraph_data(adata, ref_matrix, cell_edges, S_c2n_all,
                             batch_mask, block_ids, save_dir, niche_edges=None):
    """Build per-block cell-level subgraph data and save each block to disk as a .pt file.

    Args:
        adata:       AnnData (cells as observations) with obsm["X_input"] and obsm["X_mle"].
        ref_matrix:  [G, T] reference expression profiles; None skips likelihood precomputation.
        cell_edges:  cell graph edge list.
        S_c2n_all:   sparse [N_cell, N_niche].
        batch_mask, block_ids: output of `make_cell_block_masks`.
        save_dir:    directory for the block files.
        niche_edges: niche graph edge list; if None, training falls back to the cell graph.

    Returns:
        List of saved file paths.
    """
    os.makedirs(save_dir, exist_ok=True)

    if ref_matrix is not None:
        lambda_gt = torch.tensor(ref_matrix, dtype=torch.float32)

    # ========== 1. Global data as scipy CSR (fast row / subgraph slicing) ==========
    X_input_csr = _as_csr(adata.obsm["X_input"])
    X_mle_csr   = _as_csr(adata.obsm["X_mle"])
    n_in_cols, n_mle_cols = X_input_csr.shape[1], X_mle_csr.shape[1]


    N_cell  = X_input_csr.shape[0]
    N_niche = S_c2n_all.size(1)

    # ========== 2. Adjacency matrices (CSR) ==========
    def build_adj_csr(edges, n_nodes):
        if edges is None or len(edges) == 0:
            return None
        e = np.asarray(edges)
        return sp.coo_matrix(
            (np.ones(e.shape[0], dtype=np.float32), (e[:, 0], e[:, 1])),
            shape=(n_nodes, n_nodes),
        ).tocsr()

    adj_cell_csr  = build_adj_csr(cell_edges,  N_cell)
    adj_niche_csr = build_adj_csr(niche_edges, N_niche)   # niche graph; if None, training falls back to the cell graph

    # ========== 3. Batch masks ==========
    cell_masks_all,  cell_masks_core  = batch_mask["cell_level_all"],  batch_mask["cell_level_core"]
    niche_masks_all, niche_masks_core = batch_mask["niche_level_all"], batch_mask["niche_level_core"]

    # ========== 4. Iterate over blocks, build and save each one ==========
    saved_paths = []
    n_saved = 0
    for i, bid in enumerate(tqdm(block_ids, desc="[Log] Building & saving cell mini-batches")):
        cell_mask_all,  cell_mask_core  = cell_masks_all[i],  cell_masks_core[i]
        niche_mask_all, niche_mask_core = niche_masks_all[i], niche_masks_core[i]

        cell_idx,  cell_idx_core  = torch.where(cell_mask_all)[0],  torch.where(cell_mask_core)[0]
        niche_idx, niche_idx_core = torch.where(niche_mask_all)[0], torch.where(niche_mask_core)[0]

        if len(cell_idx_core) == 0 or len(niche_idx_core) == 0:
            continue

        Batch = BatchObj()
        cell_np = cell_idx.numpy()

        # --- Cell level ---
        Batch.node_idx["cell"]  = cell_idx
        Batch.core_mask["cell"] = torch.isin(cell_idx, cell_idx_core)

        x_cell_b     = _csr_rows_to_torch(X_input_csr, cell_np, n_in_cols)
        x_raw_cell_b = _csr_rows_to_torch(X_mle_csr,   cell_np, n_mle_cols)
        Batch.x_input = x_cell_b

        if ref_matrix is not None:
            x_depth = x_raw_cell_b.sum(dim=1).to_dense()
            Batch.F["cell"] = precompute_F(x_raw_cell_b, x_depth, lambda_gt)[Batch.core_mask["cell"]]

        if adj_cell_csr is not None:
            adj_cell_b = _csr_induced_to_torch(adj_cell_csr, cell_np)
            Batch.adj["cell"]      = adj_cell_b
            Batch.adj_core["cell"] = filter_adj_by_core(adj_cell_b, Batch.core_mask["cell"])

        # --- Niche level ---
        Batch.node_idx["niche"]  = niche_idx
        Batch.core_mask["niche"] = torch.isin(niche_idx, niche_idx_core)

        # niche contrastive learning uses its own graph; without niche_edges training falls back to the cell graph
        if adj_niche_csr is not None:
            adj_niche_b = _csr_induced_to_torch(adj_niche_csr, niche_idx.numpy())
            Batch.adj_core["niche"] = filter_adj_by_core(adj_niche_b, Batch.core_mask["niche"])

        # --- S_c2n ---
        S_c2n_b = batch_S(S_c2n_all, cell_mask_all, niche_mask_all)
        Batch.S["c2n"] = S_c2n_b

        # --- D^{-1} S^T for c2n (used locally to aggregate counts; not stored) ---
        D_inv_S_c2n_b = compute_D_inv_S_fast(S_c2n_b)

        # --- Niche likelihood terms ---
        if ref_matrix is not None:
            x_raw = torch.sparse.mm(D_inv_S_c2n_b, x_raw_cell_b)
            x_depth = x_raw.sum(dim=1).to_dense()
            Batch.F["niche"] = precompute_F(x_raw, x_depth, lambda_gt)[Batch.core_mask["niche"]]
            # Raw counts of core niches (for the mixture likelihood)
            Batch.n_raw["niche"] = x_raw.to_dense()[Batch.core_mask["niche"]].to_sparse()

        # ===== Save to disk =====
        Batch = Batch.to("cpu")
        path = os.path.join(save_dir, f"block_{n_saved:05d}.pt")
        torch.save(Batch, path)
        saved_paths.append(path)
        n_saved += 1

        del Batch, x_cell_b, x_raw_cell_b, S_c2n_b, D_inv_S_c2n_b
        if adj_cell_csr is not None:
            del adj_cell_b

    print(f"[Log] saved {n_saved} cell blocks → {save_dir}")
    return saved_paths


# =====================================================================
# 6. Post-training utilities
# =====================================================================

def merge_embeddings(emb_all, duplicated, embs, node_idx, mask_core):
    """Accumulate core-node embeddings of one block into the global buffer (in place).

    Args:
        emb_all:    [N, H] global embedding sum (updated in place).
        duplicated: [N] counter of how many times each node was written (updated in place).
        embs:       [n_block, H] embeddings of the block.
        node_idx:   [n_block] global indices of the block nodes.
        mask_core:  [n_block] bool, True for core nodes.
    """
    node_idx_core = node_idx[mask_core]
    embs_core = embs[mask_core]

    # Move to the device / dtype of emb_all (usually CPU)
    node_idx_core = node_idx_core.to(emb_all.device)
    embs_core = embs_core.to(emb_all.device, dtype=emb_all.dtype)

    emb_all[node_idx_core] += embs_core
    duplicated[node_idx_core] += 1
    return None


def reassign_unmapped_spots(S, coords, embeddings,
                            algorithm="volume_ratio",
                            V=4,
                            fixed_distance=2):
    """Assign spots not covered by any cell to a nearby cell (cell expansion).

    Candidate cells are found by distance; if several candidates exist, the
    spot is assigned to the cell whose mean embedding has the highest cosine
    similarity with the spot embedding.

    Args:
        S:          sparse [N_spot, N_cell] spot-to-cell assignment (torch sparse or scipy COO).
        coords:     [N_spot, 2] spot coordinates.
        embeddings: [N_spot, D] spot embeddings.
        algorithm:
            "volume_ratio"   - radius adapts to cell size: dL = ceil(cbrt(V) * sqrt(nL / pi)) from the centroid.
            "fixed"          - fixed radius `fixed_distance` from the centroid for all cells.
            "fixed_boundary" - within `fixed_distance` of any spot already assigned to the cell,
                               i.e. expand `fixed_distance` grid units outward from the mask boundary.
        V:              volume ratio used by "volume_ratio".
        fixed_distance: radius used by "fixed" and "fixed_boundary".

    Returns:
        dict {spot_id: cell_id} of new assignments (pass to `update_S`).
    """
    coords = np.asarray(coords)          # avoid AnnData ArrayView breaking np.add.at
    N_spot, N_cell = S.shape
    D = embeddings.shape[1]

    # Step 1: find unassigned spots
    if isinstance(S, torch.Tensor) and S.is_sparse:
        assigned_indices = S.coalesce().indices()[0].unique().cpu().numpy()
    else:
        assigned_indices = np.unique(S.row)
    assigned_mask = np.zeros(N_spot, dtype=bool)
    assigned_mask[assigned_indices] = True
    unassigned_idx = np.where(~assigned_mask)[0]
    print(f"Total unassigned spots: {len(unassigned_idx)}")

    # Step 2: per-cell attributes
    if isinstance(S, torch.Tensor) and S.is_sparse:
        S = S.coalesce()
        row_indices = S.indices()[0].cpu().numpy()
        col_indices = S.indices()[1].cpu().numpy()
    else:
        row_indices, col_indices = S.row, S.col

    nL = np.bincount(col_indices, minlength=N_cell)

    # ===== Boundary mode: within fixed_distance of the cell's existing spots =====
    if algorithm == "fixed_boundary":
        cell_mean_embs = np.zeros((N_cell, D), dtype=float)
        np.add.at(cell_mean_embs, col_indices, embeddings[row_indices])
        valid_cells = nL > 0
        cell_mean_embs[valid_cells] /= nL[valid_cells, None]

        spot_cell = np.full(N_spot, -1, dtype=np.int64)
        spot_cell[row_indices] = col_indices          # one cell per spot
        mask_spots  = np.where(assigned_mask)[0]       # all assigned (in-mask) spots
        mask_coords = coords[mask_spots]
        mask_cells  = spot_cell[mask_spots]
        btree = KDTree(mask_coords)

        new_assignments = {}
        for s in tqdm(unassigned_idx, desc="Assigning spots (boundary)"):
            nb = btree.query_ball_point(coords[s], r=fixed_distance)   # in-mask spots within r
            if not nb:
                continue
            cand = np.unique(mask_cells[nb])           # cells owning those spots
            cand = cand[nL[cand] > 0]
            if len(cand) == 0:
                continue
            if len(cand) == 1:
                new_assignments[int(s)] = int(cand[0])
                continue
            # Several candidates: choose the most similar by cosine similarity of embeddings
            s_emb = embeddings[s]; s_norm = np.linalg.norm(s_emb)
            embs = cell_mean_embs[cand]; embs_norm = np.linalg.norm(embs, axis=1)
            valid = (s_norm > 0) & (embs_norm > 0)
            if not np.any(valid):
                continue
            cos = np.full(len(cand), -np.inf, dtype=float)
            cos[valid] = (embs[valid] @ s_emb) / (embs_norm[valid] * s_norm)
            new_assignments[int(s)] = int(cand[np.argmax(cos)])
        return new_assignments

    # ===== Centroid modes: per-cell radius dL from the centroid =====
    if algorithm == "volume_ratio":
        dL = np.ceil(np.cbrt(V) * np.sqrt(nL / np.pi))
    elif algorithm == "fixed":
        dL = np.full(N_cell, float(fixed_distance))
    else:
        raise ValueError("algorithm must be 'volume_ratio' or 'fixed'")

    cell_centroids = np.zeros((N_cell, 2), dtype=float)
    cell_mean_embs = np.zeros((N_cell, D), dtype=float)
    np.add.at(cell_centroids, col_indices, coords[row_indices])
    np.add.at(cell_mean_embs, col_indices, embeddings[row_indices])
    valid_cells = nL > 0
    cell_centroids[valid_cells] /= nL[valid_cells, None]
    cell_mean_embs[valid_cells] /= nL[valid_cells, None]

    tree = KDTree(cell_centroids[valid_cells])
    valid_cell_indices = np.where(valid_cells)[0]

    new_assignments = {}
    max_radius = dL.max()    # global max radius for coarse filtering

    for s in tqdm(unassigned_idx, desc="Assigning spots"):
        s_coord = coords[s]
        candidate_nearby = tree.query_ball_point(s_coord, r=max_radius)
        if not candidate_nearby:
            continue
        actual_candidates = [
            valid_cell_indices[c]
            for c in candidate_nearby
            if np.linalg.norm(cell_centroids[valid_cell_indices[c]] - s_coord) <= dL[valid_cell_indices[c]]
        ]
        if len(actual_candidates) == 0:
            continue
        elif len(actual_candidates) == 1:
            new_assignments[int(s)] = int(actual_candidates[0])
        else:
            s_emb = embeddings[s]
            c_indices = np.array(actual_candidates)
            embs = cell_mean_embs[c_indices]
            s_norm = np.linalg.norm(s_emb)
            embs_norm = np.linalg.norm(embs, axis=1)
            valid = (s_norm > 0) & (embs_norm > 0)
            if not np.any(valid):
                continue
            cosine_sim = np.full(len(c_indices), -np.inf, dtype=float)
            cosine_sim[valid] = (embs[valid] @ s_emb) / (embs_norm[valid] * s_norm)
            best_j = c_indices[np.argmax(cosine_sim)]
            new_assignments[int(s)] = int(best_j)

    return new_assignments



def update_S(S, new_assignments):
    """Add new spot-to-cell assignments to an existing S (spot x cell) sparse matrix.

    The new spots are assumed to have all-zero rows in S beforehand.

    Args:
        S:               torch sparse [N_spot, N_cell].
        new_assignments: dict {spot_id: cell_id} of assignments to add
                         (e.g. from `reassign_unmapped_spots`).

    Returns:
        S_new: torch sparse [N_spot, N_cell].
    """
    S = S.coalesce()
    rows, cols = S.indices()
    values = S.values()
    N_spot, N_cell = S.shape

    # New assignments
    new_rows = torch.tensor(list(new_assignments.keys()), dtype=torch.long)
    new_cols = torch.tensor(list(new_assignments.values()), dtype=torch.long)
    new_vals = torch.ones(len(new_rows), dtype=torch.float32)

    # Concatenate
    all_rows = torch.cat([rows, new_rows])
    all_cols = torch.cat([cols, new_cols])
    all_vals = torch.cat([values, new_vals])

    # Build the new sparse matrix
    indices = torch.stack([all_rows, all_cols])
    S_new = torch.sparse_coo_tensor(indices, all_vals, (N_spot, N_cell)).coalesce()

    return S_new


# =====================================================================
# 7. Poisson likelihood helpers
# =====================================================================

def precompute_F(n_sparse, d, lambda_gt):
    """Precompute the per-unit, per-type Poisson log-likelihood matrix F.

    F[a, t] = sum_g ( n_a^g * log(d_a * lambda_g^t) - d_a * lambda_g^t )

    Args:
        n_sparse:  sparse [A, G] raw counts.
        d:         [A] sequencing depth of each unit.
        lambda_gt: [G, T] reference expression profiles.

    Returns:
        F: [A, T].
    """
    A = n_sparse.size(0)
    T = lambda_gt.size(1)

    indices = n_sparse.coalesce().indices()
    values = n_sparse.coalesce().values()
    row, col = indices[0], indices[1]

    d_selected = d[row]
    lambda_selected = lambda_gt[col]
    log_lambda = torch.log(d_selected.unsqueeze(1) * lambda_selected + 1e-8)

    term1 = values.unsqueeze(1) * log_lambda
    term1_mat = torch.zeros(A, T, device=n_sparse.device)
    term1_mat.index_add_(0, row, term1.float())

    lambda_sum = lambda_gt.sum(dim=0)
    term2 = d.unsqueeze(1) * lambda_sum

    F = term1_mat - term2
    return F

def precompute_multi_F(Batches, lambda_gt):
    """Precompute F for the spot / cell / niche levels of a list of batches.

    Expects each batch to have `x_depth[k]` and `x_raw[k]` attributes for every level.
    """
    F_precomputed = {}
    for bid, batch in enumerate(tqdm(Batches, desc="Precomputing F")):
        F_batch = {}
        for k in ["spot", "cell", "niche"]:
            x_depth = batch.x_depth[k].to_dense().flatten()
            x_raw = batch.x_raw[k]
            F_batch[k] = precompute_F(x_raw, x_depth, lambda_gt)
        F_precomputed[bid] = F_batch
    return F_precomputed


# =====================================================================
# 8. Plotting
# =====================================================================

def draw_filled_cell_contours(ax, x, y, spot2bin, cell_labels, color_map,
                              fill_alpha=0.25, edgecolor="white", lw=0.3, scale=4):
    """Draw each cell as a filled polygon traced from the outline of its spots.

    Args:
        ax:          matplotlib axes.
        x, y:        [n] spot coordinates.
        spot2bin:    [n] cell id of each spot (-1 = unassigned).
        cell_labels: [n] label of each spot's cell (used for color; "ambiguous" is skipped).
        color_map:   dict label -> color.
        fill_alpha, edgecolor, lw: polygon style.
        scale:       upsampling factor of the cell mask (finer contours).
    """
    x = np.asarray(x)
    y = np.asarray(y)
    spot2bin = spot2bin.cpu().numpy() if hasattr(spot2bin, "cpu") else np.asarray(spot2bin)

    coords = np.column_stack([x, y])
    nbrs = NearestNeighbors(n_neighbors=2).fit(coords)
    dists, _ = nbrs.kneighbors(coords)
    spacing = np.median(dists[:, 1])

    # Project onto a regular grid
    gx = np.round(x / spacing).astype(int)
    gy = np.round(y / spacing).astype(int)

    gx_min, gx_max = gx.min(), gx.max()
    gy_min, gy_max = gy.min(), gy.max()

    # Group spots by cell id via sorting (avoids an O(N) scan per cell)
    order = np.argsort(spot2bin, kind="stable")
    sorted_bins = spot2bin[order]
    unique_cells, first_pos, counts = np.unique(
        sorted_bins, return_index=True, return_counts=True
    )

    for ci, cell_id in enumerate(unique_cells):
        if cell_id < 0:
            continue

        idx = order[first_pos[ci]: first_pos[ci] + counts[ci]]
        if len(idx) < 3:
            continue
        if cell_labels[idx[0]] == "ambiguous":
            continue

        cell_gx = gx[idx]
        cell_gy = gy[idx]

        # Build the mask only on the cell's tight bounding box instead of the whole ROI grid.
        # find_contours needs a ring of zeros around the foreground to close the contour, so we
        # pad by 1 on sides where the full grid would have zeros (0 on sides touching the grid edge).
        # Marching squares only samples next to the 0/1 boundary, so padding 1 layer gives exactly
        # the same contour as padding with any number of zero layers.
        cxmin, cxmax = cell_gx.min(), cell_gx.max()
        cymin, cymax = cell_gy.min(), cell_gy.max()

        pad_l = 1 if cxmin > gx_min else 0
        pad_r = 1 if cxmax < gx_max else 0
        pad_t = 1 if cymin > gy_min else 0
        pad_b = 1 if cymax < gy_max else 0

        h = (cymax - cymin + 1) + pad_t + pad_b
        w = (cxmax - cxmin + 1) + pad_l + pad_r

        mask = np.zeros((h, w), dtype=np.uint8)
        mask[cell_gy - cymin + pad_t, cell_gx - cxmin + pad_l] = 1

        # Upsample the mask for smoother, thinner contours
        mask_up = mask.repeat(scale, axis=0).repeat(scale, axis=1)

        contours = find_contours(mask_up, level=0.5)
        if len(contours) == 0:
            continue

        contour = max(contours, key=len)

        # Map back to original coordinates (undoing the padding offset)
        xs = (contour[:, 1] / scale - 0.5 + cxmin - pad_l) * spacing
        ys = (contour[:, 0] / scale - 0.5 + cymin - pad_t) * spacing
        verts = np.column_stack([xs, ys])

        patch = MplPolygon(
            verts,
            closed=True,
            facecolor=to_rgba(color_map[cell_labels[idx[0]]], alpha=fill_alpha),
            edgecolor=edgecolor,
            lw=lw
        )
        ax.add_patch(patch)

def plot_roi_by_xy(ax, xmin, xmax, ymin, ymax,
                   adata, S, labels, color_map,
                   fill_alpha=0.25,
                   contour_lw=0.3):
    """Plot cell contours colored by label inside a rectangular ROI.

    Args:
        ax:                     matplotlib axes.
        xmin, xmax, ymin, ymax: ROI bounds in adata.obsm["spatial_pixel"] coordinates.
        adata:                  AnnData with obsm["spatial_pixel"].
        S:                      sparse [N_spot, N_cell] spot-to-cell assignment.
        labels:                 [N_spot] label of each spot.
        color_map:              dict label -> color.
    """
    x_raw = adata.obsm["spatial_pixel"][:, 0]
    y_raw = adata.obsm["spatial_pixel"][:, 1]

    node_idx = np.where(
        (x_raw >= xmin) & (x_raw <= xmax) &
        (y_raw >= ymin) & (y_raw <= ymax)
    )[0]

    S = S.coalesce()
    rows, cols = S.indices()
    spot2bin = torch.full((S.size(0),), -1, dtype=torch.long, device=S.device)
    spot2bin[rows] = cols

    x_roi = x_raw[node_idx]
    y_roi = y_raw[node_idx]
    labels_roi = [labels[i] for i in node_idx]
    spot2bin_roi = spot2bin[node_idx]

    draw_filled_cell_contours(
        ax,
        x_roi,
        y_roi,
        spot2bin_roi,
        labels_roi,
        color_map,
        fill_alpha=fill_alpha,
        edgecolor="white",
        lw=contour_lw,
        scale=4
    )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.invert_yaxis()
    ax.axis("off")


def plot_niche_cluster_celltype_composition(
    niche_cluster_labels,
    niche_probs,
    celltypes,
    color_map,
    cluster_color_map,
    figsize=(12, 6),
    save_path=None
):
    """Visualize mean cell-type composition for each niche cluster as a stacked bar plot.

    The x-axis labels are replaced by colored blocks corresponding to cluster colors.

    Args:
        niche_cluster_labels: [n_samples] cluster label of each niche.
        niche_probs:          [n_samples, n_celltypes] cell-type probability / proportion of each niche.
        celltypes:            list of cell-type names matching the columns of niche_probs.
        color_map:            dict cell-type name -> color.
        cluster_color_map:    dict cluster name (e.g. "Cluster_0") -> color.
        figsize:              figure size.
        save_path:            if provided, save the figure to this path.

    Returns:
        cluster_mean_probs: np.ndarray [n_clusters, n_celltypes], mean composition of each cluster.
    """
    niche_cluster_labels = np.asarray(niche_cluster_labels)
    niche_probs = np.asarray(niche_probs)

    unique_clusters = np.unique(niche_cluster_labels)
    n_clusters = len(unique_clusters)

    # compute mean composition for each cluster
    cluster_mean_probs = []
    for cluster_id in unique_clusters:
        mask = niche_cluster_labels == cluster_id
        mean_prob = niche_probs[mask].mean(axis=0)
        cluster_mean_probs.append(mean_prob)
    cluster_mean_probs = np.asarray(cluster_mean_probs)

    # colors for stacked bars
    group_names = celltypes
    group_colors = {ct: color_map.get(ct, "#cccccc") for ct in group_names}

    fig, ax = plt.subplots(figsize=figsize)

    x = np.arange(n_clusters)
    bottom = np.zeros(n_clusters)

    for i, g in enumerate(group_names):
        heights = cluster_mean_probs[:, i]
        ax.bar(
            x,
            heights,
            bottom=bottom,
            color=group_colors[g],
            label=g,
            width=0.8
        )
        bottom += heights

    ax.set_xticks(x)
    ax.set_xticklabels([])

    for i, cluster_id in enumerate(unique_clusters):
        cluster_color = cluster_color_map.get(f"Cluster_{cluster_id}", "#cccccc")
        ax.add_patch(
            plt.Rectangle(
                (i - 0.4, -0.08), 0.8, 0.06,
                color=cluster_color,
                transform=ax.get_xaxis_transform(),
                clip_on=False
            )
        )

    ax.set_ylabel("Cell type proportion")
    ax.set_ylim(0, 1)
    ax.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=9,
        frameon=False
    )

    ax.set_xlim(-0.5, n_clusters - 1 + 0.5)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)

    plt.tight_layout()
    plt.show()

    return cluster_mean_probs


def _render_density(xs, ys, extent, shape, sigma):
    """Accumulate (x, y) points onto a density image and apply a Gaussian blur."""
    x_min, x_max, y_min, y_max = extent
    H, W = shape
    x_idx = ((xs - x_min) / (x_max - x_min) * (W - 1)).astype(int)
    y_idx = ((ys - y_min) / (y_max - y_min) * (H - 1)).astype(int)
    ok = (x_idx >= 0) & (x_idx < W) & (y_idx >= 0) & (y_idx < H)
    x_idx, y_idx = x_idx[ok], y_idx[ok]

    density = np.zeros((H, W), dtype=np.float32)
    np.add.at(density, (y_idx, x_idx), 1.0)
    return gaussian_filter(density, sigma=sigma)


def plot_fluorescent_roi(
    ax, x_min, x_max, y_min, y_max,
    full_res, adata, gene_colors,
    spatial_key="spatial_pixel", obs_xy=None,
    # ----- background -----
    background="dim_he", bg_alpha=0.45, bg_brightness=0.35,
    # ----- scatter / halo mode (used when gaussian_sigma is None) -----
    spot_size=12,
    glow_layers=(3, 2, 1),
    glow_alphas=(0.10, 0.25, 1.0),
    # ----- Gaussian blur mode -----
    gaussian_sigma=None,
    blur_resolution=None,
    blur_intensity=1.0,
    normalize_channels=True,
    blur_interpolation="bilinear",
    # ----- common -----
    expr_threshold=0,
    use_layer=None,
    legend=True,
    cell_overlay_fn=None,
):
    """Pseudo-fluorescence rendering of marker-gene expression inside an ROI.

    Args:
        ax:                     matplotlib axes.
        x_min, x_max, y_min, y_max: ROI bounds (pixels).
        full_res:               full-resolution H&E image (H x W [x 3]).
        adata:                  AnnData with expression and spatial coordinates.
        gene_colors:            dict gene -> color; one channel per gene.
        spatial_key / obs_xy:   coordinates from adata.obsm[spatial_key], or from the
                                two adata.obs columns given in obs_xy.
        background:             "black", "gray" or "dim_he" (dimmed H&E).
        gaussian_sigma:         if set, render blurred density maps; otherwise scatter with glow halos.
        expr_threshold:         spots with expression > threshold are drawn.
        use_layer:              adata layer to read expression from (default adata.X).
        cell_overlay_fn:        optional callable(ax) drawn between background and signal
                                (e.g. cell contours).
    """
    extent = [x_min, x_max, y_min, y_max]

    # ===== 1. Background (bottom layer, zorder=0) =====
    if background == "black":
        ax.set_facecolor("black")
        ax.imshow(np.zeros((2, 2, 3)),
                  extent=extent, origin="lower", zorder=0)
    else:
        roi = full_res[y_min:y_max, x_min:x_max]
        cmap = "gray" if (background == "gray" and roi.ndim == 3) else None
        if cmap == "gray":
            roi = roi.mean(axis=2)
        roi_dim = (roi.astype(np.float32) * bg_brightness).clip(0, 255).astype(np.uint8)
        ax.imshow(roi_dim, extent=extent, origin="lower",
                  alpha=bg_alpha, cmap=cmap, zorder=0)
        ax.set_facecolor("black")

    # ===== 2. Cell overlay (zorder=1, between background and signal) =====
    if cell_overlay_fn is not None:
        cell_overlay_fn(ax)

    # ===== 3. Coordinates + expression =====
    if obs_xy is not None:
        xs = adata.obs[obs_xy[0]].values
        ys = adata.obs[obs_xy[1]].values
    else:
        xs = adata.obsm[spatial_key][:, 0]
        ys = adata.obsm[spatial_key][:, 1]
    in_roi = (xs >= x_min) & (xs < x_max) & (ys >= y_min) & (ys < y_max)

    X = adata.layers[use_layer] if use_layer else adata.X
    gene_ids, valid_genes = [], []
    for g in gene_colors:
        if g in adata.var_names:
            gene_ids.append(adata.var_names.get_loc(g))
            valid_genes.append(g)
        else:
            print(f"[warn] gene {g!r} not in adata.var_names — skipped")
    if not gene_ids:
        return
    sub = X[:, gene_ids]
    if sp.issparse(sub): sub = sub.toarray()
    sub = np.asarray(sub)

    # ===== 4a. Gaussian blur mode (zorder=3, top layer) =====
    if gaussian_sigma is not None:
        H = blur_resolution or max(1, int(y_max - y_min))
        W = blur_resolution or max(1, int(x_max - x_min))
        combined = np.zeros((H, W, 3), dtype=np.float32)

        for i, g in enumerate(valid_genes):
            color = gene_colors[g]
            mask  = in_roi & (sub[:, i] > expr_threshold)
            if not mask.any():
                continue
            density = _render_density(xs[mask], ys[mask], extent, (H, W), gaussian_sigma)
            if normalize_channels and density.max() > 0:
                density = density / density.max()
            r, gg, bb = to_rgb(color)
            combined[..., 0] += r  * density * blur_intensity
            combined[..., 1] += gg * density * blur_intensity
            combined[..., 2] += bb * density * blur_intensity

        combined = combined.clip(0, 1)
        alpha = combined.max(axis=2)
        rgba  = np.dstack([combined, alpha])
        ax.imshow(rgba, extent=extent, origin="lower",
                  interpolation=blur_interpolation, zorder=3)

    # ===== 4b. Scatter + halo mode (zorder set explicitly to 2 to stay above the overlay) =====
    else:
        for i, g in enumerate(valid_genes):
            color = gene_colors[g]
            mask  = in_roi & (sub[:, i] > expr_threshold)
            if not mask.any():
                continue
            for size_mul, a in zip(glow_layers, glow_alphas):
                ax.scatter(xs[mask], ys[mask],
                           s=spot_size * size_mul, c=color,
                           alpha=a, edgecolors="none",
                           rasterized=True, zorder=2)


    # ===== 5. Legend =====
    if legend:
        handles = [Line2D([0], [0], marker='o', linestyle='', markersize=14,
                        markerfacecolor=gene_colors[g], markeredgecolor='none', label=g)
                for g in valid_genes]
        if handles:
            leg = ax.legend(
                handles=handles, fontsize=16,
                labelcolor='black',                 # black text on white frame
                loc='lower right',
                frameon=True,
                handlelength=1.0, handletextpad=0.6,
                borderpad=0.4,
            )
            # Italic gene names (gene nomenclature convention)
            for txt in leg.get_texts():
                txt.set_fontstyle('italic')
            # Semi-transparent white frame
            frame = leg.get_frame()
            frame.set_facecolor('white')
            frame.set_alpha(0.8)
            frame.set_edgecolor('white')
            frame.set_linewidth(0.5)

    ax.set_xlim(x_min, x_max); ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.invert_yaxis()
