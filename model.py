"""
hiNiche model definitions and training objectives.

Two encoders are provided:
    * hiNiche_img : for image-based single-cell spatial data (cell -> niche).
    * hiNiche_seq : for sequencing-based spatial data (spot -> cell -> niche).

Each encoder is run on two stochastically augmented views (edge dropout on the
graph + member dropout on the aggregation matrices). The per-view embeddings are
returned for contrastive learning, and their average is used as the final
embedding at each level.
"""

import torch
import torch.nn.functional as F
import torch.nn as nn
from torch_geometric.nn import GCNConv


# Model for image-based single-cell spatial data
class hiNiche_img(nn.Module):
    """Two-level hierarchical encoder: cell -> niche.

    Args:
        in_dim:      input feature dimension per cell.
        hidden_dim:  embedding dimension.
        member_drop: probability of dropping a member (cell) from a niche
                     during training; set to 0 to disable.
    """

    def __init__(self, in_dim, hidden_dim, member_drop = 0.5):
        super().__init__()

        self.member_drop = member_drop          # member dropout at the niche level; 0 disables it
        self.gcn_cell = GCNConv(hidden_dim, hidden_dim)
        self.mlp = nn.Linear(in_dim, hidden_dim)


        self.ln_niche = nn.LayerNorm(hidden_dim)
        self.ln_cell = nn.LayerNorm(hidden_dim)

    def Aggragation(self, z, S):
        """Pool lower-level embeddings into higher-level units.

        Args:
            z: [N_small, H] embeddings of the lower-level units.
            S: sparse [N_small, N_large] assignment matrix; S[i, k] is the
               weight of unit i in higher-level unit k.

        Returns:
            [N_large, H] weighted sum of member embeddings, i.e. S^T @ z.
        """
        S_t = S.t().coalesce()                                 # [N_large, N_small]
        indices = S_t.indices()
        large_idx, small_idx = indices[0], indices[1]
        s_values = S_t.values()
        N_large = S_t.size(0)
        H = z.size(1)

        weighted_z_mean = z[small_idx] * s_values.unsqueeze(-1)        # [nnz, H]
        z_mean = torch.zeros(N_large, H, device=z.device, dtype=z.dtype)
        z_mean.scatter_add_(0, large_idx.unsqueeze(-1).expand(-1, H), weighted_z_mean)

        return z_mean

    def forward(self, x, cell_adj1, cell_adj2, S_c2n):
        """
        Args:
            x:          [N_cell, in_dim] cell features.
            cell_adj1:  cell graph for view 1 (edge-dropped).
            cell_adj2:  cell graph for view 2 (edge-dropped).
            S_c2n:      sparse [N_cell, N_niche] cell-to-niche assignment
                        (includes self-loops).

        Returns:
            embs:       {"cell", "niche"} averaged embeddings of the two views.
            z_contras1: {"cell", "niche"} view-1 embeddings for contrastive loss.
            z_contras2: {"cell", "niche"} view-2 embeddings for contrastive loss.
        """
        # Each view independently drops niche members; the full S is used at
        # eval time so inference is deterministic.
        p = self.member_drop if self.training else 0.0
        S_c2n_1, S_c2n_2 = dropout_members(S_c2n, p), dropout_members(S_c2n, p)

        z_cell = self.mlp(x)

        # Cell level (hop-1 niche)
        z_cell1 = self.gcn_cell(F.relu(z_cell), cell_adj1)
        z_cell2 = self.gcn_cell(F.relu(z_cell), cell_adj2)
        z_cell_emb = 0.5 * (z_cell1 + z_cell2)

        # Niche level (hop-2 niche)
        z_niche1 = self.ln_niche(self.Aggragation(F.relu(z_cell1), S_c2n_1)) # S_c2n includes self-loops
        z_niche2 = self.ln_niche(self.Aggragation(F.relu(z_cell2), S_c2n_2))
        z_niche_emb = 0.5 * (z_niche1 + z_niche2)

        z_contras1 = {"cell": z_cell1, "niche": z_niche1}
        z_contras2 = {"cell": z_cell2, "niche": z_niche2}

        embs = {"cell": z_cell_emb, "niche": z_niche_emb}
        return embs, z_contras1, z_contras2



# Model for sequencing-based single-cell spatial data
class hiNiche_seq(nn.Module):
    """Three-level hierarchical encoder: spot -> cell -> niche.

    Args:
        in_dim:      input feature dimension per spot.
        hidden_dim:  embedding dimension.
        multi_slice: whether the input contains multiple slices.
        member_drop: probability of dropping a member from a cell / niche
                     during training; set to 0 to disable.
    """

    def __init__(self, in_dim, hidden_dim, multi_slice = False, member_drop = 0.5):
        super().__init__()
        self.multi_slice = multi_slice
        self.member_drop = member_drop          # member dropout at the cell / niche levels; 0 disables it
        self.gcn_spot = GCNConv(in_dim, hidden_dim)

        self.ln_cell= nn.LayerNorm(hidden_dim)
        self.ln_niche = nn.LayerNorm(hidden_dim)

    def Aggragation(self, z, S):
        """Pool lower-level embeddings into higher-level units.

        Args:
            z: [N_small, H] embeddings of the lower-level units.
            S: sparse [N_small, N_large] assignment matrix; S[i, k] is the
               weight of unit i in higher-level unit k.

        Returns:
            [N_large, H] weighted sum of member embeddings, i.e. S^T @ z.
        """
        S_t = S.t().coalesce()                                 # [N_large, N_small]
        indices = S_t.indices()
        large_idx, small_idx = indices[0], indices[1]
        s_values = S_t.values()
        N_large = S_t.size(0)
        H = z.size(1)

        weighted_z_mean = z[small_idx] * s_values.unsqueeze(-1)        # [nnz, H]
        z_mean = torch.zeros(N_large, H, device=z.device, dtype=z.dtype)
        z_mean.scatter_add_(0, large_idx.unsqueeze(-1).expand(-1, H), weighted_z_mean)

        return z_mean

    def forward(self, x, spot_adj1, spot_adj2, S_s2c, S_c2n):
        """
        Args:
            x:          [N_spot, in_dim] spot features.
            spot_adj1:  spot graph for view 1 (edge-dropped).
            spot_adj2:  spot graph for view 2 (edge-dropped).
            S_s2c:      sparse [N_spot, N_cell] spot-to-cell assignment.
            S_c2n:      sparse [N_cell, N_niche] cell-to-niche assignment.

        Returns:
            embs:       {"spot", "cell", "niche"} averaged embeddings of the two views.
            z_contras1: {"spot", "cell", "niche"} view-1 embeddings for contrastive loss.
            z_contras2: {"spot", "cell", "niche"} view-2 embeddings for contrastive loss.
        """

        # Each view independently drops members; the full S is used at eval
        # time so inference is deterministic.
        p = self.member_drop if self.training else 0.0
        S_s2c_1, S_s2c_2 = dropout_members(S_s2c, p), dropout_members(S_s2c, p)
        S_c2n_1, S_c2n_2 = dropout_members(S_c2n, p), dropout_members(S_c2n, p)

        # Spot level
        z_spot1 = self.gcn_spot(x, spot_adj1)
        z_spot2 = self.gcn_spot(x, spot_adj2)
        z_spot_emb = 0.5 * (z_spot1 + z_spot2)

        # Cell level (hop-1 niche)
        z_cell1 = self.ln_cell(self.Aggragation(F.relu(z_spot1), S_s2c_1))
        z_cell2 = self.ln_cell(self.Aggragation(F.relu(z_spot2), S_s2c_2))
        z_cell_emb = 0.5 * (z_cell1 + z_cell2)

        # Niche level (hop-2 niche)
        z_niche1 = self.ln_niche(self.Aggragation(F.relu(z_cell1), S_c2n_1))
        z_niche2 = self.ln_niche(self.Aggragation(F.relu(z_cell2), S_c2n_2))
        z_niche_emb = 0.5 * (z_niche1 + z_niche2)

        z_contras1 = {"spot": z_spot1, "cell": z_cell1, "niche":z_niche1}
        z_contras2 = {"spot": z_spot2, "cell": z_cell2, "niche":z_niche2}
        embs = {"spot":z_spot_emb, "cell": z_cell_emb, "niche": z_niche_emb}

        return embs, z_contras1, z_contras2

#----------------------------------# contrastive-related functions #----------------------------------#

def dropout_edges(adj, num_nodes, drop_prob=0.5):
    """Randomly drop edges from a sparse adjacency matrix (graph augmentation).

    Args:
        adj:       sparse COO [num_nodes, num_nodes] adjacency matrix.
        num_nodes: number of nodes.
        drop_prob: probability of dropping each edge.

    Returns:
        New sparse adjacency matrix; the original `adj` is returned unchanged
        if every edge would be dropped.
    """
    # 1. Extract edges in COO format
    indices = adj.indices()   # shape [2, E]
    values = adj.values()     # shape [E]
    row, col = indices[0], indices[1]

    # 2. Randomly keep edges
    rand_mask = torch.rand(row.size(0), device=row.device)
    keep_mask = rand_mask > drop_prob

    row = row[keep_mask]
    col = col[keep_mask]
    values = values[keep_mask]

    # 3. Rebuild the sparse tensor
    if row.numel() > 0:
        new_adj = torch.sparse_coo_tensor(
            torch.stack([row, col]), values, (num_nodes, num_nodes)
        ).coalesce()
        return new_adj
    else:
        return adj


def dropout_members(S, drop_prob=0.5):
    """Randomly drop members from an aggregation matrix.

    Each non-zero entry of S (a member of a higher-level unit, i.e. column) is
    dropped independently with probability `drop_prob`. Every higher-level unit
    is guaranteed to keep at least one member.

    Args:
        S:         sparse [N_small, N_large] assignment matrix (e.g. S_s2c, S_c2n).
        drop_prob: probability of dropping each member.

    Returns:
        Sparse matrix with the same shape as S.
    """
    if drop_prob <= 0:
        return S
    S = S.coalesce()
    idx, val = S.indices(), S.values()
    large_idx = idx[1]
    N_large = S.size(1)

    keep = torch.rand(val.size(0), device=val.device) > drop_prob

    # For units that lost all members, force-keep their first member so that
    # no unit ends up with an all-zero column.
    kept_cnt = torch.zeros(N_large, device=val.device, dtype=val.dtype)
    kept_cnt.scatter_add_(0, large_idx, keep.to(val.dtype))
    empty = kept_cnt == 0
    if empty.any():
        pos = torch.arange(val.size(0), device=val.device)
        first = torch.full((N_large,), val.size(0), device=val.device, dtype=torch.long)
        first.scatter_reduce_(0, large_idx, pos, reduce="amin", include_self=True)
        rescue = first[empty & (first < val.size(0))]
        keep[rescue] = True

    return torch.sparse_coo_tensor(idx[:, keep], val[keep], S.shape).coalesce()



def SparseContrastiveLoss(z1, z2, adj_t, tau, neg_samples):
    """Graph-based cross-view contrastive loss with sigmoid (binary) objectives.

    Positives: the same node across the two views, plus graph neighbors
    (i, j) across views. Negatives: randomly sampled node pairs across views.

    Args:
        z1, z2:      [N, H] embeddings from view 1 and view 2.
        adj_t:       sparse adjacency defining positive pairs (assumed coalesced).
        tau:         temperature.
        neg_samples: number of negative samples per edge (capped at 200,000 in total).

    Returns:
        Scalar loss = neighbor positive loss + negative loss + self positive loss.
    """
    # 1. Preparation
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    device = z1.device
    num_nodes = z1.size(0)

    # 2. Read edge indices directly (adj_t is assumed to be coalesced already)
    indices = adj_t.indices()
    i, j = indices[0], indices[1]

    # Keep each undirected positive edge once (upper triangle)
    mask = i < j
    i_pos, j_pos = i[mask], j[mask]

    # --- Neighbor positive loss (symmetric across views) ---
    if i_pos.shape[0] > 0:
        pos_sim_1 = (z1[i_pos] * z2[j_pos]).sum(dim=-1) / tau
        pos_sim_2 = (z2[i_pos] * z1[j_pos]).sum(dim=-1) / tau
        pos_loss = -0.5 * (F.logsigmoid(pos_sim_1).mean() + F.logsigmoid(pos_sim_2).mean())
    else:
        pos_loss = torch.tensor(0.0, device=device)

    # --- Self positive loss (same node across the two views) ---
    self_pos_loss = -F.logsigmoid((z1 * z2).sum(dim=-1) / tau).mean()

    # --- Negative loss ---
    num_neg = min(i.size(0) * neg_samples, 200000) # moderate sample size
    i_neg = torch.randint(0, num_nodes, (num_neg,), device=device)
    j_neg = torch.randint(0, num_nodes, (num_neg,), device=device)

    # Remove self-pairs
    neg_mask = i_neg != j_neg
    i_neg, j_neg = i_neg[neg_mask], j_neg[neg_mask]

    if i_neg.shape[0] > 0:
        neg_sim = (z1[i_neg] * z2[j_neg]).sum(dim=-1) / tau
        neg_loss = -F.logsigmoid(-neg_sim).mean()
    else:
        neg_loss = torch.tensor(0.0, device=device)

    return pos_loss + neg_loss + self_pos_loss


#----------------------------------# Poisson-related functions #----------------------------------#

def calculate_ll(P, F, X):
    """Poisson log-likelihood loss (STHD style).

    Args:
        P: [X, T] cell type probabilities.
        F: [X, T] precomputed F matrix (per-unit, per-type log-likelihood).
        X: number of spots.

    Returns:
        Negative mean log-likelihood (to be minimized).
    """
    res = torch.sum(P * F) / X
    return -res  # negated because the loss is minimized


def calculate_mixture_ll(P, n_raw, d, lambda_gt, eps=1e-8):
    """Deconvolution-style mixture Poisson negative log-likelihood.

    P is interpreted as cell type proportions. Unlike `calculate_ll`,
    the log is taken outside the mixture sum_t P * lambda, which makes the
    log-likelihood concave in P. The optimum therefore lies in the interior of
    the simplex, giving proportions rather than one-hot assignments.

    Args:
        P:         [A, T] softmax output (cell type proportions).
        n_raw:     [A, G] raw counts of each unit (sparse or dense).
        d:         [A]    sequencing depth, d = sum_g n.
        lambda_gt: [G, T] reference expression profiles (each column sums to 1).
        eps:       small constant for numerical stability.

    Returns:
        Negative log-likelihood averaged over units.
    """
    mix  = P @ lambda_gt.t()               # [A, G]; each row is a mixture profile summing to 1
    rate = d.unsqueeze(1) * mix + eps       # mu[a, g]
    log_rate = torch.log(rate)

    if n_raw.is_sparse:
        n_raw = n_raw.coalesce()
        idx, val = n_raw.indices(), n_raw.values()
        term1 = (val * log_rate[idx[0], idx[1]]).sum()
    else:
        term1 = (n_raw * log_rate).sum()

    ll = term1 - rate.sum()                 # sum n*log(mu) - mu; since sum_g mix = 1, the second term ~= sum d (a constant)
    return -ll / P.size(0)
