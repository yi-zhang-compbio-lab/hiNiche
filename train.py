"""
Training and inference loops for hiNiche.

    * run_train_img : trains `hiNiche_img` (image-based data, cell -> niche).
    * run_train_seq : trains `hiNiche_seq` (sequencing-based data, spot -> cell -> niche).

Both functions read the mini-batches cached on disk by `utils.build_subgraph_data`
(or `utils.build_cell_subgraph_data`), train the model (or load an existing
checkpoint), and then return the per-level embeddings of every slice.
"""
import os
import glob
import queue
import random
import threading

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

import model
from utils import merge_embeddings


class ThreadedBlockLoader:
    """Iterate over cached mini-batch files (block_*.pt), loading them with background threads.

    Args:
        PATCH_LOC:   a directory (str) or a list of directories; blocks from all
                     directories are pooled together.
        shuffle:     whether to shuffle the block order at every iteration.
        prefetch:    maximum number of loaded blocks kept in memory.
        num_threads: number of loading threads.
    """

    def __init__(self, PATCH_LOC, shuffle=False, prefetch=4, num_threads=4):
        if isinstance(PATCH_LOC, str):
            PATCH_LOC = [PATCH_LOC]
        self.files = []
        for save_dir in PATCH_LOC:
            self.files += sorted(glob.glob(os.path.join(save_dir, "block_*.pt")))
        assert self.files, f"no block_*.pt in {PATCH_LOC}"
        self.shuffle, self.prefetch, self.num_threads = shuffle, prefetch, num_threads

    def __len__(self):
        return len(self.files)

    def __iter__(self):
        order = list(range(len(self.files)))
        if self.shuffle:
            random.shuffle(order)
        idx_q = queue.Queue()
        for i in order:
            idx_q.put(i)
        out_q = queue.Queue(maxsize=self.prefetch)   # bounds memory: at most `prefetch` blocks loaded

        def worker():
            while True:
                try:
                    i = idx_q.get_nowait()
                except queue.Empty:
                    return
                b = torch.load(self.files[i], map_location="cpu", weights_only=False)
                out_q.put(b)

        threads = [threading.Thread(target=worker, daemon=True)
                   for _ in range(self.num_threads)]
        for t in threads:
            t.start()
        for _ in range(len(order)):
            yield out_q.get()

def run_train_img(total_unit_number_per_level, PATCH_LOC, MODEL_SAVE_DIR = "./checkpoints/checkpoint.pt", ref_matrix = None, lr = 5e-3, in_dim = None, hidden_dim = 32, num_epochs = 100, edge_drop = 0.5, member_drop = 0.5, neg_samples = 5, tau = 1, alpha = 1, beta = 1, seed = 42, device = "cpu"):
    """Train `hiNiche_img` and generate embeddings for all slices.

    Single slice: pass a dict for `total_unit_number_per_level` and a directory
    string for `PATCH_LOC`. Multiple slices: pass two lists of equal length;
    blocks from all slices are shuffled and trained together, and embeddings
    are then generated slice by slice and concatenated.

    Args:
        total_unit_number_per_level: dict {"cell": N_cell, "niche": N_niche}, or a list of such dicts (one per slice).
        PATCH_LOC:      directory of cached blocks, or a list of directories (one per slice).
        MODEL_SAVE_DIR: checkpoint path. If the file exists, the model is loaded and
                        training is skipped; otherwise the trained model is saved there.
                        None = always train and do not save.
        ref_matrix:     [G, T] reference expression profiles; None = contrastive loss only.
        lr:             learning rate (Adam).
        in_dim:         input feature dimension.
        hidden_dim:     embedding dimension.
        num_epochs:     number of training epochs.
        edge_drop:      edge dropout probability for graph augmentation.
        member_drop:    member dropout probability in the aggregation matrices.
        neg_samples:    negative samples per edge in the contrastive loss.
        tau:            contrastive loss temperature.
        alpha:          weight of the negative log-likelihood loss.
        beta:           weight of the entropy loss.
        seed:           random seed.
        device:         torch device.

    Returns:
        emb_all:  dict {"cell", "niche"} of embeddings concatenated across all slices.
        slice_id: dict {"cell", "niche"}; slice index (0, 1, 2, ...) of each row of emb_all.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # === Normalize inputs to lists so single / multi-slice share the same logic ===
    if isinstance(total_unit_number_per_level, dict):
        total_unit_number_per_level = [total_unit_number_per_level]
    if isinstance(PATCH_LOC, str):
        PATCH_LOC = [PATCH_LOC]
    assert len(total_unit_number_per_level) == len(PATCH_LOC), "total_unit_number_per_level and PATCH_LOC must have the same length"
    multi_slice = len(PATCH_LOC) > 1

    # Reference profiles for niche-level deconvolution
    lambda_gt = torch.tensor(ref_matrix, dtype=torch.float32, device=device) if ref_matrix is not None else None

    Model = model.hiNiche_img(in_dim = in_dim, hidden_dim = hidden_dim, member_drop = member_drop).to(device)

    if MODEL_SAVE_DIR is not None and os.path.exists(MODEL_SAVE_DIR):
        print(f"Found existing model at {MODEL_SAVE_DIR}, loading it and skipping training...")
        Model.load_state_dict(torch.load(MODEL_SAVE_DIR, map_location=device))
    else:
        # Multi-slice: pool blocks from all directories into one shuffled loader
        train_loader = ThreadedBlockLoader(PATCH_LOC, shuffle=multi_slice, prefetch=4, num_threads=4)
        optimizer = torch.optim.Adam(Model.parameters(), lr=lr)

        Model.train()

        for epoch in range(1, num_epochs + 1):
            loss_record = [torch.tensor(0.0, device=device) for _ in range(3)]
            pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch}")
            for bid, batch in pbar:
                batch = batch.to(device)

                # Two augmented views of the cell graph
                cell_adj1 = model.dropout_edges(batch.adj["cell"], len(batch.node_idx["cell"]), edge_drop)
                cell_adj2 = model.dropout_edges(batch.adj["cell"], len(batch.node_idx["cell"]), edge_drop)

                embs, z_contras1, z_contras2 = Model(batch.x_input,
                                                    cell_adj1,
                                                    cell_adj2,
                                                    batch.S["c2n"])

                loss_nll = torch.tensor(0.0, device=device)
                loss_entropy = torch.tensor(0.0, device=device)
                loss_contrastive = torch.tensor(0.0, device=device)

                core_masks = {
                    "cell": batch.core_mask["cell"],
                    "niche": batch.core_mask["niche"],
                }

                keys = ["cell", "niche"]

                # Contrastive loss (no spot level; niche uses its own graph if available, otherwise the cell graph)
                for k in ["cell", "niche"]:
                    adj_k = batch.adj_core.get(k, batch.adj_core["cell"])
                    loss_contrastive += model.SparseContrastiveLoss(z_contras1[k][batch.core_mask[k]],
                                                            z_contras2[k][batch.core_mask[k]],
                                                            adj_k, tau, neg_samples)

                prob_all = {k: F.softmax(embs[k], dim=1) for k in keys}

                # === Restrict to core units ===
                prob_core = {k: prob_all[k][core_masks[k]] for k in keys}
                if ref_matrix is not None:
                    # Cell level: single-type Poisson likelihood
                    loss_nll += model.calculate_ll(prob_core["cell"], batch.F["cell"], core_masks["cell"].sum().item())

                    # Niche level: mixture Poisson likelihood (deconvolution, uses raw counts)
                    n_raw = batch.n_raw["niche"]
                    d_niche = torch.sparse.sum(n_raw, dim=1).to_dense() if n_raw.is_sparse else n_raw.sum(dim=1)
                    loss_nll += model.calculate_mixture_ll(prob_core["niche"], n_raw, d_niche, lambda_gt)

                    # Entropy loss (cell level)
                    for k in ["cell"]:
                        mean_prob = prob_core[k].mean(dim=0)
                        loss_entropy += torch.sum(mean_prob * torch.log(mean_prob + 1e-8))

                    loss = loss_contrastive + alpha*loss_nll + beta*loss_entropy
                else:
                    loss = loss_contrastive

                loss_record[0] += loss_contrastive.item()
                loss_record[1] += loss_nll.item()
                loss_record[2] += loss_entropy.item()

                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                if ref_matrix is not None:
                    pbar.set_postfix({
                        "cl": f"{loss_record[0]/(bid + 1):.4f}",
                        "nll": f"{loss_record[1]/(bid + 1):.4f}",
                        "entp": f"{loss_record[2]/(bid + 1):.4f}",
                    })
                else:
                    pbar.set_postfix({
                        "cl": f"{loss_record[0]/(bid + 1):.4f}"
                    })

        print("Training finished!")

        if MODEL_SAVE_DIR is not None:
            os.makedirs(os.path.dirname(MODEL_SAVE_DIR) or ".", exist_ok=True)
            torch.save(Model.state_dict(), MODEL_SAVE_DIR)
            print(f"Model saved to {MODEL_SAVE_DIR}")

    # === Generate embeddings slice by slice (node_idx is local to each slice, so slices use separate loaders) ===
    Model.eval()
    keys = ["cell", "niche"]
    embs_per_slice = []
    for i, save_dir in enumerate(PATCH_LOC):
        n = total_unit_number_per_level[i]
        emb = {k: torch.zeros((n[k], hidden_dim)) for k in keys}
        dup = {k: torch.zeros(n[k]) for k in keys}

        eval_loader = ThreadedBlockLoader(save_dir, shuffle=False, prefetch=4, num_threads=4)
        with torch.no_grad():
            for batch in tqdm(eval_loader, total=len(eval_loader), desc=f"generating embeddings (slice {i})..."):
                batch = batch.to(device)
                embs, _, _ = Model(batch.x_input,
                                   batch.adj["cell"],
                                   batch.adj["cell"],
                                   batch.S["c2n"])
                for k in keys:
                    merge_embeddings(emb[k], dup[k], embs[k], batch.node_idx[k], batch.core_mask[k])

        # Average over blocks in which each unit appeared as core
        for k in keys:
            emb[k] = emb[k] / (dup[k].unsqueeze(1) + 1e-8)
        embs_per_slice.append(emb)

    # === Concatenate across slices and record the slice of each row ===
    emb_all = {k: torch.cat([e[k] for e in embs_per_slice], dim=0) for k in keys}
    slice_id = {k: torch.cat([torch.full((e[k].shape[0],), i, dtype=torch.long)
                              for i, e in enumerate(embs_per_slice)]) for k in keys}

    return emb_all, slice_id

def run_train_seq(total_unit_number_per_level, PATCH_LOC, MODEL_SAVE_DIR = "./checkpoints/checkpoint.pt", ref_matrix = None, lr = 5e-3, in_dim = None, hidden_dim = 32, num_epochs = 50, edge_drop = 0.5, member_drop = 0.5, neg_samples = 5, tau = 1, alpha = 1, beta = 1, seed = 42, device = "cpu"):
    """Train `hiNiche_seq` and generate embeddings for all slices.

    Single slice: pass a dict for `total_unit_number_per_level` and a directory
    string for `PATCH_LOC`. Multiple slices: pass two lists of equal length;
    blocks from all slices are shuffled and trained together, and embeddings
    are then generated slice by slice and concatenated.

    Args:
        total_unit_number_per_level: dict {"spot": N_spot, "cell": N_cell, "niche": N_niche},
                        or a list of such dicts (one per slice).
        PATCH_LOC:      directory of cached blocks, or a list of directories (one per slice).
        MODEL_SAVE_DIR: checkpoint path. If the file exists, the model is loaded and
                        training is skipped; otherwise the trained model is saved there.
                        None = always train and do not save.
        ref_matrix:     [G, T] reference expression profiles; None = contrastive loss only
                        (hidden_dim can then be arbitrary).
        lr:             learning rate (Adam).
        in_dim:         input feature dimension.
        hidden_dim:     embedding dimension.
        num_epochs:     number of training epochs.
        edge_drop:      edge dropout probability for graph augmentation.
        member_drop:    member dropout probability in the aggregation matrices.
        neg_samples:    negative samples per edge in the contrastive loss.
        tau:            contrastive loss temperature.
        alpha:          weight of the negative log-likelihood loss.
        beta:           weight of the entropy loss.
        seed:           random seed.
        device:         torch device.

    Returns:
        emb_all:  dict {"spot", "cell", "niche"} of embeddings concatenated across all
                  slices; can be clustered directly to obtain cross-slice niches.
        slice_id: dict {"spot", "cell", "niche"}; slice index (0, 1, 2, ...) of each row
                  of emb_all, used to map results back to each slice.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # === Normalize inputs to lists so single / multi-slice share the same logic ===
    if isinstance(total_unit_number_per_level, dict):
        total_unit_number_per_level = [total_unit_number_per_level]
    if isinstance(PATCH_LOC, str):
        PATCH_LOC = [PATCH_LOC]
    assert len(total_unit_number_per_level) == len(PATCH_LOC), "total_unit_number_per_level and PATCH_LOC must have the same length"
    multi_slice = len(PATCH_LOC) > 1

    # Reference profiles for niche-level deconvolution
    lambda_gt = torch.tensor(ref_matrix, dtype=torch.float32, device=device) if ref_matrix is not None else None

    Model = model.hiNiche_seq(in_dim = in_dim, hidden_dim = hidden_dim, member_drop = member_drop).to(device)

    if MODEL_SAVE_DIR is not None and os.path.exists(MODEL_SAVE_DIR):
        print(f"Found existing model at {MODEL_SAVE_DIR}, loading it and skipping training...")
        Model.load_state_dict(torch.load(MODEL_SAVE_DIR, map_location=device))
    else:
        # Multi-slice: pool blocks from all directories into one shuffled loader
        train_loader = ThreadedBlockLoader(PATCH_LOC, shuffle=multi_slice, prefetch=4, num_threads=4)
        optimizer = torch.optim.Adam(Model.parameters(), lr=lr)

        Model.train()

        for epoch in range(1, num_epochs + 1):
            loss_record = [torch.tensor(0.0, device=device) for _ in range(3)]
            pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch}")
            for bid, batch in pbar:
                batch = batch.to(device)

                # Two augmented views of the spot graph
                spot_adj1 = model.dropout_edges(batch.adj["spot"], len(batch.node_idx["spot"]), edge_drop)
                spot_adj2 = model.dropout_edges(batch.adj["spot"], len(batch.node_idx["spot"]), edge_drop)

                embs, z_contras1, z_contras2 = Model(batch.x_input,
                                                    spot_adj1,
                                                    spot_adj2,
                                                    batch.S["s2c"],
                                                    batch.S["c2n"])
                loss_nll = torch.tensor(0.0, device=device)
                loss_entropy = torch.tensor(0.0, device=device)
                loss_contrastive = torch.tensor(0.0, device=device)

                # === Core masks ===
                core_masks = {
                    "spot": batch.core_mask["spot"],
                    "cell": batch.core_mask["cell"],
                    "niche": batch.core_mask["niche"],
                }

                keys = ["spot","cell", "niche"]

                # Contrastive loss (each level uses its own graph: spot / cell = spatial, niche = expression PCA-KNN)
                for k in keys:
                    loss_contrastive += model.SparseContrastiveLoss(
                        z_contras1[k][core_masks[k]], z_contras2[k][core_masks[k]],
                        batch.adj_core[k], tau, neg_samples)

                # === NLL / entropy only with a reference (otherwise contrastive learning only) ===
                if ref_matrix is not None:
                    prob_all = {k: F.softmax(embs[k], dim=1) for k in keys}
                    prob_core = {k: prob_all[k][core_masks[k]] for k in keys}

                    # Spot / cell level: single-type Poisson likelihood
                    for k in ["spot","cell"]:
                        F_core = batch.F[k]
                        X_core = core_masks[k].sum().item()
                        loss_nll += model.calculate_ll(prob_core[k], F_core, X_core)

                    # Niche level: mixture Poisson likelihood (deconvolution, uses raw counts)
                    n_raw = batch.n_raw["niche"]
                    d_niche = torch.sparse.sum(n_raw, dim=1).to_dense()
                    loss_nll += model.calculate_mixture_ll(prob_core["niche"], n_raw, d_niche, lambda_gt)

                    # Entropy loss (spot / cell levels)
                    for k in ["spot","cell"]:
                        mean_prob = prob_core[k].mean(dim=0)
                        loss_entropy += torch.sum(mean_prob * torch.log(mean_prob + 1e-8))
                    loss = loss_contrastive + alpha*loss_nll + beta*loss_entropy

                else:
                    loss = loss_contrastive    # no reference: contrastive loss only

                # === Record losses ===
                loss_record[0] += loss_contrastive.item()
                loss_record[1] += loss_nll.item()
                loss_record[2] += loss_entropy.item()

                loss.backward()
                optimizer.step()
                optimizer.zero_grad()


                pbar.set_postfix({
                    "cl": f"{loss_record[0]/(bid + 1):.4f}",
                    "nll": f"{loss_record[1]/(bid + 1):.4f}",
                    "entp": f"{loss_record[2]/(bid + 1):.4f}",
                })

        print("Training finished!")

        if MODEL_SAVE_DIR is not None:
            os.makedirs(os.path.dirname(MODEL_SAVE_DIR), exist_ok=True)
            torch.save(Model.state_dict(), MODEL_SAVE_DIR)
            print(f"Model saved to {MODEL_SAVE_DIR}")

    # === Generate embeddings slice by slice (node_idx is local to each slice, so slices use separate loaders) ===
    Model.eval()
    keys = ["spot", "cell", "niche"]
    embs_per_slice = []
    for i, save_dir in enumerate(PATCH_LOC):
        n = total_unit_number_per_level[i]
        emb = {k: torch.zeros((n[k], hidden_dim)) for k in keys}
        dup = {k: torch.zeros(n[k]) for k in keys}

        eval_loader = ThreadedBlockLoader(save_dir, shuffle=False, prefetch=4, num_threads=4)
        with torch.no_grad():
            for batch in tqdm(eval_loader, total=len(eval_loader), desc=f"generating embeddings (slice {i})..."):
                batch = batch.to(device)
                embs, _, _ = Model(batch.x_input,
                                   batch.adj["spot"],
                                   batch.adj["spot"],
                                   batch.S["s2c"],
                                   batch.S["c2n"])
                for k in keys:
                    merge_embeddings(emb[k], dup[k], embs[k], batch.node_idx[k], batch.core_mask[k])

        # Average over blocks in which each unit appeared as core
        for k in keys:
            emb[k] = emb[k] / (dup[k].unsqueeze(1) + 1e-8)
        embs_per_slice.append(emb)

    # === Concatenate across slices and record the slice of each row ===
    emb_all = {k: torch.cat([e[k] for e in embs_per_slice], dim=0) for k in keys}
    slice_id = {k: torch.cat([torch.full((e[k].shape[0],), i, dtype=torch.long)
                              for i, e in enumerate(embs_per_slice)]) for k in keys}

    return emb_all, slice_id
