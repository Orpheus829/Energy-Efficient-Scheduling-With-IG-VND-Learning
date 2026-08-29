"""
Trains the self-attention repair scorer via ranking (cross-entropy)
loss on brute-force destroy/repair's logged trials. No RL, no GA/SA/NSGA-II in
this loop -- purely supervised, offline, from ig/generate_labels.py's
output.

Loss: within each group (one repair step's candidate positions), treat
the lowest-true-cost position as the target class and apply standard
cross-entropy over the model's predicted scores. This is what the
"argmax hit-rate" metric directly measures: did argmax(predicted
scores) == the true best position.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import json
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import yaml

from data.data_generation import CMSProblem
from ig.ranking_dataset import build_job_features, group_triples
from model.repair_scorer import RepairScorer


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def collate_batch(batch_groups: list, feature_cache: dict, device):
    """Pads a batch of groups to the batch's longest partial sequence."""
    L_max = max(len(g["partial_sequence"]) for g in batch_groups)
    job_feat_dim = next(iter(feature_cache.values())).shape[1]
    B = len(batch_groups)

    partial_feats = np.zeros((B, L_max, job_feat_dim), dtype=np.float32)
    seq_len = np.zeros(B, dtype=np.int64)
    candidate_feats = np.zeros((B, job_feat_dim), dtype=np.float32)
    targets = np.zeros(B, dtype=np.int64)

    for i, g in enumerate(batch_groups):
        feats = feature_cache[g["dataset_path"]]
        L = len(g["partial_sequence"])
        seq_len[i] = L
        for j, job in enumerate(g["partial_sequence"]):
            partial_feats[i, j] = feats[job]
        candidate_feats[i] = feats[g["candidate_job"]]
        targets[i] = g["target_position"]

    return (
        torch.tensor(partial_feats, device=device),
        torch.tensor(seq_len, device=device),
        torch.tensor(candidate_feats, device=device),
        torch.tensor(targets, device=device),
    )


def hit_rate(scores: torch.Tensor, targets: torch.Tensor) -> float:
    preds = scores.argmax(dim=-1)
    return (preds == targets).float().mean().item()


def train(config_path: str = "config_repair_scorer.yaml"):
    cfg = load_config(config_path)
    seed = cfg["training"]["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if (cfg["training"].get("device", "auto") != "cpu"
                                      and torch.cuda.is_available()) else "cpu")
    print(f"Device: {device}")

    with open(cfg["data"]["labels_path"]) as f:
        label_data = json.load(f)
    triples = label_data["triples"]
    print(f"Loaded {len(triples)} triples from {cfg['data']['labels_path']}")

    groups = group_triples(triples)
    print(f"Grouped into {len(groups)} ranking groups")

    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n_val = max(1, round(len(groups) * cfg["training"]["val_fraction"]))
    val_groups, train_groups = groups[:n_val], groups[n_val:]
    print(f"Train groups: {len(train_groups)}, val groups: {len(val_groups)}")

    dataset_paths = sorted(set(g["dataset_path"] for g in groups))
    feature_cache = {p: build_job_features(CMSProblem.load(p)) for p in dataset_paths}
    job_feat_dim = next(iter(feature_cache.values())).shape[1]
    max_seq_len = max(len(g["partial_sequence"]) for g in groups) + 1

    m = cfg["model"]
    scorer = RepairScorer(
        job_feat_dim, hidden_dim=m["hidden_dim"], num_heads=m["num_heads"],
        num_layers=m["num_layers"], max_seq_len=max_seq_len, mlp_dim=m.get("mlp_dim", 32),
        dropout=m["dropout"],
    ).to(device)

    optimizer = torch.optim.Adam(scorer.parameters(), lr=cfg["training"]["learning_rate"])
    criterion = nn.CrossEntropyLoss()

    batch_size = cfg["training"]["batch_size"]
    n_epochs = cfg["training"]["n_epochs"]
    history = []
    t0 = time.time()

    for epoch in range(n_epochs):
        scorer.train()
        rng.shuffle(train_groups)
        epoch_losses, epoch_hits = [], []
        for i in range(0, len(train_groups), batch_size):
            batch = train_groups[i:i + batch_size]
            partial_feats, seq_len, candidate_feats, targets = collate_batch(batch, feature_cache, device)

            scores = scorer(partial_feats, seq_len, candidate_feats)
            loss = criterion(scores, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())
            epoch_hits.append(hit_rate(scores, targets))

        scorer.eval()
        val_hits = []
        with torch.no_grad():
            for i in range(0, len(val_groups), batch_size):
                batch = val_groups[i:i + batch_size]
                partial_feats, seq_len, candidate_feats, targets = collate_batch(batch, feature_cache, device)
                scores = scorer(partial_feats, seq_len, candidate_feats)
                val_hits.append(hit_rate(scores, targets))

        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(epoch_losses)),
            "train_hit_rate": float(np.mean(epoch_hits)),
            "val_hit_rate": float(np.mean(val_hits)) if val_hits else None,
        }
        history.append(record)
        if epoch % cfg["training"].get("log_every", 5) == 0 or epoch == n_epochs - 1:
            print(f"epoch {epoch:4d}/{n_epochs}  loss={record['train_loss']:.4f}  "
                  f"train_hit_rate={record['train_hit_rate']:.4f}  "
                  f"val_hit_rate={record['val_hit_rate']:.4f}  [{time.time()-t0:.1f}s]")

    print(f"\nTraining finished in {time.time()-t0:.1f}s")

    out_dir = cfg["output"]["results_dir"]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{cfg['output']['run_name']}_history.json"), "w") as f:
        json.dump({"config": cfg, "history": history}, f, indent=2)
    torch.save(
        {"state_dict": scorer.state_dict(), "job_feat_dim": job_feat_dim, "max_seq_len": max_seq_len,
         "hidden_dim": m["hidden_dim"], "num_heads": m["num_heads"], "num_layers": m["num_layers"],
         "mlp_dim": m.get("mlp_dim", 32)},
        os.path.join(out_dir, f"{cfg['output']['run_name']}_scorer.pt"),
    )
    print(f"Checkpoint + history saved to {out_dir}/{cfg['output']['run_name']}_*")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the repair scorer via ranking loss.")
    parser.add_argument("--config", type=str, default="config_repair_scorer.yaml")
    args = parser.parse_args()
    train(args.config)
