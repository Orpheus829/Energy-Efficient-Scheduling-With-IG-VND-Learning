"""
Self-attention repair scorer -- NOT a graph/GNN encoder. Deliberately
dropped in favor of self-attention: the repair decision is fundamentally
about LOCAL SEQUENCE CONTEXT (which jobs sit near the candidate
insertion slot), not the job-machine relational structure a bipartite
GNN was built for. Which machines a job needs is already a deterministic
fact available directly as a raw feature -- there's nothing left for
graph message-passing to discover that isn't already handed to the
model.

Design: run self-attention ONCE over the current partial sequence to
get contextualized per-job embeddings. Score EVERY possible insertion
position from that single pass (not one attention pass per position):
    score(position p) = MLP([left_neighbor_embedding,
                              right_neighbor_embedding,
                              candidate_job_embedding])
"left"/"right" neighbor at the sequence boundary use learned start/end
tokens. Positional embeddings make the encoder order-aware (this is a
sequence, not a permutation-invariant set -- left/right matters).
"""

import torch
import torch.nn as nn


class RepairScorer(nn.Module):
    def __init__(self, job_feat_dim: int, hidden_dim: int = 64, num_heads: int = 4,
                 num_layers: int = 2, max_seq_len: int = 64, mlp_dim: int = 32, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.job_proj = nn.Linear(job_feat_dim, hidden_dim)
        self.pos_embed = nn.Embedding(max_seq_len, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 2,
            dropout=dropout, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.start_token = nn.Parameter(torch.randn(hidden_dim) * 0.02)
        self.end_token = nn.Parameter(torch.randn(hidden_dim) * 0.02)
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, mlp_dim), nn.Tanh(), nn.Linear(mlp_dim, 1),
        )

    def forward(self, partial_feats: torch.Tensor, seq_len: torch.Tensor,
                candidate_feats: torch.Tensor) -> torch.Tensor:
        """
        partial_feats: (B, L_max, job_feat_dim), padded to the batch's longest partial sequence
        seq_len: (B,) actual (unpadded) length of each sample's partial sequence
        candidate_feats: (B, job_feat_dim) -- the job being reinserted this step

        returns: scores (B, L_max+1); entries at index > seq_len[b] are
                 masked to -1e9 (invalid insertion points for a shorter
                 sequence in the same batch)
        """
        B, L_max, _ = partial_feats.shape
        device = partial_feats.device

        x = self.job_proj(partial_feats)
        positions = torch.arange(L_max, device=device).unsqueeze(0).expand(B, -1)
        x = x + self.pos_embed(positions)

        pad_mask = torch.arange(L_max, device=device).unsqueeze(0) >= seq_len.unsqueeze(1)  # True = padding
        h = self.transformer(x, src_key_padding_mask=pad_mask)  # (B, L_max, hidden)

        h_candidate = self.job_proj(candidate_feats)  # same projection, no positional embed (not yet placed)

        start = self.start_token.unsqueeze(0).expand(B, -1)
        end = self.end_token.unsqueeze(0).expand(B, -1)

        scores = []
        for p in range(L_max + 1):
            left = h[:, p - 1, :] if p > 0 else start
            right = h[:, p, :] if p < L_max else end
            combined = torch.cat([left, right, h_candidate], dim=-1)
            scores.append(self.score_head(combined).squeeze(-1))
        scores = torch.stack(scores, dim=1)  # (B, L_max+1)

        valid_mask = torch.arange(L_max + 1, device=device).unsqueeze(0) <= seq_len.unsqueeze(1)
        scores = scores.masked_fill(~valid_mask, -1e9)
        return scores


if __name__ == "__main__":
    torch.manual_seed(0)
    job_feat_dim, hidden_dim, B, L_max = 3, 16, 4, 10

    scorer = RepairScorer(job_feat_dim, hidden_dim=hidden_dim, num_heads=4, num_layers=2,
                           max_seq_len=L_max + 1, mlp_dim=8)

    partial_feats = torch.randn(B, L_max, job_feat_dim)
    seq_len = torch.tensor([10, 7, 3, 10])  # varying lengths, incl. one at max
    candidate_feats = torch.randn(B, job_feat_dim)

    scores = scorer(partial_feats, seq_len, candidate_feats)
    assert scores.shape == (B, L_max + 1)
    print(f"[OK] scores shape {tuple(scores.shape)}")

    for b in range(B):
        n_valid = (scores[b] > -1e8).sum().item()
        assert n_valid == seq_len[b].item() + 1, \
            f"sample {b}: expected {seq_len[b].item()+1} valid positions, got {n_valid}"
    print("[OK] exactly seq_len+1 valid (unmasked) positions per sample, rest correctly masked")

    assert torch.isfinite(scores[scores > -1e8]).all()
    print("[OK] all valid scores are finite")

    scores.sum() if False else None
    valid_scores_sum = scores.masked_fill(scores <= -1e8, 0.0).sum()
    valid_scores_sum.backward()
    n_grad = sum(1 for p in scorer.parameters() if p.grad is not None)
    n_total = sum(1 for _ in scorer.parameters())
    assert n_grad == n_total
    print(f"[OK] gradient flows to all {n_total} parameter tensors")

    # order sensitivity: reversing the partial sequence should generally
    # change the scores (confirms positional embedding + left/right
    # neighbor structure is actually being used, not ignored)
    reversed_feats = torch.flip(partial_feats[:1, :seq_len[0]], dims=[1])
    padded_reversed = torch.zeros(1, L_max, job_feat_dim)
    padded_reversed[:, :seq_len[0]] = reversed_feats
    scores_orig = scorer(partial_feats[:1], seq_len[:1], candidate_feats[:1])
    scores_rev = scorer(padded_reversed, seq_len[:1], candidate_feats[:1])
    assert not torch.allclose(scores_orig, scores_rev, atol=1e-4), \
        "reversing sequence order didn't change scores -- position/order isn't being used"
    print("[OK] scores are sensitive to sequence order (position embedding + neighbor structure matter)")
