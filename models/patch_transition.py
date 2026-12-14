import torch
import torch.nn as nn


class PatchTransitionEncoder(nn.Module):
    """Encode inter-layer patch-token transitions into one compact vector.

    Input:  patch_delta of shape [B, T, N, D], where T = select_k - 1 is the
            number of adjacent layer transitions and N is the number of patches.
    Output: [B, P], the CLS output of a small Transformer encoder.
    """

    def __init__(
        self,
        input_dim=768,
        proj_dim=1024,
        num_transitions=4,
        patch_pool="mean",
        topk_patch=64,
        freq_alpha=0.5,
    ):
        super(PatchTransitionEncoder, self).__init__()

        if patch_pool not in ("mean", "topk"):
            raise ValueError("patch_pool should be one of ['mean', 'topk']")

        self.patch_pool = patch_pool
        self.topk_patch = topk_patch

        # Learnable residual-gating strength: gate = 1 + alpha * W_freq.
        self.alpha = nn.Parameter(torch.tensor(float(freq_alpha)))

        self.token_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, proj_dim),
            nn.GELU(),
        )

        self.pos_embedding = nn.Embedding(num_transitions, proj_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, proj_dim) * (proj_dim**-0.5))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=proj_dim,
            nhead=8,
            dim_feedforward=proj_dim * 4,
            dropout=0.3,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)

    def forward(self, patch_delta, freq_weight=None):
        # patch_delta: [B, T, N, D]
        h = self.token_proj(patch_delta)  # [B, T, N, P]
        if freq_weight is not None:
            # Apply the frequency gate AFTER projection: gating before the
            # LayerNorm inside token_proj would be normalized away (no-op).
            # Clamp alpha to a small range to bound the gate's logit drift.
            alpha = self.alpha.clamp(-0.2, 0.2)
            gate = 1.0 + alpha * freq_weight.unsqueeze(1)  # [B, 1, N, 1]
            h = h * gate

        if self.patch_pool == "topk":
            # Keep the patches with the largest transition magnitude.
            scores = patch_delta.norm(dim=-1).mean(dim=1)  # [B, N]
            _, topk_idx = torch.topk(scores, self.topk_patch, dim=-1)
            B, T, _, P = h.shape
            topk_idx = (
                topk_idx.unsqueeze(1).unsqueeze(-1).expand(B, T, self.topk_patch, P)
            )
            h = torch.gather(h, 2, topk_idx)

        h = h.mean(dim=2)  # [B, T, P]

        pos = self.pos_embedding(torch.arange(h.size(1), device=h.device))
        h = h + pos.unsqueeze(0)

        cls = self.cls_token.expand(h.size(0), -1, -1)
        h = torch.cat([cls, h], dim=1)

        out = self.encoder(h)
        return out[:, 0, :]
