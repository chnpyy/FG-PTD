import torch
import torch.nn as nn
import torch.nn.functional as F

from .clip import clip
from .frequency_guidance import (
    CrossLayerFreqTransition,
    FrequencyContextEncoder,
    FrequencyGuidance,
)
from .patch_transition import PatchTransitionEncoder

CHANNELS = {
    "RN50": 1024,
    "ViT-L/14": 1024,
    "ViT-L/14@336px": 1024,
}


class Hook:
    def __init__(self, name, module):
        self.name = name
        self.hook = module.register_forward_hook(self.hook_fn)

    def hook_fn(self, module, input, output):
        self.input = input
        self.output = output

    def close(self):
        self.hook.remove()


class LayerSelector(nn.Module):
    def __init__(
        self,
        num_layers,
        select_k,
        cnt,
        training,
        initial_tau=1.0,
        final_tau=0.1,
        anneal_steps=1000,
        freq_context_dim=0,
    ):
        super(LayerSelector, self).__init__()

        self.num_choices = num_layers - select_k + 1
        if self.num_choices <= 0:
            raise ValueError(
                f"select_k ({select_k}) must be <=  num_layers ({num_layers})"
            )

        self.num_layers = num_layers
        self.select_k = select_k

        # One learned prior logit per candidate window.
        self.logits = nn.Parameter(torch.randn(self.num_choices))

        # Predict image-specific offsets for the window logits.
        if freq_context_dim > 0:
            self.freq_gate = nn.Sequential(
                nn.LayerNorm(freq_context_dim),
                nn.Linear(freq_context_dim, self.num_choices),
            )
            # Start with the global prior alone.
            nn.init.zeros_(self.freq_gate[1].weight)
            nn.init.zeros_(self.freq_gate[1].bias)
        else:
            self.freq_gate = None

        self.cnt = cnt

        self.is_training_mode = training
        self.initial_tau = initial_tau
        self.final_tau = final_tau
        self.anneal_steps = anneal_steps
        self.current_tau = initial_tau

    def _update_tau(self):
        if self.is_training_mode:
            self.cnt["selector_step"] = self.cnt.get("selector_step", 0) + 1
            step = self.cnt["selector_step"]

            ratio = min(1.0, step / self.anneal_steps)
            self.current_tau = (
                self.initial_tau - (self.initial_tau - self.final_tau) * ratio
            )
        else:
            self.current_tau = self.final_tau

    def forward(self, all_features, freq_context=None):
        batch_size = all_features.shape[0]

        # Add optional frequency offsets to the shared prior.
        logits = self.logits.unsqueeze(0).expand(batch_size, -1)
        if freq_context is not None and self.freq_gate is not None:
            logits = logits + self.freq_gate(freq_context)

        if self.is_training_mode and self.training:
            self._update_tau()
            selection_probs = F.gumbel_softmax(
                logits,
                tau=self.current_tau,
                hard=True,
                dim=-1,
            )
        else:
            # Deterministic per-image selection during evaluation.
            self.current_tau = self.final_tau
            selection_probs = torch.zeros_like(logits)
            selection_probs.scatter_(1, logits.argmax(dim=-1, keepdim=True), 1.0)

        all_windows = []
        for i in range(self.num_choices):
            # Extract a consecutive window starting at i.
            window = all_features[:, i : i + self.select_k, :]
            all_windows.append(window)

        # stacked_windows shape: [B, num_choices, select_k, D]
        stacked_windows = torch.stack(all_windows, dim=1)

        # [B, num_choices] -> [B, num_choices, 1, 1]
        selection_probs_expanded = selection_probs.view(
            batch_size, self.num_choices, 1, 1
        )

        weighted_windows = stacked_windows * selection_probs_expanded
        # print(selection_probs_expanded)

        selected_features = torch.sum(weighted_windows, dim=1)

        return selected_features, selection_probs


class CLIPModel(nn.Module):
    def __init__(
        self,
        name,
        num_classes=1,
        select_num=5,
        training=True,
        cnt=None,
        use_patch_transition=False,
        use_freq_guidance=False,
        freq_mode="dwt_fft",
        patch_pool="mean",
        topk_patch=64,
        freq_alpha=0.5,
        fusion_mode="gated",
        detach_clip_features=False,
        use_cross_layer_freq=False,
        freq_proj_dim=256,
        use_freq_select=False,
        freq_context_dim=128,
    ):
        super(CLIPModel, self).__init__()

        print(name)
        self.model, self.preprocess = clip.load(name, device="cpu")

        self.cnt = cnt if cnt is not None else {}

        if fusion_mode not in ("concat", "gated", "dual_domain"):
            raise ValueError(
                "fusion_mode should be one of ['concat', 'gated', 'dual_domain']"
            )

        self.model.requires_grad_(False)

        self.hooks = []
        for i in range(11, 20):
            self.hooks.append(
                Hook(f"block_{i}", self.model.visual.transformer.resblocks[i])
            )

        proj_dim = 1024
        self.sequence_length = len(self.hooks)

        self.selector = LayerSelector(
            num_layers=self.sequence_length,
            select_k=select_num,
            cnt=self.cnt,
            training=training,
            freq_context_dim=freq_context_dim if use_freq_select else 0,
        )

        self.origin_pos_embedding = nn.Embedding(select_num, proj_dim)
        self.delta_pos_embedding = nn.Embedding(select_num - 1, proj_dim)

        self.origin_cls = nn.Parameter(torch.randn(1, 1, proj_dim))
        self.delta_cls = nn.Parameter(torch.randn(1, 1, proj_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=proj_dim,
            nhead=8,
            dim_feedforward=proj_dim * 4,
            dropout=0.3,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)

        self.use_patch_transition = use_patch_transition
        self.use_freq_guidance = use_freq_guidance
        self.use_cross_layer_freq = use_cross_layer_freq
        self.use_freq_select = use_freq_select
        self.freq_mode = freq_mode
        self.fusion_mode = fusion_mode
        self.detach_clip_features = detach_clip_features

        if use_freq_select and (use_freq_guidance or use_cross_layer_freq):
            raise ValueError(
                "--use_freq_select cannot be combined with --use_freq_guidance "
                "or --use_cross_layer_freq"
            )

        self.patch_transition = None
        self.frequency_guidance = None
        self.cross_layer_freq = None
        self.freq_context_encoder = None

        # Build classification head dimension dynamically
        head_dim = proj_dim * 2  # origin + delta CLS branches (always present)

        if use_patch_transition:
            input_dim = CHANNELS.get(name, proj_dim)
            # PatchTransitionEncoder no longer needs freq_alpha when using
            # CrossLayerFreqTransition (frequency is a separate branch)
            self.patch_transition = PatchTransitionEncoder(
                input_dim=input_dim,
                proj_dim=proj_dim,
                num_transitions=select_num - 1,
                patch_pool=patch_pool,
                topk_patch=topk_patch,
                freq_alpha=0.0 if use_cross_layer_freq else freq_alpha,
            )
            head_dim += proj_dim

        if use_cross_layer_freq:
            if not use_patch_transition:
                raise ValueError(
                    "--use_cross_layer_freq requires --use_patch_transition"
                )
            self.cross_layer_freq = CrossLayerFreqTransition(
                input_dim=CHANNELS.get(name, proj_dim),
                proj_dim=freq_proj_dim,
                num_transitions=select_num - 1,
                patch_pool=patch_pool,
                topk_patch=topk_patch,
            )
            head_dim += freq_proj_dim

        if use_freq_guidance and not use_cross_layer_freq:
            # Original pixel-level frequency guidance (for ablation comparison)
            if not use_patch_transition:
                raise ValueError("--use_freq_guidance requires --use_patch_transition")
            self.frequency_guidance = FrequencyGuidance(freq_mode=freq_mode)

        if use_freq_select:
            # Frequency-modulated layer selection (replaces multiplicative gating).
            self.freq_context_encoder = FrequencyContextEncoder(
                freq_mode=freq_mode, out_dim=freq_context_dim
            )

        self.classification_head = nn.Sequential(
            nn.LayerNorm(head_dim), nn.Linear(head_dim, num_classes)
        )

    def extract_cls_features(self, freq_context=None):
        tensors = []
        for hook in self.hooks:
            x_out = hook.output[0, :, :]  # [B, D]

            tensors.append(x_out)
        g = torch.stack(tensors, dim=1)  # [B, num_layers, D]
        selected_features, selection_probs = self.selector(g, freq_context)
        return selected_features, tensors[-1], selection_probs

    def extract_patch_features(self):
        tensors = []
        for hook in self.hooks:
            patch_tokens = hook.output[1:, :, :].permute(1, 0, 2)  # [B, N, D]
            tensors.append(patch_tokens)
        return torch.stack(tensors, dim=1)  # [B, num_layers, N, D]

    def self_attention(self, cls_features, delta=False):
        selected_features = cls_features
        if delta:
            selected_features = (
                selected_features[:, 1:, :] - selected_features[:, :-1, :]
            )
            pos_emb = self.delta_pos_embedding(
                torch.arange(selected_features.size(1), device=selected_features.device)
            )
            cls_token = self.delta_cls
        else:
            pos_emb = self.origin_pos_embedding(
                torch.arange(selected_features.size(1), device=selected_features.device)
            )
            cls_token = self.origin_cls

        # Add positional embeddings and the aggregation token.
        batch_size = selected_features.size(0)
        pos_emb = pos_emb.unsqueeze(0).expand(batch_size, -1, -1)
        g = selected_features + pos_emb
        # g = selected_features

        cls = cls_token.expand(batch_size, -1, -1)
        g = torch.cat((cls, g), dim=1)

        # Encode the selected sequence.
        transformer_output = self.encoder(g)

        return transformer_output

    def forward(self, x, return_feature=False):
        features = self.model.encode_image(x)
        freq_context = self.freq_context_encoder(x) if self.use_freq_select else None
        cls_features, _, selection_probs = self.extract_cls_features(freq_context)
        if return_feature:
            return features

        origin_output = self.self_attention(cls_features, False)
        delta_output = self.self_attention(cls_features, True)

        origin_output = origin_output[:, 0, :]
        delta_output = delta_output[:, 0, :]

        final_features = [origin_output, delta_output]

        if self.use_patch_transition:
            patch_features = self.extract_patch_features()
            if self.detach_clip_features:
                patch_features = patch_features.detach()

            # Use the same layer window selected for CLS tokens
            start = selection_probs.argmax(dim=-1)  # [B]
            layer_idx = start[:, None] + torch.arange(
                self.selector.select_k, device=patch_features.device
            )
            B, _, N, D = patch_features.shape
            layer_idx = layer_idx[:, :, None, None].expand(
                B, self.selector.select_k, N, D
            )
            selected_patch = torch.gather(patch_features, 1, layer_idx)

            # Spatial patch transition: delta between adjacent layers
            patch_delta = selected_patch[:, 1:] - selected_patch[:, :-1]

            if self.use_cross_layer_freq:
                # ── Dual-Domain: spatial + frequency parallel branches ──
                # Spatial branch (no frequency gating)
                patch_output = self.patch_transition(patch_delta, freq_weight=None)
                final_features.append(patch_output)

                # Frequency branch: per-layer FFT high-pass -> freq_delta
                freq_output = self.cross_layer_freq(selected_patch)
                final_features.append(freq_output)

            elif self.use_freq_guidance and self.fusion_mode == "gated":
                # ── Original: frequency-guided spatial gating ──
                freq_weight = self.frequency_guidance(x)
                patch_output = self.patch_transition(
                    patch_delta, freq_weight=freq_weight
                )
                final_features.append(patch_output)
            else:
                # ── Pure spatial patch transition ──
                patch_output = self.patch_transition(patch_delta, freq_weight=None)
                final_features.append(patch_output)

        final_feature = torch.cat(final_features, dim=1)
        logits = self.classification_head(final_feature)
        return logits
