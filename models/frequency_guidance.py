import torch
import torch.nn as nn
import torch.nn.functional as F

from .patch_transition import PatchTransitionEncoder

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


class FrequencyGuidance(nn.Module):
    """Produce a 16x16 patch-level frequency saliency map (original version).

    The module combines:
      - 1-level Haar DWT high-frequency energy (local spatial-frequency cues)
      - FFT phase-only reconstruction response (global structural cues)
    and maps them through a 1x1 conv + InstanceNorm + Sigmoid.
    """

    def __init__(self, freq_mode="dwt_fft", grid=16):
        super(FrequencyGuidance, self).__init__()

        valid_modes = ("dwt", "fft_phase", "dwt_fft")
        if freq_mode not in valid_modes:
            raise ValueError("freq_mode should be one of %s" % (valid_modes,))

        self.freq_mode = freq_mode
        self.grid = grid

        haar = torch.tensor(
            [
                [0.5, 0.5, 0.5, 0.5],
                [0.5, 0.5, -0.5, -0.5],
                [0.5, -0.5, 0.5, -0.5],
                [0.5, -0.5, -0.5, 0.5],
            ],
            dtype=torch.float32,
        ).view(4, 1, 2, 2)
        self.register_buffer("haar_filters", haar)

        self.register_buffer("clip_mean", CLIP_MEAN.clone())
        self.register_buffer("clip_std", CLIP_STD.clone())

        n_maps = 2 if freq_mode == "dwt_fft" else 1
        self.conv = nn.Conv2d(n_maps, 1, kernel_size=1)
        self.norm = nn.InstanceNorm2d(1, affine=True)

    def _dwt_energy(self, x):
        B, C, H, W = x.shape
        x = x.reshape(B * C, 1, H, W)
        y = F.conv2d(x, self.haar_filters, stride=2)
        y = y.reshape(B, C, 4, H // 2, W // 2)
        high = y[:, :, 1:]  # LH, HL, HH
        energy = high.pow(2).mean(dim=(1, 2)).sqrt().unsqueeze(1)
        return energy  # [B, 1, H/2, W/2]

    @staticmethod
    def _fft_phase_response(x):
        B, C, H, W = x.shape
        spec = torch.fft.rfft2(x)
        phase = torch.angle(spec)
        recon = torch.fft.irfft2(torch.exp(1j * phase), s=(H, W))
        resp = recon.abs().mean(dim=1, keepdim=True)
        return resp  # [B, 1, H, W]

    def forward(self, x):
        x_raw = (x * self.clip_std + self.clip_mean).clamp(0.0, 1.0)

        maps = []
        if self.freq_mode in ("dwt", "dwt_fft"):
            maps.append(self._dwt_energy(x_raw))
        if self.freq_mode in ("fft_phase", "dwt_fft"):
            maps.append(self._fft_phase_response(x_raw))

        target = 112
        maps = [
            F.interpolate(
                m, size=(target, target), mode="bilinear", align_corners=False
            )
            for m in maps
        ]
        f = torch.cat(maps, dim=1)

        w = torch.sigmoid(self.norm(self.conv(f)))
        w = F.interpolate(
            w, size=(self.grid, self.grid), mode="bilinear", align_corners=False
        )
        return w.flatten(2).transpose(1, 2)  # [B, grid*grid, 1]


class FrequencyContextEncoder(nn.Module):
    """Compress frequency cues (DWT high-freq energy + FFT phase) into a compact
    vector used to modulate the layer selector's logits.

    Unlike the original FrequencyGuidance (a per-patch saliency gate that
    multiplicatively scales the patch transition via a trainable `alpha`), this
    module only summarizes the image's frequency signature into a scale-invariant
    context vector, so it cannot drift the logit magnitude the way a
    multiplicative gate does.
    """

    def __init__(self, freq_mode="dwt_fft", grid=16, out_dim=128):
        super(FrequencyContextEncoder, self).__init__()

        valid_modes = ("dwt", "fft_phase", "dwt_fft")
        if freq_mode not in valid_modes:
            raise ValueError("freq_mode should be one of %s" % (valid_modes,))

        self.freq_mode = freq_mode
        self.grid = grid

        haar = torch.tensor(
            [
                [0.5, 0.5, 0.5, 0.5],
                [0.5, 0.5, -0.5, -0.5],
                [0.5, -0.5, 0.5, -0.5],
                [0.5, -0.5, -0.5, 0.5],
            ],
            dtype=torch.float32,
        ).view(4, 1, 2, 2)
        self.register_buffer("haar_filters", haar)
        self.register_buffer("clip_mean", CLIP_MEAN.clone())
        self.register_buffer("clip_std", CLIP_STD.clone())

        n_maps = 2 if freq_mode == "dwt_fft" else 1
        self.proj = nn.Sequential(
            nn.LayerNorm(n_maps * grid * grid),
            nn.Linear(n_maps * grid * grid, out_dim),
            nn.GELU(),
        )

    def _dwt_energy(self, x):
        B, C, H, W = x.shape
        x = x.reshape(B * C, 1, H, W)
        y = F.conv2d(x, self.haar_filters, stride=2)
        y = y.reshape(B, C, 4, H // 2, W // 2)
        high = y[:, :, 1:]  # LH, HL, HH
        energy = high.pow(2).mean(dim=(1, 2)).sqrt().unsqueeze(1)
        return energy  # [B, 1, H/2, W/2]

    def forward(self, x):
        x_raw = (x * self.clip_std + self.clip_mean).clamp(0.0, 1.0)

        maps = []
        if self.freq_mode in ("dwt", "dwt_fft"):
            maps.append(self._dwt_energy(x_raw))
        if self.freq_mode in ("fft_phase", "dwt_fft"):
            maps.append(FrequencyGuidance._fft_phase_response(x_raw))

        maps = [
            F.interpolate(
                m, size=(self.grid, self.grid), mode="bilinear", align_corners=False
            )
            for m in maps
        ]
        f = torch.cat(maps, dim=1)  # [B, n_maps, grid, grid]
        f = f.flatten(1)  # [B, n_maps*grid*grid]
        return self.proj(f)  # [B, out_dim]


class CrossLayerFreqTransition(nn.Module):
    """Cross-Layer Frequency Transition Discrepancy (frequency-domain LTD).

    Per-layer patch tokens -> 2D FFT over the spatial grid -> radial
    high-pass filter -> IFFT back to per-patch features -> adjacent-layer
    difference (freq_delta) -> PatchTransitionEncoder.

    This mirrors the spatial patch-transition branch, but operates on the
    high-frequency component of each layer's patch tokens, so the frequency
    stream has the same "LTD" semantics instead of being an external gate.

    Input:  selected_patch [B, T=select_k, N=256, D=1024]
    Output: freq_feature  [B, proj_dim]
    """

    def __init__(
        self,
        input_dim=1024,
        proj_dim=256,
        num_transitions=4,
        patch_pool="mean",
        topk_patch=64,
        highfreq_ratio=0.5,
    ):
        super(CrossLayerFreqTransition, self).__init__()
        if not 0.0 < highfreq_ratio <= 1.0:
            raise ValueError("highfreq_ratio should be in (0, 1]")

        self.highfreq_ratio = highfreq_ratio

        # Same encoder structure as the spatial patch branch, but with a
        # smaller projection dim to keep the added cost modest.
        self.encoder = PatchTransitionEncoder(
            input_dim=input_dim,
            proj_dim=proj_dim,
            num_transitions=num_transitions,
            patch_pool=patch_pool,
            topk_patch=topk_patch,
            freq_alpha=0.0,  # no additional gating inside this branch
        )

    def _highpass_mask(self, H, W, device):
        fu = torch.fft.fftfreq(H, device=device)
        fv = torch.fft.fftfreq(W, device=device)
        r = torch.sqrt(fu[:, None] ** 2 + fv[None, :] ** 2)  # [H, W]
        rmax = r.max()
        return (r >= self.highfreq_ratio * rmax).float()

    def forward(self, selected_patch):
        # selected_patch: [B, T=5, N=256, D=1024]
        B, T, N, D = selected_patch.shape
        H = W = int(round(N**0.5))
        if H * W != N:
            raise ValueError(f"N={N} is not a perfect square")

        # [B, T, N, D] -> [B, T, D, H, W]
        x = selected_patch.reshape(B, T, H, W, D).permute(0, 1, 4, 2, 3)

        # 2D FFT over the spatial grid, keep only high-frequency bins.
        spec = torch.fft.fft2(x, dim=(-2, -1))  # [B, T, D, H, W]
        mask = self._highpass_mask(H, W, spec.device)
        spec_hp = spec * mask

        # Back to per-patch high-frequency features (real after symmetric mask).
        x_hp = torch.fft.ifft2(spec_hp, dim=(-2, -1)).real
        x_hp = x_hp.permute(0, 1, 3, 4, 2).reshape(B, T, N, D)

        # Frequency-domain LTD: adjacent-layer difference.
        freq_delta = x_hp[:, 1:] - x_hp[:, :-1]  # [B, T-1, N, D]

        return self.encoder(freq_delta)  # [B, proj_dim]
