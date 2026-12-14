"""Check the paper configurations with a cached or downloadable CLIP backbone."""

import torch

from models import get_model


def check_model(name, use_pt, use_fg, desc, use_clf=False, use_fs=False):
    print(f"\n{'=' * 60}")
    print(f"Testing: {desc}")
    print(
        f"  Config: arch={name}, patch_transition={use_pt}, freq_guidance={use_fg}, cross_layer_freq={use_clf}, freq_select={use_fs}"
    )

    model = get_model(
        name,
        num_classes=1,
        select_k=5,
        training=True,
        use_patch_transition=use_pt,
        use_freq_guidance=use_fg,
        use_cross_layer_freq=use_clf,
        use_freq_select=use_fs,
        freq_mode="dwt_fft",
        patch_pool="mean",
        topk_patch=64,
        freq_alpha=0.5,
        fusion_mode="gated",
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params: {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}")
    print(f"  Frozen ratio: {(1 - trainable_params / total_params) * 100:.1f}%")

    # Synthetic CLIP input.
    dummy_input = torch.randn(2, 3, 224, 224)

    model.eval()
    with torch.no_grad():
        output = model(dummy_input)

    print(f"  Input shape:  {dummy_input.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Output range: [{output.min().item():.4f}, {output.max().item():.4f}]")

    # Inspect intermediate tensors.
    cls_feat, last_cls, sel_probs = model.extract_cls_features()
    print(f"  CLS features shape: {cls_feat.shape}")
    print(f"  Selection probs max: {sel_probs.max().item():.4f}")

    if use_pt:
        patch_feat = model.extract_patch_features()
        print(f"  Patch features shape: {patch_feat.shape}")

        if use_clf:
            sel_feat, _, sel_probs = model.extract_cls_features()
            start = sel_probs.argmax(dim=-1)
            layer_idx = start[:, None] + torch.arange(model.selector.select_k)
            B, _, N, D = patch_feat.shape
            layer_idx = layer_idx[:, :, None, None].expand(
                B, model.selector.select_k, N, D
            )
            selected_patch = torch.gather(patch_feat, 1, layer_idx)
            freq_out = model.cross_layer_freq(selected_patch)
            print(f"  Cross-layer freq output shape: {freq_out.shape}")

        if use_fg and not use_clf:
            freq_weight = model.frequency_guidance(dummy_input)
            print(f"  Freq weight shape: {freq_weight.shape}")
            print(f"  Freq weight mean: {freq_weight.mean().item():.4f}")

        if use_fs:
            freq_ctx = model.freq_context_encoder(dummy_input)
            print(f"  Freq context shape: {freq_ctx.shape}")

    assert output.shape == (len(dummy_input), 1) and torch.isfinite(output).all()
    print(f"  [PASSED] {desc}")
    return True


if __name__ == "__main__":
    print("=" * 60)
    print("FG-PTD Model Architecture Validation")
    print("=" * 60)

    # Test 1: LTD baseline (no patch, no freq)
    check_model("CLIP:ViT-L/14", False, False, "LTD Baseline")

    # Test 2: LTD + Patch Transition (no freq)
    check_model("CLIP:ViT-L/14", True, False, "LTD + Patch Transition")

    check_model("CLIP:ViT-L/14", True, False, "FG-PTD", use_fs=True)
