"""Evaluate FG-PTD, Patch-LTD or LTD on labeled domains."""

import argparse
import csv
import json
import os
import sys
import time
import types

import numpy as np
import torch
from sklearn.metrics import accuracy_score, average_precision_score
from tqdm import tqdm

# Add current dir to path
sys.path.insert(0, os.path.dirname(__file__))

import random

from data.domains import get_domains
from data.evaluation import RealFakeDataset_for_test
from models import get_model

SEED = 0


def set_seed():
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)


def validate(model, loader):
    """Local validate function - works on CPU and GPU."""

    device = next(model.parameters()).device
    model.eval()

    with torch.no_grad():
        y_true, y_pred = [], []
        print(f"Evaluating on {len(loader.dataset)} images ({len(loader)} batches)...")
        for img, label in tqdm(loader, desc="Inference", unit="batch"):
            in_tens = img.to(device, non_blocking=loader.pin_memory)
            output = model(in_tens)
            y_pred.extend(output.sigmoid().flatten().tolist())
            y_true.extend(label.flatten().tolist())

    y_true, y_pred = np.array(y_true), np.array(y_pred)

    # Get AP
    ap = average_precision_score(y_true, y_pred)

    # Acc based on 0.5
    r_acc = accuracy_score(y_true[y_true == 0], y_pred[y_true == 0] > 0.5)
    f_acc = accuracy_score(y_true[y_true == 1], y_pred[y_true == 1] > 0.5)
    acc = accuracy_score(y_true, y_pred > 0.5)

    return ap, r_acc, f_acc, acc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ckpt", type=str, required=True, help="Path to the pretrained checkpoint"
    )
    parser.add_argument(
        "--arch", type=str, default="CLIP:ViT-L/14", help="Model architecture"
    )
    parser.add_argument(
        "--select_k", type=int, default=5, help="Number of layers to select"
    )
    parser.add_argument(
        "--batch_size", type=int, default=256, help="Batch size for evaluation"
    )
    parser.add_argument(
        "--max_sample",
        type=int,
        default=None,
        help="Max samples per class (None = all)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="UFD",
        choices=["UFD", "GenImage", "Diffusion"],
        help="Dataset to evaluate on",
    )
    parser.add_argument("--data-root", required=True, help="Root of the test domains")
    parser.add_argument(
        "--result_folder", type=str, default="results/", help="Folder to save results"
    )
    parser.add_argument("--gpu", type=str, default="0", help="GPU ID (use -1 for CPU)")
    parser.add_argument(
        "--use_patch_transition",
        action="store_true",
        help="Enable patch-level transition branch (must match training)",
    )
    parser.add_argument(
        "--use_freq_guidance",
        action="store_true",
        help="Enable frequency-guided residual gating (must match training)",
    )
    parser.add_argument(
        "--freq_mode",
        type=str,
        default="dwt_fft",
        choices=["none", "dwt", "fft_phase", "dwt_fft"],
        help="Frequency sources for guidance (must match training)",
    )
    parser.add_argument(
        "--patch_pool",
        type=str,
        default="mean",
        choices=["mean", "topk"],
        help="Patch aggregation strategy (must match training)",
    )
    parser.add_argument(
        "--topk_patch",
        type=int,
        default=64,
        help="Number of patches kept by top-k pooling",
    )
    parser.add_argument(
        "--freq_alpha",
        type=float,
        default=0.5,
        help="Initial learnable residual-gating strength",
    )
    parser.add_argument(
        "--fusion_mode",
        type=str,
        default="gated",
        choices=["concat", "gated"],
        help="Fusion/guidance mode (must match training)",
    )
    parser.add_argument(
        "--detach_clip_features",
        action="store_true",
        help="Detach CLIP intermediate features before patch branch",
    )
    parser.add_argument(
        "--use_cross_layer_freq",
        action="store_true",
        help="Enable cross-layer frequency transition (enhanced dual-domain)",
    )
    parser.add_argument(
        "--freq_proj_dim",
        type=int,
        default=256,
        help="Projection dim for cross-layer frequency transition",
    )
    parser.add_argument(
        "--use_freq_select",
        action="store_true",
        help="Enable frequency-modulated layer selection (must match training)",
    )
    parser.add_argument(
        "--freq_context_dim",
        type=int,
        default=128,
        help="Dimension of frequency context vector (must match training)",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Random seed for evaluation"
    )
    parser.add_argument(
        "--jpeg_quality",
        type=int,
        default=None,
        help="JPEG quality for robustness evaluation (e.g. 70)",
    )
    parser.add_argument(
        "--gaussian_sigma",
        type=float,
        default=None,
        help="Gaussian blur sigma for robustness evaluation",
    )
    parser.add_argument(
        "--resize_scale",
        type=float,
        default=None,
        help="Resize scale for robustness evaluation",
    )
    parser.add_argument(
        "--noise_sigma",
        type=float,
        default=None,
        help="Gaussian noise sigma for robustness evaluation",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--selection_mode",
        choices=["normal", "off", "fixed"],
        default="normal",
        help="Same checkpoint: normal frequency, no frequency offset, or fixed window",
    )
    parser.add_argument(
        "--fixed_window",
        type=int,
        default=None,
        help="Zero-based window index 0..4; choose before inspecting test accuracy",
    )
    parser.add_argument("--cpu_threads", type=int, default=4)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    args = parser.parse_args()
    if args.selection_mode != "normal" and not args.use_freq_select:
        parser.error(
            "Counterfactual modes require --use_freq_select to load the full checkpoint"
        )
    if args.selection_mode == "fixed" and args.fixed_window is None:
        parser.error("fixed mode requires --fixed_window")
    if args.selection_mode != "fixed" and args.fixed_window is not None:
        parser.error("--fixed_window is only used in fixed mode")
    if args.workers < 0 or args.cpu_threads < 1 or args.prefetch_factor < 1:
        parser.error("Invalid worker/thread/prefetch settings")
    if args.noise_sigma is not None:
        parser.error("noise_sigma is not implemented by the current dataset")
    torch.set_num_threads(args.cpu_threads)

    global SEED
    SEED = args.seed

    dataset_paths = get_domains(args.data_root)
    # Set device
    if args.gpu == "-1":
        device = "cpu"
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; refusing silent CPU fallback")
        device = "cuda"
    print(f"Using device: {device}")

    # Create results folder
    os.makedirs(args.result_folder, exist_ok=True)

    # Load model
    print(f"Loading model: {args.arch}")
    model = get_model(
        args.arch,
        1,
        args.select_k,
        False,
        use_patch_transition=args.use_patch_transition,
        use_freq_guidance=args.use_freq_guidance,
        use_cross_layer_freq=args.use_cross_layer_freq,
        freq_mode=args.freq_mode,
        patch_pool=args.patch_pool,
        topk_patch=args.topk_patch,
        freq_alpha=args.freq_alpha,
        fusion_mode=args.fusion_mode,
        detach_clip_features=args.detach_clip_features,
        freq_proj_dim=args.freq_proj_dim,
        use_freq_select=args.use_freq_select,
        freq_context_dim=args.freq_context_dim,
    )

    print(f"Loading checkpoint: {args.ckpt}")
    state_dict = torch.load(args.ckpt, map_location="cpu", weights_only=True)["model"]
    model.load_state_dict(state_dict, strict=True)
    del state_dict
    print("Model loaded successfully!")
    model.eval()
    model.to(device)

    selection_counts = None
    if args.use_freq_select:
        selector = model.selector
        if (
            args.selection_mode == "fixed"
            and not 0 <= args.fixed_window < selector.num_choices
        ):
            parser.error("fixed_window is outside the candidate range")
        original_forward = selector.forward

        def counterfactual_forward(self, all_features, freq_context=None):
            if args.selection_mode == "off":
                return original_forward(all_features, None)
            probs = all_features.new_zeros((all_features.shape[0], self.num_choices))
            probs[:, args.fixed_window] = 1
            windows = torch.stack(
                [
                    all_features[:, i : i + self.select_k, :]
                    for i in range(self.num_choices)
                ],
                dim=1,
            )
            return (windows * probs[:, :, None, None]).sum(dim=1), probs

        if args.selection_mode != "normal":
            selector.forward = types.MethodType(counterfactual_forward, selector)
        selection_counts = torch.zeros(
            selector.num_choices, dtype=torch.long, device=device
        )

        def count_selection(module, inputs, output):
            selection_counts.add_(
                torch.bincount(output[1].argmax(-1), minlength=selector.num_choices)
            )

        selector.register_forward_hook(count_selection)
        print("Selection mode:", args.selection_mode, "fixed index:", args.fixed_window)
        print("Global-only window index:", selector.logits.argmax().item())
        with open(os.path.join(args.result_folder, "selection_config.json"), "w") as f:
            json.dump(
                dict(vars(args), global_logits=selector.logits.detach().cpu().tolist()),
                f,
                indent=2,
            )

    print(f"Evaluating on {len(dataset_paths)} dataset(s)...")
    if not dataset_paths:
        raise RuntimeError("Dataset configuration is empty")

    rows = []
    mean_acc, mean_ap = [], []

    for dataset_path in dataset_paths:
        started = time.perf_counter()
        set_seed()
        key = dataset_path["key"]
        if selection_counts is not None:
            selection_counts.zero_()
        print(f"\n{'=' * 60}")
        print(f"Evaluating: {key}")

        try:
            dataset = RealFakeDataset_for_test(
                dataset_path,
                args.max_sample,
                args.arch,
                jpeg_quality=args.jpeg_quality,
                gaussian_sigma=args.gaussian_sigma,
                resize_scale=args.resize_scale,
                noise_sigma=args.noise_sigma,
            )
        except Exception as e:
            raise RuntimeError(f"Dataset failed: {key}") from e

        if len(dataset) == 0 or set(dataset.labels_dict.values()) != {0, 1}:
            raise RuntimeError(f"{key}: dataset empty or missing a class")
        loader_kwargs = {}
        if args.workers:
            loader_kwargs["prefetch_factor"] = args.prefetch_factor

        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=(device == "cuda"),
            **loader_kwargs,
        )

        ap, r_acc0, f_acc0, acc0 = validate(model, loader)

        rows.append(
            [
                key,
                f"{round(acc0 * 100, 2)}/{round(ap * 100, 2)}",
                round(acc0 * 100, 2),
                round(ap * 100, 2),
            ]
        )
        mean_acc.append(acc0)
        mean_ap.append(ap)
        if selection_counts is not None:
            counts = selection_counts.cpu().tolist()
            with open(
                os.path.join(args.result_folder, f"selection_{key}.json"), "w"
            ) as f:
                json.dump(
                    {
                        "domain": key,
                        "mode": args.selection_mode,
                        "counts": counts,
                        "n_images": len(dataset),
                        "window_index_base": 0,
                    },
                    f,
                    indent=2,
                )
            print("  Window counts (indices 0..4):", counts)
        elapsed = time.perf_counter() - started
        print(f"  End-to-end: {elapsed:.1f}s, {len(dataset) / elapsed:.1f} images/s")

        print(
            f"  Acc@0.5: {acc0 * 100:.2f}% | AP: {ap * 100:.2f}% | "
            f"Real Acc: {r_acc0 * 100:.2f}% | Fake Acc: {f_acc0 * 100:.2f}%"
        )

    if mean_acc:
        rows.append(
            [
                "mean",
                f"{round(np.array(mean_acc).mean() * 100, 2)}/{round(np.array(mean_ap).mean() * 100, 2)}",
                round(np.array(mean_acc).mean() * 100, 2),
                round(np.array(mean_ap).mean() * 100, 2),
            ]
        )
        print(f"\n{'=' * 60}")
        print(f"Mean Accuracy: {np.array(mean_acc).mean() * 100:.2f}%")
        print(f"Mean AP: {np.array(mean_ap).mean() * 100:.2f}%")

    # Save results
    csv_path = os.path.join(args.result_folder, f"acc_and_ap_{args.dataset}.csv")
    with open(csv_path, "w", newline="") as f:
        csv_writer = csv.writer(f, delimiter=",")
        csv_writer.writerow(["Dataset", "Acc/AP", "Acc@0.5", "AP"])
        csv_writer.writerows(rows)
    print(f"\nResults saved to: {csv_path}")


if __name__ == "__main__":
    main()
