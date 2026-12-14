"""Evaluate just the frequency selector on a labeled domain, without CLIP weights."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from models.clip_models import LayerSelector
from models.frequency_guidance import CLIP_MEAN, CLIP_STD, FrequencyContextEncoder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--domain", required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(4)
    state = torch.load(
        str(args.checkpoint), map_location="cpu", weights_only=True, mmap=True
    )["model"]
    enc = FrequencyContextEncoder(out_dim=128).eval()
    sel = LayerSelector(9, 5, {}, False, freq_context_dim=128).eval()
    for module, prefix in [(enc, "freq_context_encoder."), (sel, "selector.")]:
        module.load_state_dict(
            {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)},
            strict=True,
        )
    transform = transforms.Compose(
        [
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                CLIP_MEAN.flatten().tolist(), CLIP_STD.flatten().tolist()
            ),
        ]
    )
    files = sorted(
        x
        for x in args.data_root.rglob("*")
        if x.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        and any(c in x.parts for c in ("0_real", "1_fake"))
    )
    if not files:
        raise ValueError("No labeled images found")
    args.output.mkdir(parents=True)
    counts = {str(label): [0] * sel.num_choices for label in (0, 1)}
    changed = 0
    prior = int(sel.logits.argmax())
    digest = hashlib.sha256()
    with (
        (args.output / "per_image.csv").open("w", newline="", encoding="utf-8") as f,
        torch.inference_mode(),
    ):
        w = csv.writer(f)
        w.writerow(
            [
                "domain",
                "path",
                "label",
                "window_index",
                "first_block_1based",
                "last_block_1based",
                "global_window_index",
                "offset_l2",
            ]
        )
        for start in range(0, len(files), 32):
            batch = files[start : start + 32]
            tensors = []
            for path in batch:
                with Image.open(path) as img:
                    tensors.append(transform(img.convert("RGB")))
            ctx = enc(torch.stack(tensors))
            offset = sel.freq_gate(ctx)
            _, probs = sel(torch.zeros(len(batch), 9, 1), ctx)
            assert torch.equal(probs.argmax(-1), (sel.logits + offset).argmax(-1))
            for path, choice, norm in zip(
                batch, probs.argmax(-1).tolist(), offset.norm(dim=-1).tolist()
            ):
                label = int("1_fake" in path.parts)
                counts[str(label)][choice] += 1
                changed += int(choice != prior)
                relative = path.relative_to(args.data_root).as_posix()
                digest.update((relative + "\n").encode())
                w.writerow(
                    [
                        args.domain,
                        relative,
                        label,
                        choice,
                        12 + choice,
                        16 + choice,
                        prior,
                        norm,
                    ]
                )
    result = dict(
        domain=args.domain,
        n=len(files),
        counts=counts,
        global_window_index=prior,
        changed_from_global=changed,
        changed_fraction=changed / len(files),
        checkpoint=str(args.checkpoint.resolve()),
        manifest_sha256=digest.hexdigest(),
        scope="clean; all locally available labeled images; no resize; not cross-generator evidence",
    )
    (args.output / "summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
