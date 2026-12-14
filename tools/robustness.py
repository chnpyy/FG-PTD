"""Matched GenImage subset, three unchanged models, four predefined conditions."""

import argparse
import csv
import hashlib
import io
import json
import os
import random
import sys
from pathlib import Path

DOMAINS = dict(
    ADM="adm_imagenet",
    BigGAN="biggan_imagenet",
    GLIDE="glide_imagenet",
    Midjourney="midjourney_imagenet",
    SDv14="sdv4_imagenet",
    SDv15="sdv5_imagenet",
    VQDM="vqdm_imagenet",
    Wukong="wukong_imagenet",
)
CONDITIONS = ("clean", "jpeg70", "blur1", "resize05")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(data, manifest, n, seed):
    rng = random.Random(seed)
    records = {}
    for domain, folder in DOMAINS.items():
        records[domain] = []
        for label, sub in [(0, "nature"), (1, "ai")]:
            files = sorted(
                p.relative_to(data).as_posix()
                for p in (data / folder / sub).rglob("*")
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
            )
            if len(files) < n:
                raise ValueError(f"{domain}/{sub}: only {len(files)} files, need {n}")
            records[domain] += [[p, label] for p in sorted(rng.sample(files, n))]
    payload = dict(seed=seed, per_class=n, domains=records)
    if manifest.exists():
        if json.loads(manifest.read_text()) != payload:
            raise ValueError(
                "Existing manifest differs; use a new experiment directory"
            )
    else:
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Manifest ready: {manifest}; {n * 16} images", flush=True)


def corrupt(img, condition):
    import numpy as np
    from PIL import Image
    from scipy.ndimage import gaussian_filter

    if condition == "jpeg70":
        with io.BytesIO() as buf:
            img.save(buf, format="JPEG", quality=70, subsampling=2)
            buf.seek(0)
            with Image.open(buf) as decoded:
                img = decoded.convert("RGB").copy()
    elif condition == "blur1":
        arr = np.asarray(img).astype(np.float32)
        arr = gaussian_filter(arr, sigma=(1.0, 1.0, 0.0), mode="reflect")
        img = Image.fromarray(np.clip(np.rint(arr), 0, 255).astype("uint8"))
    elif condition == "resize05":
        size = img.size
        small = tuple(max(1, int(v * 0.5)) for v in size)
        img = img.resize(small, Image.Resampling.LANCZOS).resize(
            size, Image.Resampling.LANCZOS
        )
    elif condition != "clean":
        raise ValueError(condition)
    return img


class Images:
    def __init__(self, records, root, condition):
        from torchvision import transforms

        self.records, self.root, self.condition = records, root, condition
        self.transform = transforms.Compose(
            [
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    [0.48145466, 0.4578275, 0.40821073],
                    [0.26862954, 0.26130258, 0.27577711],
                ),
            ]
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        from PIL import Image

        path, label = self.records[index]
        with Image.open(self.root / path) as source:
            img = source.convert("RGB")
        return self.transform(corrupt(img, self.condition)), label


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--data", type=Path, default=root / "datasets/genimage/test")
    p.add_argument(
        "--manifest",
        type=Path,
        default=root / "results/robustness_minimal/manifest.json",
    )
    p.add_argument("--output", type=Path, default=root / "results/robustness_minimal")
    p.add_argument("--per_class", type=int, default=500)
    p.add_argument("--seed", type=int, default=3001)
    p.add_argument("--model", choices=["local_ltd", "patch_ltd", "fgptd"])
    p.add_argument("--ckpt", type=Path)
    p.add_argument("--gpu", default="0")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.per_class < 1 or args.batch_size < 1 or args.workers < 0:
        p.error("Invalid sample, batch or worker count")
    if args.prepare:
        prepare(args.data, args.manifest, args.per_class, args.seed)
        return
    if not args.model or not args.ckpt:
        p.error("--model and --ckpt required unless --prepare")
    payload = json.loads(args.manifest.read_text())
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    repo = root
    sys.path.insert(0, str(repo))
    import numpy as np
    import PIL
    import scipy
    import torch
    import torchvision
    from sklearn.metrics import accuracy_score, average_precision_score
    from tqdm import tqdm

    import models
    from models import get_model

    if repo.resolve() not in Path(models.__file__).resolve().parents:
        raise RuntimeError("Wrong model source imported")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(4)

    def seed():
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    seed()
    clip_path = (
        Path(os.environ.get("CLIP_CACHE") or Path.home() / ".cache/clip")
        / "ViT-L-14.pt"
    )
    if os.environ.get("CLIP_WEIGHTS"):
        clip_path = Path(os.environ["CLIP_WEIGHTS"]).expanduser()
    ckpt = args.ckpt
    kwargs = dict(
        use_patch_transition=args.model in ("patch_ltd", "fgptd"),
        use_freq_select=args.model == "fgptd",
        freq_mode="dwt_fft",
        patch_pool="mean",
        fusion_mode="gated",
        freq_context_dim=128,
    )
    model = get_model("CLIP:ViT-L/14", 1, 5, False, **kwargs)
    out = args.output / args.model
    out.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        model=args.model,
        manifest_sha256=digest(args.manifest),
        runner_sha256=digest(Path(__file__)),
        checkpoint_sha256=digest(ckpt),
        clip_sha256=digest(clip_path),
        seed=args.seed,
        batch_size=args.batch_size,
        model_source_sha256=digest(repo / "models/clip_models.py"),
        model_kwargs=kwargs,
        data=str(args.data.resolve()),
        torch=torch.__version__,
        torchvision=torchvision.__version__,
        pillow=PIL.__version__,
        scipy=scipy.__version__,
        conditions=CONDITIONS,
        preprocessing="corrupt original RGB, CenterCrop224, CLIP normalization",
        threshold=0.5,
        autocast=False,
    )
    meta_path = out / "metadata.json"
    metadata = json.loads(json.dumps(metadata))
    if meta_path.exists() and json.loads(meta_path.read_text()) != metadata:
        raise RuntimeError(
            "Configuration differs from previous run; use a new output directory"
        )
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    state = torch.load(ckpt, map_location="cpu", weights_only=True)["model"]
    model.load_state_dict(state, strict=True)
    del state
    model.eval().cuda()
    for condition in CONDITIONS:
        rows = []
        for domain, records in payload["domains"].items():
            target = out / f"{condition}_{domain}.npz"
            if target.exists():
                with np.load(target) as saved:
                    y, s = saved["labels"], saved["scores"]
            else:
                seed()  # Identical stochastic-selector RNG initialization across conditions.
                ds = Images(records, args.data, condition)
                loader = torch.utils.data.DataLoader(
                    ds,
                    batch_size=args.batch_size,
                    num_workers=args.workers,
                    shuffle=False,
                    pin_memory=True,
                )
                labels, scores = [], []
                with torch.no_grad():
                    for images, lab in tqdm(
                        loader, desc=f"{args.model}/{condition}/{domain}"
                    ):
                        scores.extend(
                            model(images.cuda(non_blocking=True))
                            .sigmoid()
                            .flatten()
                            .cpu()
                            .tolist()
                        )
                        labels.extend(lab.tolist())
                y, s = np.asarray(labels), np.asarray(scores)
                temporary = target.with_suffix(".tmp.npz")
                np.savez_compressed(temporary, labels=y, scores=s)
                temporary.replace(target)
            if (
                y.tolist() != [item[1] for item in records]
                or len(s) != len(y)
                or not np.isfinite(s).all()
            ):
                raise RuntimeError(f"Invalid predictions: {target}")
            acc = accuracy_score(y, s > 0.5) * 100
            ap = average_precision_score(y, s) * 100
            rows.append([domain, len(y), acc, ap])
            print(f"{condition}/{domain}: ACC={acc:.4f}, AP={ap:.4f}", flush=True)
        with (out / f"{condition}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Domain", "N", "ACC", "AP"])
            writer.writerows(rows)
            writer.writerow(
                [
                    "mean",
                    sum(row[1] for row in rows),
                    np.mean([row[2] for row in rows]),
                    np.mean([row[3] for row in rows]),
                ]
            )
    (out / "SUCCESS").write_text("All four conditions completed\n")
    print(f"{args.model}: ALL COMPLETED", flush=True)


if __name__ == "__main__":
    main()
