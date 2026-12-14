"""Discover test domains without machine-specific dataset paths."""

from pathlib import Path


def get_domains(root):
    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Missing test directory: {root}")
    domains = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        for real, fake in (("nature", "ai"), ("0_real", "1_fake"), ("real", "fake")):
            if (folder / real).is_dir() and (folder / fake).is_dir():
                a, b, mode = folder / real, folder / fake, "genimage"
                break
        else:
            # UFD domains may contain multiple category/0_real and category/1_fake pairs.
            if not any(folder.rglob("0_real")) or not any(folder.rglob("1_fake")):
                raise ValueError(f"Unrecognized layout in {folder}. See README.md.")
            a, b, mode = folder, folder, "wang2020"
        domains.append(
            dict(
                key=folder.name,
                real_path=str(a),
                fake_path=str(b),
                data_mode=mode,
                is_resize=False,
            )
        )
    if not domains:
        raise ValueError(f"No test domains under {root}")
    return domains
