# FG-PTD

**Synthetic Image Detection Using Local Layer Transitions and Frequency-Guided Layer Selection**

FG-PTD measures changes at corresponding patch positions in adjacent layers of a frozen CLIP ViT-L/14. A frequency encoder selects a common five-layer window for the two CLS branches and the patch branch.

## Quick start

Use a fresh Python 3.9 environment and run commands from the repository root. The requirements pin PyTorch 2.1.1 and torchvision 0.16.1. For GPU runs, install matching CUDA builds of both packages.

```bash
python -m pip install -r requirements.txt
python -m tools.check_model
```

The shape check runs all three configurations on synthetic input. It requires the CLIP backbone but no detector checkpoint. The loader looks for `ViT-L-14.pt` in `~/.cache/clip` or the directory specified by `CLIP_CACHE` and downloads missing weights. To use a trusted local backbone instead, set `CLIP_WEIGHTS` to the file path. Detector checkpoints are separate files. This repository contains no images, weights or experiment outputs.

## Data layout

Supply your own data. The example paths are relative to the repository root.

```text
datasets/
  ufd/
    train/progan/<category>/{0_real,1_fake}/
    test/progan/<category>/{0_real,1_fake}/
    test/<other-domain>/{0_real,1_fake}/
  genimage/
    test/<domain>/{nature,ai}/
```

Training uses the ProGAN train split and validates on test/progan. The original loader restricts paths containing `AIGCDetect_data` to the chair and tvmonitor categories. Other training paths use all categories present. Check your split before training.

Evaluation treats each immediate subdirectory of `--data-root` as one domain. It accepts paired `0_real/1_fake`, `nature/ai` or `real/fake` directories and nested category folders with `0_real/1_fake`. Use a separate root per benchmark. For the 16-domain UFD mean, provide all 16 domains together, including the eight diffusion domains. Link the shared real images into each diffusion domain if needed. The dataset argument names the output and does not supply missing domains. Check the domain count before comparing scores.

## Train

```bash
python train.py --name fgptd --wang2020_data_path datasets/ufd --fix_backbone --batch_size 64 --lr 0.00005 --niter 10 --use_patch_transition --use_freq_select
```

Training writes checkpoints and TensorBoard logs to `checkpoints/<name>/`. For a CPU smoke test use `--gpu_ids -1 --num_threads 0 --batch_size 2 --niter 1`. Use a distinct name for each run.

| Configuration | Extra flags for both train.py and evaluate.py |
| --- | --- |
| LTD | None |
| Patch-LTD | `--use_patch_transition` |
| FG-PTD | `--use_patch_transition --use_freq_select` |

The separate `--use_freq_guidance` flag runs an earlier spatial gating experiment. Do not combine it with `--use_freq_select`.

## Evaluate

```bash
python evaluate.py --dataset UFD --data-root datasets/ufd/test --ckpt checkpoints/fgptd/model_epoch_10.pth --use_patch_transition --use_freq_select --result_folder results/ufd --batch_size 64
python evaluate.py --dataset GenImage --data-root datasets/genimage/test --ckpt checkpoints/fgptd/model_epoch_10.pth --use_patch_transition --use_freq_select --result_folder results/genimage --batch_size 64
```

Use `--gpu -1 --workers 0` for CPU evaluation. The evaluator applies a native-resolution center crop, reports accuracy at a threshold of 0.5 and computes average precision with synthetic images as the positive class. The last row averages domains equally. Only use trusted weights.

For the window intervention, reuse the full FG-PTD checkpoint and change the output folder for each run. Use `--selection_mode normal` for frequency conditioning, `--selection_mode off` for the global prior, or `--selection_mode fixed --fixed_window 2` for layers 14–18. The evaluator writes per-domain selection counts.

## Additional experiments

Prepare a common subset of 500 real and 500 synthetic images per GenImage domain, then evaluate on clean, JPEG, blur and down/up samples. The evaluation step requires CUDA. The expected folders are `adm_imagenet`, `biggan_imagenet`, `glide_imagenet`, `midjourney_imagenet`, `sdv4_imagenet`, `sdv5_imagenet`, `vqdm_imagenet` and `wukong_imagenet`, each with `nature` and `ai` subfolders.

```bash
python -m tools.robustness --prepare --data datasets/genimage/test
python -m tools.robustness --model fgptd --ckpt checkpoints/fgptd/model_epoch_10.pth --data datasets/genimage/test
```

Use `--model local_ltd` or `--model patch_ltd` with the corresponding checkpoint for the other runs. Reuse the same manifest. For per-image window statistics on a labeled UFD domain, choose a new output directory.

```bash
python -m tools.selection_distribution --data-root datasets/ufd/test/progan --domain progan --checkpoint checkpoints/fgptd/model_epoch_10.pth --output results/selection/progan
```

## Source layout and acknowledgments

- `models/` contains the detector, patch transitions, frequency modules and CLIP backbone.
- `data/` contains loaders, preprocessing and domain discovery.
- `training/` and `options/` contain the trainer, validation, checkpoint utilities and command-line options.
- `tools/` contains model checks, robustness evaluation and selector analysis.

The global branches follow Latent Transition Discrepancy (LTD) by Yang et al. The CLIP implementation is adapted from [OpenAI CLIP](https://github.com/openai/CLIP). Its [MIT license](models/clip/LICENSE) applies to that component.

