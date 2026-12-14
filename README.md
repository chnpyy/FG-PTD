# FG-PTD

**Synthetic Image Detection Using Local Layer Transitions and Frequency-Guided Layer Selection**

[Results](#results) · [Quick start](#quick-start) · [Data](#data) · [Training](#training) · [Evaluation](#evaluation) · [Ablations and robustness](#ablations-and-robustness)

How does a patch change as an image passes through a vision transformer? FG-PTD tracks each patch at the same grid position across adjacent layers of a frozen CLIP ViT-L/14. It projects each difference before spatial averaging so that opposing updates are less likely to cancel.

Wavelet energy and Fourier phase guide the choice of five consecutive layers. Three branches read the same window and combine the CLS states, CLS differences and patch differences to classify the image.

[![FG-PTD architecture showing the frozen CLIP encoder, frequency-guided window selection and three detector branches](assets/framework.png)](assets/framework.png)

*Figure 1. The detector combines local and global changes over the same layer pairs. Select the figure to view it at full resolution.*

## Results

All three detectors were trained on ProGAN images and their real counterparts. The table reports the epoch-10 results from Table 6 of the manuscript. LTD is our locally trained baseline.

| Detector | UFD ACC (%) | UFD AP (%) | GenImage ACC (%) | GenImage AP (%) |
|:--|--:|--:|--:|--:|
| LTD (retrained) | 92.75 | 99.41 | 83.71 | 96.11 |
| Patch-LTD | 94.93 | 99.40 | 88.25 | 96.07 |
| **FG-PTD** | **95.52** | **99.48** | **89.88** | **96.30** |

The patch branch accounts for most of the accuracy gain. Frequency-guided selection adds **0.59 percentage points on UFD** and **1.63 points on GenImage** over Patch-LTD. Its effects vary under image degradation, as shown in [the robustness experiment](#genimage-robustness).

**Availability.** This repository provides training and evaluation code. The datasets and trained detector checkpoints are not bundled. The model check below needs only the CLIP backbone. To evaluate a detector, first train it or supply a compatible checkpoint.

## Quick start

Run these commands from the repository root in a fresh Python 3.9 environment. The [requirements](requirements.txt) specify PyTorch 2.1.1 and torchvision 0.16.1. For GPU training, install matching CUDA builds of both packages.

```bash
python -m pip install -r requirements.txt
python -m tools.check_model
```

The check runs LTD, Patch-LTD and FG-PTD on synthetic input. Each should print `[PASSED]` and return one logit per image. This checks the model structure without training or measuring detection accuracy.

| Weight file | How to supply it |
|:--|:--|
| CLIP ViT-L/14 backbone | The loader downloads `ViT-L-14.pt` to `~/.cache/clip` on first use. Set `CLIP_CACHE` to change the cache directory or `CLIP_WEIGHTS` to point to a trusted local file. |
| Trained detector | Pass the checkpoint produced by [training](#training) to `evaluate.py --ckpt`. Match the model flags to the checkpoint. |

## Data

Obtain the images from the [CNNDetection](https://github.com/PeterWang512/CNNDetection), [UniversalFakeDetect](https://github.com/WisconsinAIVision/UniversalFakeDetect) and [GenImage](https://github.com/GenImage-Dataset/GenImage) projects. Organize them as shown below. Braces indicate separate directories.

```text
datasets/
├── ufd/
│   ├── train/progan/<category>/{0_real,1_fake}/
│   └── test/
│       ├── progan/<category>/{0_real,1_fake}/
│       └── <other-domain>/{0_real,1_fake}/
└── genimage/
    └── test/<domain>/{nature,ai}/
```

The [training loader](data/datasets.py) uses `train/progan` for training and `test/progan` for validation. **Check the category list before training.** Paths containing `AIGCDetect_data` trigger a legacy filter for `chair` and `tvmonitor`. Other paths use all available categories.

The [evaluation loader](data/domains.py) treats each immediate subdirectory of `--data-root` as one domain. It also accepts `real/fake` pairs and category folders containing `0_real/1_fake`. The `--dataset` argument labels the output. The directory contents determine which domains are evaluated.

<details>
<summary>Check the evaluation splits against the manuscript</summary>

- **UFD** covers 16 domains and 78,003 image evaluations. The first eight domains include ProGAN, the training source. Each of the eight diffusion domains contains 2,000 evaluations and reuses the same real images. Make these real images available in each diffusion domain.
- **GenImage** covers eight domains and 100,000 images. SDv1.5 has 8,000 images per class. Each of the other seven domains has 6,000 per class. Use the ProGAN-trained checkpoint without retraining.
- The robustness script expects the folder names `adm_imagenet`, `biggan_imagenet`, `glide_imagenet`, `midjourney_imagenet`, `sdv4_imagenet`, `sdv5_imagenet`, `vqdm_imagenet` and `wukong_imagenet`. Each contains `nature` and `ai`.

</details>

## Training

The multi-line commands below use Bash. In PowerShell, join the lines and remove the trailing backslashes, or use a backtick for line continuation.

```bash
python train.py --name fgptd \
  --wang2020_data_path datasets/ufd --fix_backbone \
  --batch_size 64 --lr 0.00005 --niter 10 \
  --use_patch_transition --use_freq_select
```

The trainer writes checkpoints and TensorBoard logs to `checkpoints/<name>/`. The evaluation examples use `checkpoints/fgptd/model_epoch_10.pth`. For a short CPU test, replace the batch size and epoch count with `--batch_size 2 --niter 1`, add `--gpu_ids -1 --num_threads 0` and use a different run name.

### 

## Evaluation

Run the two benchmarks with the same checkpoint. For CPU evaluation, add `--gpu -1 --workers 0` and reduce the batch size as needed.

**UFD**

```bash
python evaluate.py --dataset UFD --data-root datasets/ufd/test \
  --ckpt checkpoints/fgptd/model_epoch_10.pth \
  --use_patch_transition --use_freq_select \
  --batch_size 64 --result_folder results/ufd
```

**GenImage**

```bash
python evaluate.py --dataset GenImage --data-root datasets/genimage/test \
  --ckpt checkpoints/fgptd/model_epoch_10.pth \
  --use_patch_transition --use_freq_select \
  --batch_size 64 --result_folder results/genimage
```

Read the per-domain scores and the unweighted mean in `results/ufd/acc_and_ap_UFD.csv` and `results/genimage/acc_and_ap_GenImage.csv`. Verify that the files contain 16 and 8 domain rows, respectively, before the mean row.

The evaluator takes a 224 × 224 center crop at native resolution and applies CLIP normalization. Accuracy (ACC) uses a synthetic probability strictly above 0.5. Average precision (AP) treats synthetic images as positives.

## Ablations and robustness

### Layer selection on UFD

For Table 8, keep the FG-PTD checkpoint fixed. Append one option below to the UFD command and give each run a separate `--result_folder`.

| Inference rule | Options | ACC (%) | AP (%) |
|:--|:--|--:|--:|
| Frequency-conditioned | `--selection_mode normal` | 95.52 | 99.48 |
| Learned prior only | `--selection_mode off` | 94.93 | 99.40 |
| Fixed layers 14–18 | `--selection_mode fixed --fixed_window 2` | 95.53 | 99.48 |

The selector chose layers 14–18 in 99.84% of UFD evaluations. Fixing this window at inference preserved accuracy to within 0.01 percentage points. The prior-only run uses the full model's weights, whereas Patch-LTD is trained separately.

<details>
<summary>Inspect per-image selections without loading the CLIP backbone</summary>

The evaluator saves counts in `selection_<domain>.json`. For per-image selections on a domain with `0_real` and `1_fake` folders, choose an output directory that does not already exist.

```bash
python -m tools.selection_distribution \
  --data-root datasets/ufd/test/progan --domain progan \
  --checkpoint checkpoints/fgptd/model_epoch_10.pth \
  --output results/selection/progan
```

</details>

### GenImage robustness

Table 7 uses the same 8,000 images for every condition. Each cell reports **ACC / AP (%)**. FG-PTD achieved the highest accuracy under Gaussian blur. Patch-LTD performed better under JPEG compression.

| Condition | LTD (retrained) | Patch-LTD | FG-PTD |
|:--|--:|--:|--:|
| Clean subset | 83.78 / 95.76 | 91.13 / 96.54 | 89.68 / 96.23 |
| JPEG quality 70 | 50.64 / 68.66 | 59.46 / 75.22 | 52.34 / 69.24 |
| Gaussian blur (σ = 1 px) | 71.44 / 79.30 | 68.78 / 82.12 | 72.49 / 81.61 |
| Downsample to 50% and restore | 72.19 / 81.77 | 77.06 / 84.62 | 75.06 / 85.64 |

Prepare one manifest with 500 real and 500 synthetic images per domain. Reuse it for all three detectors. The second command requires CUDA.

```bash
python -m tools.robustness --prepare \
  --data datasets/genimage/test --per_class 500 --seed 3001
python -m tools.robustness --model fgptd \
  --ckpt checkpoints/fgptd/model_epoch_10.pth \
  --data datasets/genimage/test
```

For the baselines, replace `fgptd` in both the model name and checkpoint path with `local_ltd` or `patch_ltd`. The default output directory is `results/robustness_minimal/`.

## Code and acknowledgments

- [Detector and selector](models/clip_models.py) · [Patch transitions](models/patch_transition.py) · [Frequency encoder](models/frequency_guidance.py)
- [Training](train.py) · [Evaluation](evaluate.py) · [Robustness](tools/robustness.py) · [Window statistics](tools/selection_distribution.py)

The two global branches follow [Latent Transition Discrepancy (LTD)](https://github.com/yywencs/LTD) by Yang et al. The backbone implementation adapts [OpenAI CLIP](https://github.com/openai/CLIP). The [CLIP MIT license](models/clip/LICENSE) applies to that component.
