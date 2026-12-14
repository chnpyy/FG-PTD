# FG-PTD: Synthetic Image Detection Using Local Layer Transitions and Frequency-Guided Layer Selection

## 📖 Introduction

This repository contains the official implementation of **FG-PTD**, which detects synthetic images by tracking changes at the same patch positions across adjacent CLIP layers.

![FG-PTD architecture](assets/framework.png)

## 🛠️ Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/chnpyy/FG-PTD.git
   cd FG-PTD
   ```

2. **Create a virtual environment**

   ```bash
   conda create -n fgptd python=3.9 -y
   conda activate fgptd
   ```

3. **Install dependencies**

   ```bash
   python -m pip install -r requirements.txt
   ```

## 🚀 Usage

### Data Preparation

Organize [ProGAN](https://github.com/PeterWang512/CNNDetection), [UFD](https://github.com/WisconsinAIVision/UniversalFakeDetect) and [GenImage](https://github.com/GenImage-Dataset/GenImage) as follows.

```text
datasets/ufd/train/progan/<category>/{0_real,1_fake}/
datasets/ufd/test/<domain>/{0_real,1_fake}/
datasets/genimage/test/<domain>/{nature,ai}/
```

### Training

Train FG-PTD on ProGAN.

```bash
python train.py --name fgptd --fix_backbone \
  --wang2020_data_path datasets/ufd --batch_size 64 --lr 5e-5 --niter 10 \
  --use_patch_transition --use_freq_select
```

### Evaluation

Evaluate the trained checkpoint on UFD.

```bash
python evaluate.py --dataset UFD --data-root datasets/ufd/test \
  --ckpt checkpoints/fgptd/model_epoch_10.pth --batch_size 64 \
  --use_patch_transition --use_freq_select
```

For GenImage, replace `--dataset UFD --data-root datasets/ufd/test` with `--dataset GenImage --data-root datasets/genimage/test`.

## 🙏 Acknowledgments

We thank the authors of [LTD](https://github.com/yywencs/LTD) and [CLIP](https://github.com/openai/CLIP) for sharing their code.
