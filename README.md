<div align="center">

<h1>See More from Less: Sample-Efficient Generative Feedback for Fine-Grained Visual Understanding</h1>

<p>
  <a href="https://arxiv.org/abs/2612.48067">
    <img src="https://img.shields.io/badge/arXiv-2612.48067-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv">
  </a>
  <a href="https://drive.google.com/drive/folders/1SUKiiiAhZXTjfDmN95x_88oOkuO3cYWf">
    <img src="https://img.shields.io/badge/Weights-Google%20Drive-4285F4?style=flat-square&logo=googledrive&logoColor=white" alt="Google Drive Weights">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="License">
  </a>
</p>

<p>
  <b>Jiaxuan Zhang</b><sup>1</sup>,
  <b>Qianqian Xu</b><sup>2,3,*</sup>,
  <b>Peisong Wen</b><sup>1</sup>,
  <b>Boyu Han</b><sup>1,2</sup>,
  <b>Siran Dai</b><sup>4,5</sup>,
  <b>Yang Liu</b><sup>1</sup>,
  <b>Qingming Huang</b><sup>1,2,*</sup>
</p>

<p>
  <sup>1</sup>School of Computer Science and Technology, University of Chinese Academy of Sciences<br>
  <sup>2</sup>State Key Laboratory of AI Safety, Institute of Computing Technology, Chinese Academy of Sciences<br>
  <sup>3</sup>Beijing Academy of Artificial Intelligence<br>
  <sup>4</sup>Institute of Information Engineering, Chinese Academy of Sciences<br>
  <sup>5</sup>School of Cyber Security, University of Chinese Academy of Sciences<br>
  <sub>* Corresponding authors</sub>
</p>

<img src="resources/pipeline.png" width="95%" alt="SGF Framework Overview">

</div>

---

## ✨ Updates

- **[2026-12]** Paper ([arXiv:2612.48067](https://arxiv.org/abs/2612.48067)), official code, and all six model checkpoints are released.

---

## 📁 Repository Structure

```text
SGF/
├── dataloader/        # CC3M WebDataset loading and preprocessing
├── evaluation/        # MMVP-VLM benchmark evaluation script
├── loss/              # Multi-scale reconstruction loss and margin regularization
├── model/
│   ├── infinity/      # Bundled Infinity-2B VAR teacher and BSQ-VAE
│   └── sgf/           # SGF wrapper, CLIP encoder, projector, and multi-scale utilities
├── resources/         # Paper overview figure
├── train_configs/     # Stage-1, Stage-2, and single-GPU Accelerate configs
├── train_scripts/     # Stage-1 and Stage-2 launch scripts
└── training/          # Training engine, schedules, checkpoints, and reproducibility
```

---

## 🔧 Prepare

### 1. Installation

Use **Python 3.11** with a CUDA-compatible PyTorch build:

```bash
git clone https://github.com/jiaxuanzhang1/SGF.git
cd SGF

conda create -n sgf python=3.11 -y
conda activate sgf

pip install -r requirements.txt
pip install flash-attn==2.7.2.post1 --no-build-isolation
```

### 2. Dataset

Download the [Conceptual Captions 3M (CC3M)](https://huggingface.co/datasets/pixparse/cc3m-wds) WebDataset shards (`cc3m-train-*.tar`) and organize them under `datasets/cc3m/`:

```text
datasets/
└── cc3m/
    ├── cc3m-train-0000.tar
    ├── cc3m-train-0001.tar
    └── ...
```

### 3. Pretrained Models

Download the frozen generative teacher **Infinity-2B** (`infinity_2b_reg.pth` and `infinity_vae_d32reg.pth`) from [FoundationVision/Infinity](https://huggingface.co/FoundationVision/Infinity), along with the base CLIP / MetaCLIP / SigLIP checkpoints:

| Backbone | Resolution | Hugging Face Model |
| :--- | :---: | :--- |
| OpenAI CLIP ViT-L/14 | 224 | [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14) |
| OpenAI CLIP ViT-L/14 | 336 | [openai/clip-vit-large-patch14-336](https://huggingface.co/openai/clip-vit-large-patch14-336) |
| MetaCLIP ViT-L/14 | 224 | [facebook/metaclip-l14-fullcc2.5b](https://huggingface.co/facebook/metaclip-l14-fullcc2.5b) |
| MetaCLIP ViT-H/14 | 224 | [facebook/metaclip-h14-fullcc2.5b](https://huggingface.co/facebook/metaclip-h14-fullcc2.5b) |
| SigLIP ViT-SO/14 | 224 | [google/siglip-so400m-patch14-224](https://huggingface.co/google/siglip-so400m-patch14-224) |
| SigLIP ViT-SO/14 | 384 | [google/siglip-so400m-patch14-384](https://huggingface.co/google/siglip-so400m-patch14-384) |

Example local layout:

```text
weights/
├── infinity_2b_reg.pth
├── infinity_vae_d32reg.pth
└── metaclip-l14-fullcc2.5b/
```

---

## ⭐ Released Weights

All six SGF-enhanced model weights are available on **[Google Drive](https://drive.google.com/drive/folders/1SUKiiiAhZXTjfDmN95x_88oOkuO3cYWf)**:

| CLIP Backbone | Resol. | MMVP-VLM (Original) | MMVP-VLM (SGF) | Checkpoint File |
| :--- | :---: | :---: | :---: | :--- |
| OpenAI ViT-L/14 | 224 | 19.2 | **33.3** | [`sgf_openai_vit_l_14_224.pt`](https://drive.google.com/drive/folders/1SUKiiiAhZXTjfDmN95x_88oOkuO3cYWf) |
| OpenAI ViT-L/14 | 336 | 20.0 | **31.9** | [`sgf_openai_vit_l_14_336.pt`](https://drive.google.com/drive/folders/1SUKiiiAhZXTjfDmN95x_88oOkuO3cYWf) |
| MetaCLIP ViT-L/14 | 224 | 23.7 | **34.8** | [`sgf_metaclip_vit_l_14_224.pt`](https://drive.google.com/drive/folders/1SUKiiiAhZXTjfDmN95x_88oOkuO3cYWf) |
| MetaCLIP ViT-H/14 | 224 | 25.2 | **37.8** | [`sgf_metaclip_vit_h_14_224.pt`](https://drive.google.com/drive/folders/1SUKiiiAhZXTjfDmN95x_88oOkuO3cYWf) |
| SigLIP ViT-SO/14 | 224 | 37.8 | **43.7** | [`sgf_siglip_so400m_14_224.pt`](https://drive.google.com/drive/folders/1SUKiiiAhZXTjfDmN95x_88oOkuO3cYWf) |
| SigLIP ViT-SO/14 | 384 | 37.0 | **43.0** | [`sgf_siglip_so400m_14_384.pt`](https://drive.google.com/drive/folders/1SUKiiiAhZXTjfDmN95x_88oOkuO3cYWf) |

### Quick Loading

Each `.pt` file is a clean PyTorch `state_dict` that loads directly into standard Hugging Face `CLIPModel` or `SiglipModel` without requiring `peft`:

```python
import torch
from transformers import CLIPModel, SiglipModel

# OpenAI CLIP / MetaCLIP -> CLIPModel; SigLIP -> SiglipModel
model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
state_dict = torch.load("sgf_openai_vit_l_14_224.pt", map_location="cpu", weights_only=True)
model.load_state_dict(state_dict, strict=True)
```

---

## 🖥️ Training

SGF uses a two-stage training pipeline on a single 24 GB GPU (e.g., RTX 4090):
- **Stage 1** trains the alignment projector with **Margin Regularization** and **Hierarchical Boosting** while keeping both CLIP and Infinity frozen (60K samples).
- **Stage 2** loads the Stage-1 projector checkpoint and refines the CLIP visual encoder via LoRA with **Hierarchical Boosting** (24K samples).

Set paths to your local pretrained weights and CC3M shards:

```bash
export SGF_CLIP_PATH=weights/metaclip-l14-fullcc2.5b
export SGF_INFINITY_PATH=weights/infinity_2b_reg.pth
export SGF_VAE_PATH=weights/infinity_vae_d32reg.pth
export SGF_DATA_ROOT=datasets/cc3m
```

### Stage 1: Projector Training

```bash
CUDA_VISIBLE_DEVICES=0 bash train_scripts/train_stage1.sh
```

### Stage 2: Visual Encoder Refinement

```bash
CUDA_VISIBLE_DEVICES=0 bash train_scripts/train_stage2.sh \
  --init-from-checkpoint output/metaclip_l_224/stage1/checkpoint-15000.pt
```

Use `--output-dir` for a custom run directory and `--set KEY=VALUE` to override configuration options.

---

## 📏 Evaluation

Download the [MMVP-VLM](https://huggingface.co/datasets/MMVP/MMVP_VLM) benchmark and evaluate any released checkpoint directly:

```bash
# OpenAI CLIP ViT-L/14@224
python evaluation/evaluate_mmvp.py \
  --benchmark_dir /path/to/MMVP_VLM \
  --vision_tower_name openai/clip-vit-large-patch14 \
  --model_family openai --image_size 224 \
  --checkpoint /path/to/sgf_openai_vit_l_14_224.pt

# OpenAI CLIP ViT-L/14@336
python evaluation/evaluate_mmvp.py \
  --benchmark_dir /path/to/MMVP_VLM \
  --vision_tower_name openai/clip-vit-large-patch14-336 \
  --model_family openai --image_size 336 \
  --checkpoint /path/to/sgf_openai_vit_l_14_336.pt

# MetaCLIP ViT-L/14@224
python evaluation/evaluate_mmvp.py \
  --benchmark_dir /path/to/MMVP_VLM \
  --vision_tower_name facebook/metaclip-l14-fullcc2.5b \
  --model_family metaclip --image_size 224 \
  --checkpoint /path/to/sgf_metaclip_vit_l_14_224.pt

# MetaCLIP ViT-H/14@224
python evaluation/evaluate_mmvp.py \
  --benchmark_dir /path/to/MMVP_VLM \
  --vision_tower_name facebook/metaclip-h14-fullcc2.5b \
  --model_family metaclip --image_size 224 \
  --checkpoint /path/to/sgf_metaclip_vit_h_14_224.pt

# SigLIP ViT-SO/14@224
python evaluation/evaluate_mmvp.py \
  --benchmark_dir /path/to/MMVP_VLM \
  --vision_tower_name google/siglip-so400m-patch14-224 \
  --model_family siglip --image_size 224 \
  --checkpoint /path/to/sgf_siglip_so400m_14_224.pt

# SigLIP ViT-SO/14@384
python evaluation/evaluate_mmvp.py \
  --benchmark_dir /path/to/MMVP_VLM \
  --vision_tower_name google/siglip-so400m-patch14-384 \
  --model_family siglip --image_size 384 \
  --checkpoint /path/to/sgf_siglip_so400m_14_384.pt
```

To evaluate a Stage-2 visual LoRA checkpoint, pass `--lora_checkpoint /path/to/lora-step-xxxx.pt` instead of `--checkpoint`.

---

## ✒️ Citation

If you find this work helpful, please consider citing our paper:

```bibtex
@article{zhang2026sgf,
  title={See More from Less: Sample-Efficient Generative Feedback for Fine-Grained Visual Understanding},
  author={Zhang, Jiaxuan and Xu, Qianqian and Wen, Peisong and Han, Boyu and Dai, Siran and Liu, Yang and Huang, Qingming},
  journal={arXiv preprint arXiv:2612.48067},
  year={2026}
}
```

---

## 💬 Contact

For questions or feedback, please open an issue or contact Jiaxuan Zhang at `zhangjiaxuan24@mails.ucas.edu.cn`.

---

## 📚 Acknowledgement

Our implementation builds upon [Infinity](https://github.com/FoundationVision/Infinity), [GenHancer](https://github.com/mashijie1028/GenHancer), [DCR](https://github.com/boyuh/DCR), and [MMVP-VLM](https://github.com/tsb0601/MMVP). We thank the authors for their open-source contributions.
