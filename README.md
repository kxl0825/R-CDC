<div align="center">

# Beyond Residual Magnitude: Role-Constrained Cascaded Dictionary Competition for Deepfake Detection

![AAAI 2027](https://img.shields.io/badge/AAAI-2027-blue.svg)&nbsp;&nbsp;&nbsp;
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Hugging%20Face-yellow)](https://huggingface.co/kxl0825/R-CDC/tree/main)&nbsp;&nbsp;&nbsp;
[![BibTeX](https://img.shields.io/badge/%F0%9F%93%96-BibTeX-yellow)](#-citation)

</div>
<div align="center">
  <img src="Figure/overview.png" alt="R-CDC framework with a CLIP encoder, cascaded dictionaries, and selective evidence pooling" width="90%">
</div>

---

## 📢 News

- **2026-12-01** Our paper is accepted to **AAAI 2027**.
- **2026-12-17** Release code and pretrained checkpoint for **R-CDC**.

---

## ⚙️ Requirements

```bash
# create virtual environment
conda create -n rcdc python=3.12.7
conda activate rcdc

# install dependencies
pip install -r requirements.txt
```

Reference environment:

* `torch==2.6.0+cu118`
* `torchvision==0.21.0+cu118`
* `lightning==2.5.0`
* `transformers==4.50.0`
* `peft==0.14.0`

> For another CUDA version, select the corresponding PyTorch and torchvision builds in `requirements.txt`.

Training and evaluation both use a local copy of [OpenAI CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14). From the repository root, download the backbone and processor files:

```bash
huggingface-cli download openai/clip-vit-large-patch14 --include "*.json" "merges.txt" "model.safetensors" --local-dir weights/clip-vit-large-patch14
```

If the files are already available locally, set `pretrained_model_path` in `src/config/rcdc_default.yaml` to that directory.

---

## 📦 Checkpoints for R-CDC

| 📊 **Model** | 🪣 **Download** | 📄 **Local Path** |
|-------------|-----------------|-------------------|
| R-CDC | [Hugging Face](https://huggingface.co/kxl0825/R-CDC/blob/main/rcdc-best.ckpt) | `weights/rcdc-best.ckpt` |

Download `rcdc-best.ckpt` and place it at

```text
weights/rcdc-best.ckpt
```


---

## 📂 Datasets

Our evaluation follows [DeepfakeBench](https://github.com/SCLBD/DeepfakeBench). Cross-dataset evaluation uses CDFv2, DFD, DFDC, DFo, WDF, and [CDFv3](https://github.com/OUC-VAS/Celeb-DF-PP). Cross-manipulation evaluation uses [DF40](https://github.com/YZY-stack/DF40).

### Dataset Preparation

**1. Download datasets from the official sources.**

Download each benchmark from its official source and follow its license terms.

For paper-style evaluation, use the same preprocessed face crops, video splits, and frame sampling as the benchmark protocol. Organize each split as `DatasetName/source/video_id/frame.png` before converting it to H5. The loader treats source names containing `real` as authentic.

**2. Convert image folders to H5 format.**

```bash
python tools/data/folder_to_h5_dataset.py --image_root /path/to/frames --output_h5 data/h5/test.h5
```

Default H5 paths:

```yaml
trn_h5_path: data/h5/train.h5
val_h5_path: data/h5/val.h5
tst_h5_path: data/h5/test.h5
```

**3. Generate txt split files for each dataset.**

```bash
python tools/data/h5_to_split_txt.py --h5_path data/h5/test.h5 --output_dir data/splits/test --group_index 1
```

Expected structure:

```text
data/
├── h5/
│   ├── train.h5
│   ├── val.h5
│   └── test.h5
└── splits/
    ├── train/
    ├── val/
    └── test/
```

### Split File Format

Use separate txt files for real and fake samples. Each line must match an H5 key:

```text
DatasetName/fake/.../frame.png
DatasetName/real/.../frame.png
```

```text
CDFv2/Celeb-synthesis/id0_id16_0003/000.png
CDFv2/Celeb-synthesis/id0_id16_0003/017.png
CDFv2/Celeb-real/id0_0001/000.png
CDFv2/Celeb-real/id0_0001/009.png
```

Large H5 datasets are not included in this repository.

---

## 📊 Main Results

The following tables summarize the main results reported in our paper.
Please refer to the paper for full details.

<div align="center">
  <img src="Figure/result.png" alt="Table 1. Cross-dataset and cross-manipulation video-level AUROC results" width="90%">
</div>

---

## 🚀 Full Training

The training configuration is stored in:

```text
src/config/rcdc_default.yaml
```

Key options:

```yaml
backbone: CLIP_L_14
pretrained_model_path: weights/clip-vit-large-patch14
image_size: 224
feature_dim: 1024
num_id_atoms: 1024
num_art_atoms: 256
ista_steps: 8
top_k: 10
mini_batch_size: 32
max_epochs: 15
phase2_start_epoch: 5
sft_learning_rate: 0.0001
weight_decay: 0.0001
```

Set `pretrained_model_path` to your local CLIP ViT-L/14 directory. The training entry point is `tools/train/train_rcdc.py`. Use `fit` for training and `test` for evaluation.

```bash
# train
python tools/train/train_rcdc.py fit --config_path src/config/rcdc_default.yaml

# test
python tools/train/train_rcdc.py test weights/rcdc-best.ckpt --config_path src/config/rcdc_default.yaml
```

---

## 📊 Evaluation

Place the checkpoint at:

```text
weights/rcdc-best.ckpt
```

Testing is controlled by `tst_h5_path` and `tst_files` in `src/config/rcdc_default.yaml`. H5 filenames are user-defined, and each txt entry must match a key inside the corresponding H5 file.

### Test a Single Dataset

For example, to evaluate CDFv2, set the following test fields in the YAML:

```yaml
tst_h5_path: data/h5/CDFv2.h5
tst_files:
  CDFv2:
    - data/splits/test/CDFv2/Celeb-synthesis.txt
    - data/splits/test/CDFv2/Celeb-real.txt
    - data/splits/test/CDFv2/YouTube-real.txt
```

Clean layout:

```text
data/
├── h5/
│   └── CDFv2.h5
└── splits/
    └── test/
        └── CDFv2/
            ├── Celeb-synthesis.txt
            ├── Celeb-real.txt
            └── YouTube-real.txt
```

```bash
python tools/train/train_rcdc.py test weights/rcdc-best.ckpt --config_path src/config/rcdc_default.yaml --run_name Test_CDFv2
```

### Test Multiple Datasets Together

For multiple datasets, give each dataset its own H5 path and split folder in `src/config/rcdc_default.yaml`:

```yaml
tst_h5_path:
  CDFv2: data/h5/CDFv2.h5
  DFD: data/h5/DFD.h5
tst_files:
  CDFv2:
    - data/splits/test/CDFv2/Celeb-synthesis.txt
    - data/splits/test/CDFv2/Celeb-real.txt
    - data/splits/test/CDFv2/YouTube-real.txt
  DFD:
    - data/splits/test/DFD/fake.txt
    - data/splits/test/DFD/real.txt
```

```bash
python tools/train/train_rcdc.py test weights/rcdc-best.ckpt --config_path src/config/rcdc_default.yaml --run_name Test_Combined
```

This runs one combined evaluation over the listed datasets. For paper-style reporting, test each dataset separately.

Prediction CSV files and metrics are saved under `runs/rodc/<run_name>/`.

---

## 📜 Citation

If you use or extend our work, please cite:

```bibtex
@inproceedings{kang2027beyond,
  title={Beyond Residual Magnitude: Role-Constrained Cascaded Dictionary Competition for Deepfake Detection},
  author={Kang, Xiaolu and Wang, Zhongyuan and Cheng, Jikang and Huang, Baojin and Wu, Gang and Zhou, Baoping},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027},
  note={Accepted for publication}
}
```

---

## 🙏 Acknowledgements

* We thank [DiCoME](https://github.com/kxl0825/DiCoME) for its code organization and implementation references.
* We thank the benchmark authors for making their datasets available. [FaceForensics++](https://github.com/ondyari/FaceForensics) · [DF40](https://github.com/YZY-stack/DF40) · [CDFv3](https://github.com/OUC-VAS/Celeb-DF-PP)
