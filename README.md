# FAMNet
This repository contains the official PyTorch implementation of **FAMNet**, a framework for multi-modal vehicle re-identification (Re-ID).  
FAMNet leverages **foreground enhancement**, **common feature extraction**, and **adaptive modality weighting** to robustly learn discriminative and modality-invariant vehicle representations across RGB, NIR, and TIR modalities.

Paper: "FAMNet: Foreground-Aware Modality Reweighting Network for Multi-Modal Vehicle Re-Identification"[[pdf]]()

---

## 🔑 Key Features
- **Foreground Enhancement Module (FEM)**: Highlights vehicle regions using SAM-generated masks to suppress background noise.
- **Common Feature Extraction Module (CFEM)**: Extracts modality-invariant features via a view-aware contrastive loss.
- **Modality Weight Prediction Module (MWPM)**: Dynamically assigns fusion weights based on predicted modality quality.


## Pipeline
<div align=center>
<img src='docs/flowchart.jpg' width='800'>
</div>

## Directory layout

    .
    ├── config                  # hyperparameters settings
    │   └── ...                 
    ├── datasets                # data loader
    │   └── ...           
    ├── log                     # log and model weights             
    ├── loss                    # loss function code
    │   └── ...   
    ├── model                   # model
    │   └── ...  
    ├── processor               # training and testing procedures
    │   └── ...    
    ├── solver                  # optimization code
    │   └── ...   
    ├── tools                   # tools
    │   └── ...
    ├── utils                   # metrics code
    │   └── ...
    ├── train.py                # train code 
    ├── test.py                 # test code 
    ├── visual.py               # visualization code 
    ├── docs                    # docs for readme              
    └── README.md


## Pretrained Model
The pretrained (128x256) [model]() can be downloaded now.
Extraction code is ****.

## Get Started
1. `cd` to folder where you want to download this repo

2. Run `git clone https://github.com/shua1q1nanha1/FAMNet.git`

3. Install dependencies:
    - [pytorch>=0.4](https://pytorch.org/)
    - torchvision
    - cv2 (optional)
   
Before that, you need to create a new folder named `datasets` in the same directory of the project and download the corresponding datasets. The directory structure is as follows:
   
    .
    ├── datasets          
    │   └── RGBNT100
    │   └── MSVR310
    ├── FAMNet  
    │   ├── ...


## Train

```bash
python train.py
```

## Test

```bash
python test.py
```


## Results

### Comparison on RGBNT100

| Method            | Reference   | Backbone    | mAP   | Rank-1 | Rank-5 | Rank-10 |
|-------------------|-------------|-------------|-------|--------|--------|---------|
| PCB               | ECCV 2018   | CNN         | 57.2  | 83.5   | 85.6   | 87.9    |
| OSNet             | ICCV 2019   | CNN         | 75.0  | 95.6   | **97.0** | **97.4** |
| HRCN              | ICCV 2021   | CNN         | 67.1  | 91.8   | 93.1   | 93.8    |
| AGW               | TPAMI 2021  | CNN         | 73.1  | 92.7   | 94.3   | 94.9    |
| HAMNet            | AAAI 2020   | CNN         | 74.5  | 93.3   | 94.5   | 95.2    |
| PFNet             | AAAI 2021   | CNN         | 68.1  | 94.1   | 95.3   | 96.0    |
| GPFNet            | TITS 2023   | CNN         | 75.0  | 94.5   | 95.5   | 95.9    |
| LRMM              | ESWA 2025   | CNN         | 78.6  | 96.7   | -      | -       |
| TransReID         | ICCV 2021   | Transformer | 75.6  | 92.9   | 93.9   | 94.6    |
| GraFT             | ArXiv 2023  | Transformer | 76.6  | 94.3   | 95.3   | 96.0    |
| UniCat            | ArXiv 2023  | Transformer | 79.4  | 96.2   | -      | -       |
| TOP-ReID          | AAAI 2024   | Transformer | 81.2  | 96.4   | -      | -       |
| FACENet           | INFFUS 2025 | Transformer | 81.5  | **96.9** | -      | -       |
| **FAMNet (Ours)** | Ours        | CNN         | **83.4** | 96.2   | **97.0** | 97.3    |


### Comparison on MSVR310

| Method            | Reference   | Backbone    | mAP   | Rank-1 | Rank-5 | Rank-10 |
|-------------------|-------------|-------------|-------|--------|--------|---------|
| PCB               | ECCV 2018   | CNN         | 23.2  | 42.9   | 58.0   | 64.6    |
| OSNet             | ICCV 2019   | CNN         | 28.7  | 44.8   | 66.2   | 73.1    |
| HRCN              | ICCV 2021   | CNN         | 23.4  | 44.2   | 66.0   | 73.9    |
| AGW               | TPAMI 2021  | CNN         | 28.9  | 46.9   | 64.3   | 72.3    |
| HAMNet            | AAAI 2020   | CNN         | 27.1  | 42.3   | 61.6   | 69.5    |
| PFNet             | AAAI 2021   | CNN         | 23.5  | 37.4   | 57.0   | 67.3    |
| LRMM              | ESWA 2025   | CNN         | **36.7** | 49.7   | -      | -       |
| TransReID         | ICCV 2021   | Transformer | 26.9  | 43.5   | 62.4   | 70.7    |
| TOP-ReID          | AAAI 2024   | Transformer | 35.9  | 44.6   | -      | -       |
| FACENet           | INFFUS 2025 | Transformer | 36.2  | 54.1   | -      | -       |
| **FAMNet (Ours)** | Ours        | CNN         | 36.6  | **55.8** | **70.4** | **77.0** |





This project refers the code  [reid-strong-baseline](https://github.com/michuanhaohao/reid-strong-baseline). 


