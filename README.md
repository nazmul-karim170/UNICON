<div align="center">

# UNICON: Combating Label Noise Through Uniform Selection and Contrastive Learning

**Nazmul Karim, Mamshad Nayeem Rizve, Nazanin Rahnavard, Ajmal Mian, Mubarak Shah**

[![CVPR 2022](https://img.shields.io/badge/CVPR-2022-1f6feb.svg)](https://openaccess.thecvf.com/content/CVPR2022/html/Karim_UniCon_Combating_Label_Noise_Through_Uniform_Selection_and_Contrastive_Learning_CVPR_2022_paper.html)
[![arXiv](https://img.shields.io/badge/arXiv-2203.14542-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2203.14542)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Paper (CVF)](https://openaccess.thecvf.com/content/CVPR2022/papers/Karim_UniCon_Combating_Label_Noise_Through_Uniform_Selection_and_Contrastive_Learning_CVPR_2022_paper.pdf) ·
[arXiv](https://arxiv.org/abs/2203.14542) ·
[Citation](#citation)

</div>

## TL;DR

Sample-selection methods for noisy labels keep the "small-loss" samples as clean and treat the rest as unlabeled. When some classes are harder than others, that selection becomes **class-imbalanced** and the selected set fills up with noisy labels. **UNICON** fixes this with two simple changes: (1) a **uniform, class-balanced selection** that scores every sample by the Jensen-Shannon divergence (JSD) between the two networks' averaged prediction and its given label and then keeps the same number of low-JSD samples from every class; and (2) **contrastive learning on the unlabeled (noisy) set** during Mix-up based semi-supervised training, so the networks learn good features without memorising wrong labels. UNICON reaches 90.8% on CIFAR-10 and 44.8% on CIFAR-100 under 90% symmetric noise, and is competitive on Tiny-ImageNet, Clothing1M and WebVision.

## Method

<p align="center">
  <img src="docs/assets/unicon_overview.svg" alt="UNICON overview: JSD-based uniform clean-sample selection followed by Mix-up SSL training with a contrastive loss" width="900">
</p>

Each epoch, the two networks score every training sample with the JSD between their averaged prediction and the given label. A filter rate *R* is estimated from the JSD distribution and the same number of samples (*NR / C*) is taken from each class as the clean (labeled) set; everything else becomes the unlabeled set. The networks are then trained in turn with Mix-up SSL plus a contrastive loss on the unlabeled set (Sec. 4 of the paper). The original framework figure from the paper is in [`Figure/Snip20220331_3.png`](Figure/Snip20220331_3.png).

## Results

All numbers below are copied from the paper (arXiv:2203.14542); see the paper for the baselines.

**CIFAR-10 / CIFAR-100, symmetric noise** (test accuracy %, Table 2)

| Dataset | 20% | 50% | 80% | 90% |
|---|---|---|---|---|
| CIFAR-10 | 96.0 | 95.6 | 93.9 | 90.8 |
| CIFAR-100 | 78.9 | 77.6 | 63.9 | 44.8 |

**CIFAR-10 / CIFAR-100, asymmetric noise** (test accuracy %, Table 3)

| Dataset | 10% | 30% | 40% |
|---|---|---|---|
| CIFAR-10 | 95.3 | 94.8 | 94.1 |
| CIFAR-100 | 78.2 | 75.6 | 74.8 |

**Tiny-ImageNet, symmetric noise** (test accuracy %, best / average of the last 10 epochs, Table 4)

| Noise | 0% | 20% | 50% |
|---|---|---|---|
| Best | 63.1 | 59.2 | 52.7 |
| Avg. | 62.7 | 58.4 | 52.4 |

**Real-world noise** (Tables 5 and 6)

| Dataset | Backbone | Metric | UNICON |
|---|---|---|---|
| Clothing1M | ResNet-50 | Test accuracy | 74.98 |
| WebVision (first 50 classes) | InceptionResNetV2 | Top-1 / Top-5 | 77.60 / 93.44 |
| ILSVRC12 val (same 50 classes) | InceptionResNetV2 | Top-1 / Top-5 | 75.29 / 93.72 |

## Installation

The repository ships an unpinned [`requirements.txt`](requirements.txt) (numpy, opencv-python, Pillow, tensorboardX, torch, torchnet, torchvision, tqdm). The training scripts also import `scikit-learn` (`Train_clothing1M.py`, `Train_webvision.py`, `dataloader_cifar.py`).

```bash
conda create -n unicon python=3.8
conda activate unicon
pip install -r requirements.txt
pip install scikit-learn
```

The code calls `DataLoader` iterators with `.next()`, which is not available in PyTorch 2.x, so install a PyTorch 1.x release (the saved checkpoints record PyTorch 1.4.0; the companion CNLL repository pins PyTorch 1.7.0 / torchvision 0.8.1). The environment was not re-built or re-tested for this README update.

## Data preparation

Synthetic-noise benchmarks:

1. [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) and [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) (python version)
2. [Tiny-ImageNet](https://cs231n.stanford.edu/tiny-imagenet-200.zip) ([Kaggle mirror](https://www.kaggle.com/datasets/nikhilshingadiya/tinyimagenet200))

Real-world-noise benchmarks:

1. [Clothing1M](https://github.com/Cysu/noisy_label) (contact tong.xiao.work[at]gmail[dot]com for the download link)
2. [WebVision 1.0](https://data.vision.ee.ethz.ch/cvl/webvision/dataset2017.html) (Google subset, first 50 classes) and the ILSVRC12 validation set

`Train_cifar.py` downloads CIFAR with torchvision into `--data_path`, but `dataloader_cifar.py` reads the raw pickle files from the fixed paths `./data/cifar10/` and `./data/cifar100/` (relative to where you launch the script). After the download, move the files so the layout is:

```text
data/
├── cifar10/     # data_batch_1 ... data_batch_5, test_batch
└── cifar100/    # train, test
```

The generated noisy labels are cached as `clean_<r>_<mode>.npz` in `--data_path`; delete that file to draw a new noise pattern. Tiny-ImageNet is read from `--data_path` (default `./data/tiny-imagenet-200`), Clothing1M from `./data/Clothing1M_org` and WebVision from `./data/webvision/`. Checkpoints and logs are written under `./checkpoint/`.

## Reproducing the paper

The commands below are the ones provided with the code. They were not re-run for this README update.

| Paper table | Setting | Command |
|---|---|---|
| Table 2 | CIFAR-10, 50% symmetric | `python Train_cifar.py --dataset cifar10 --num_class 10 --data_path ./data/cifar10 --noise_mode 'sym' --r 0.5` |
| Table 2 | CIFAR-100, 90% symmetric | `python Train_cifar.py --dataset cifar100 --num_class 100 --data_path ./data/cifar100 --noise_mode 'sym' --r 0.9` |
| Table 3 | CIFAR-10/100, asymmetric | same script with `--noise_mode 'asym' --r {0.1,0.3,0.4}` |
| Table 4 | Tiny-ImageNet, 50% symmetric | `python Train_TinyImageNet.py --ratio 0.5` |
| Table 5 | Clothing1M | `python Train_clothing1M.py --batch_size 32 --num_epochs 200` |
| Table 6 | WebVision / ILSVRC12 | `python Train_webvision.py` |

Change `--r` (CIFAR) or `--ratio` (Tiny-ImageNet) for the other noise rates. The test accuracy is printed and logged every epoch to `checkpoint/<dataset>_<mode>_<r>/`. The code defaults are not identical to the paper's hyper-parameter table (Table 10): for example `--d_u` defaults to 0.7 and the CIFAR script uses a cosine learning-rate schedule.

## Pretrained checkpoints

No trained checkpoints have been released for this repository.

## Repository structure

```text
UNICON/
├── Train_cifar.py            # CIFAR-10 / CIFAR-100 training
├── Train_TinyImageNet.py     # Tiny-ImageNet training
├── Train_clothing1M.py       # Clothing1M training
├── Train_webvision.py        # WebVision training (ILSVRC12 evaluation)
├── dataloader_*.py           # datasets, noise injection, uniform selection
├── Asymmetric_Noise.py       # CIFAR-100 asymmetric noise
├── tiny_pairflip_noise.py    # Tiny-ImageNet noise helpers
├── PreResNet_*.py            # PreAct ResNet-18 backbones with projection head
├── InceptionResNetV2.py      # WebVision backbone
├── Contrastive_loss.py       # SupCon / SimCLR loss
├── autoaugment.py            # AutoAugment policies
├── Figure/                   # paper figures
└── docs/assets/              # README diagram
```

## Known issues

These were found by reading the code; they are documented here but the code itself has not been modified.

- `Train_clothing1M.py:20` imports `PreResNet_source`, which is not in the repository (the Clothing1M backbone file is `PreResNet_clothing1M.py`).
- `Train_cifar.py:405,416`, `Train_TinyImageNet.py:371,381` and `Train_webvision.py:343,353` use `arg.tau` instead of `args.tau`. The line only runs when the mean JSD exceeds `--d_u`, which then raises `NameError`. `Train_webvision.py` also does not define a `--tau` argument.
- `Train_cifar.py:92,95` (and the same pattern in the other training scripts) call `iterator.next()`, which fails on PyTorch 2.x.
- `dataloader_cifar.py:119`: the `pair_flip` noise mode refers to `self.pair_flipping`, which is never defined.
- `--resume` and `--pretrained` are declared with `type=bool`, so any value given on the command line (including `False`) is read as `True`.

## Citation

```bibtex
@InProceedings{Karim_2022_CVPR,
    author    = {Karim, Nazmul and Rizve, Mamshad Nayeem and Rahnavard, Nazanin and Mian, Ajmal and Shah, Mubarak},
    title     = {UniCon: Combating Label Noise Through Uniform Selection and Contrastive Learning},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2022},
    pages     = {9676-9686}
}
```

## Acknowledgements

The training pipeline follows [DivideMix](https://github.com/LiJunnan1992/DivideMix). The contrastive loss is adapted from [Supervised Contrastive Learning](https://github.com/HobbitLong/SupContrast), and the augmentation policies follow [AutoAugment](https://arxiv.org/abs/1805.09501).

## License

Released under the [MIT License](LICENSE).

Questions: nazmul.karim170@gmail.com
