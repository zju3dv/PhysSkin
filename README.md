<p align="center">
  <a href="https://zju3dv.github.io/PhysSkin_plus/">
    <img src="assets/readme/physskin-logo.svg" alt="PhysSkin" width="360">
  </a>
</p>

<h3 align="center">
  PhysSkin: Real-Time and Generalizable Physics-Based Animation<br>
  via Self-Supervised Neural Skinning
</h3>

<p align="center">
  <a href="https://github.com/huahuo359">Yuanhang Lei</a>,
  <a href="https://github.com/LaBaFan">Baofei Liu</a>,
  <a href="https://github.com/Leo11-strive">Xingxuan Li</a>,
  <a href="https://academic.tao-cheng.cc/">Tao Cheng</a>,<br>
  <a href="https://github.com/wzxtsl">Zixuan Wang</a>,
  <a href="https://bomingzhao.github.io/">Boming Zhao</a>,
  <a href="https://shenyujun.github.io/">Yujun Shen</a>,
  <a href="https://siyuanhuang.com/">Siyuan Huang</a>,<br>
  <a href="https://csse.szu.edu.cn/staff/ruizhenhu/">Ruizhen Hu</a>,
  <a href="https://peterchencyc.com/">Peter Yichen Chen</a>,
  <a href="http://www.cad.zju.edu.cn/home/bao/">Hujun Bao</a>,
  <a href="https://zhpcui.github.io/">Zhaopeng Cui</a><sup>†</sup><br>
  <sub>PhysSkin++ authors · † Corresponding author</sub>
</p>

<p align="center"><b>PhysSkin · CVPR 2026 Highlight</b> &nbsp; | &nbsp; <b>PhysSkin++ · arXiv 2026</b> &nbsp; | &nbsp; <a href="https://github.com/zju3dv/NeuralCut"><b>NeuralCut · ICLR 2027</b></a></p>

<p align="center">
  <a href="https://arxiv.org/abs/2603.23194"><img src="https://img.shields.io/badge/PhysSkin-arXiv-B31B1B?style=flat-square" alt="PhysSkin paper on arXiv"></a>
  <a href="https://zju3dv.github.io/PhysSkin_plus/"><img src="https://img.shields.io/badge/Project-PhysSkin%2B%2B-2878C8?style=flat-square" alt="PhysSkin++ project page"></a>
  <a href="https://arxiv.org/abs/2610.26067"><img src="https://img.shields.io/badge/PhysSkin%2B%2B-arXiv-B31B1B?style=flat-square" alt="PhysSkin++ paper on arXiv"></a>
  <a href="https://huggingface.co/papers/2610.26067?image-viewer=B81F15613A4EABA144DFC55E0D95B4EA498EE910"><img src="https://img.shields.io/badge/Video-90s_Preview-7355D8?style=flat-square" alt="Watch the 90-second preview"></a>
  <a href="https://huggingface.co/papers/2610.26067"><img src="https://img.shields.io/badge/Hugging_Face-Paper-FFD21E?style=flat-square" alt="Hugging Face paper page"></a>
  <a href="https://huggingface.co/yuanhang123/PhysSkin/tree/main/checkpoints"><img src="https://img.shields.io/badge/Hugging_Face-Checkpoints-FFD21E?style=flat-square" alt="Download PhysSkin checkpoints on Hugging Face"></a>
</p>

<p align="center">
  <a href="#news">News</a> &nbsp; / &nbsp;
  <a href="#papers">Papers</a> &nbsp; / &nbsp;
  <a href="#overview">Overview</a> &nbsp; / &nbsp;
  <a href="#method">Method</a> &nbsp; / &nbsp;
  <a href="#installation">Installation</a> &nbsp; / &nbsp;
  <a href="#checkpoint">Checkpoints</a> &nbsp; / &nbsp;
  <a href="#inference">Inference</a> &nbsp; / &nbsp;
  <a href="#visualization">Visualization</a> &nbsp; / &nbsp;
  <a href="#citation">Citation</a>
</p>

<a name="news"></a>

## 📰 News

- **[2026-12-18]** PhysSkin checkpoints are now available on [🤗 Hugging Face](https://huggingface.co/yuanhang123/PhysSkin). [Download the weights](#checkpoint) for ShapeNet or RigNet without Git LFS.
- **[2026-12-18]** Try PhysSkin × NeDO in [PhysStudio’s online simulator](https://zju3dv.github.io/PhysStudio/simulator/index.html). Stretch a soft toy, drop it from different heights, or change the wind direction to see how the flowers bend.
- **[2026-12-17]** [NeuralCut](https://zju3dv.github.io/NeuralCut/) has been accepted to **[ICLR 2027](https://openreview.net/forum?id=45wFFQOeSK)**! 🎉 It builds on PhysSkin’s reduced-order simulation to model how soft objects deform and separate in real time as they are cut.
- **[2026-10-30]** PhysSkin is now featured in [PhysStudio](https://github.com/zju3dv/PhysStudio#physskin), our open-source world simulator for physics-based animation. 🌏
- **[2026-10-19]** [PhysSkin++](https://arxiv.org/abs/2610.26067) is now on arXiv, extending PhysSkin with interactive control, multi-object interaction, and rig-complementary animation.
- **[2026-08-24]** The PhysSkin code is now available!
- **[2026-04-09]** PhysSkin has been selected as a **CVPR 2026 Highlight**! 🎉

<p align="center"><b>From static 3D geometry to interactive, physics-based motion.</b></p>

<p align="center">
  <a href="https://huggingface.co/papers/2610.26067?image-viewer=B81F15613A4EABA144DFC55E0D95B4EA498EE910">
    <img src="assets/readme/preview.gif" alt="PhysSkin++ in action: interactive control, multi-object interaction, rig-complementary motion, and 3D Gaussian objects. Click to watch the full 90-second preview." width="960">
  </a>
  <br>
  <a href="https://huggingface.co/papers/2610.26067?image-viewer=B81F15613A4EABA144DFC55E0D95B4EA498EE910"><b>▶ Watch the 90-second preview</b></a>
  &nbsp; · &nbsp;
  <a href="https://zju3dv.github.io/PhysSkin_plus/">Explore all demos</a>
</p>

<a name="papers"></a>

## 📚 Papers

| Work | Publication | Links |
| :--- | :--- | :--- |
| **PhysSkin** | **CVPR 2026 · Highlight** | [arXiv](https://arxiv.org/abs/2603.23194) · [Project](https://zju3dv.github.io/PhysSkin/) |
| **PhysSkin++** | arXiv 2026 | [arXiv](https://arxiv.org/abs/2610.26067) · [Project](https://zju3dv.github.io/PhysSkin_plus/) · [Hugging Face](https://huggingface.co/papers/2610.26067) |

<details>
<summary>PhysSkin (CVPR 2026) authors</summary>

Yuanhang Lei, Tao Cheng, Xingxuan Li, Boming Zhao, Siyuan Huang, Ruizhen Hu, Peter Yichen Chen, Hujun Bao, and Zhaopeng Cui.

</details>

<a name="overview"></a>

## ✨ Overview

PhysSkin learns continuous neural skinning fields from static geometry to build compact deformation subspaces. Physics-informed self-supervision enables real-time reduced simulation across diverse shapes without per-object network training or simulation trajectories for supervision.

The framework supports animation across **meshes, point clouds, NeRFs, and 3D Gaussians**.

![PhysSkin++ overview: self-supervised neural skinning across 3D representations, with interactive control, multi-object interaction, and rig-complementary animation.](assets/readme/teaser.png)

<a name="method"></a>

## 🔬 Method

The framework combines a transformer-based shape encoder, a cross-attention field decoder, and physics-informed self-supervised objectives.

![PhysSkin method pipeline](https://raw.githubusercontent.com/huahuo359/open_access_assets/main/PhysSkin-CVPR2026/PhysSkin_pipeline.png)

<a name="installation"></a>

## 🛠️ Installation

For mesh inference, use Python 3.11 and install PyTorch for your device. The example below uses the CUDA 11.8 build. Use the CPU build of PyTorch on a machine without CUDA.

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-inference.txt
```

<a name="checkpoint"></a>

## 📦 Checkpoints

Download the **shared encoder** and **one PhysSkin model** from [🤗 Hugging Face](https://huggingface.co/yuanhang123/PhysSkin). Save both files in `checkpoints/` at the repository root. For the [mesh inference example](#inference), choose ShapeNet.

| Model | Download | Size |
| :--- | :--- | ---: |
| Shared encoder · Michelangelo ShapeVAE-256 | [shape_encoder.pt](https://huggingface.co/yuanhang123/PhysSkin/resolve/main/checkpoints/shape_encoder.pt?download=true) | 256 MB |
| ShapeNet · epoch 10 (default) | [physskin_shapenet_epoch10.pt](https://huggingface.co/yuanhang123/PhysSkin/resolve/main/checkpoints/physskin_shapenet_epoch10.pt?download=true) | 79 MB |
| RigNet · epoch 150 | [physskin_rignet_epoch150.pt](https://huggingface.co/yuanhang123/PhysSkin/resolve/main/checkpoints/physskin_rignet_epoch150.pt?download=true) | 76 MB |

If you prefer [Git LFS](https://git-lfs.com/), run these commands from the repository root to fetch the encoder and ShapeNet model.

```bash
git lfs install
git lfs pull --include="checkpoints/shape_encoder.pt,checkpoints/physskin_shapenet_epoch10.pt"
```

To fetch both models and the encoder, run `git lfs pull`. See [third-party notices](THIRD_PARTY_NOTICES.md) for the encoder source and license.

<a name="inference"></a>

## Mesh inference

Run this command on the included mesh, or replace the OBJ path with your own triangle mesh. The repository samples 8,192 surface points, estimates normals, computes shape tokens in memory, and predicts a field at every mesh vertex. No external encoder checkout, cached latents, or dataset preprocessing is required.

```bash
python -m physskin.infer data/examples/00000001/10559/models/model_normalized.obj \
    --model shapenet --output weights.npz
```

Use `--model rignet` for RigNet. The default device is CUDA when available and CPU otherwise. Use `--device cpu` to force CPU inference. Reduce `--chunk-size` from 4096 to lower peak memory. All chunks are normalized together.

`weights.npz` contains `vertices` in the input coordinate system, triangle indices in `faces`, and a float32 `weights` array of shape `(V, 17)`. Row `i` corresponds to `vertices[i]` in the saved mesh. Each of the first 16 columns is a signed field with unit L2 norm across vertices. The last is a constant rigid mode of value `1 / sqrt(V)`. These fields need no per-vertex softmax.

The same pipeline is available in Python.

```python
from physskin.infer import infer_mesh

result = infer_mesh("data/examples/00000001/10559/models/model_normalized.obj")
print(result["weights"].shape)
```

<a name="visualization"></a>

## 🎬 Visualization

Install `ipywidgets` and `k3d` in your Jupyter environment and open [physskin_vis.ipynb](physskin_vis.ipynb) from the repository root. Set `MODEL` and `MESH_PATH` in the first code cell. The optional `USE_CACHED_INTERIOR` setting reproduces the interior-point workflow on processed examples.

<a name="data"></a>

## 🗂️ Training data

Only training and the optional interior-point viewer use the following cached files.

```text
<dataset_root>/
└── 00000001/
    └── <model_id>/
        └── models/
            └── samples/
                ├── latents.npz
                └── internal_filled.npz
```

- `latents.npz` contains `latents`, a `float32` array of shape `(1, 256, 768)`.
- `internal_filled.npz` contains `points`, a `float32` array of shape `(N, 3)` in approximately `[-0.5, 0.5]`.

The loader rescales the points to approximately `[-1, 1]`. Data splits are provided in `data/splits`, and processed examples for visualization are included in `data/examples`.

<a name="training"></a>

## 🏋️ Training

After installing PyTorch, install the training dependencies, including PyTorch Lightning 1.6.4 and ConFIG.

```bash
python -m pip install "pip<24.1"
python -m pip install -r requirements.txt

DATASET_ROOT=/path/to/dataset \
GPU_IDS="0 1" \
bash scripts/train_physskin.sh
```

<a name="data-preprocessing"></a>

## 🧹 Data preprocessing

The training pipeline uses the same `checkpoints/shape_encoder.pt` by default. Set `ENCODER_CHECKPOINT` to use another compatible encoder export. For datasets that already have `norm_pc_normals.npz`, run `python data_process/encode_latents.py --dataset-root /path/to/dataset --category 00000001` to cache only the tokens.

```bash
pip install -r data_process/requirements.txt

DATASET_ROOT=/path/to/dataset \
SAMPLING_PYTHON=/path/to/python \
RAYTRACING_PYTHON=/path/to/python \
bash data_process/process_data.sh 00000001 0
```

<a name="acknowledgements"></a>

## 🙏 Acknowledgements

This project builds upon [Simplicits](https://github.com/NVIDIAGameWorks/kaolin/tree/master/kaolin/physics/simplicits), [Michelangelo](https://github.com/NeuralCarver/Michelangelo), and [ConFIG](https://github.com/tum-pbs/ConFIG). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details.

<a name="citation"></a>

## 📝 Citation

### 📄 PhysSkin (CVPR 2026)

```bibtex
@InProceedings{Lei_2026_CVPR,
    author    = {Lei, Yuanhang and Cheng, Tao and Li, Xingxuan and Zhao, Boming and Huang, Siyuan and Hu, Ruizhen and Chen, Peter Yichen and Bao, Hujun and Cui, Zhaopeng},
    title     = {PhysSkin: Real-Time and Generalizable Physics-Based Animation via Self-Supervised Neural Skinning},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2026},
    pages     = {32357-32366}
}
```

### 📄 PhysSkin++

```bibtex
@misc{lei2026physskingeneralizableselfsupervisedneural,
      title={PhysSkin++: Generalizable Self-Supervised Neural Skinning for Real-Time Interactive Physics-Based Animation},
      author={Yuanhang Lei and Baofei Liu and Xingxuan Li and Tao Cheng and Zixuan Wang and Boming Zhao and Yujun Shen and Siyuan Huang and Ruizhen Hu and Peter Yichen Chen and Hujun Bao and Zhaopeng Cui},
      year={2026},
      eprint={2610.26067},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2610.26067},
}
```
