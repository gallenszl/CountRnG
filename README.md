<div align="center">

<h1>CountRnG: Make Every Training Sample Count in Unified 3D Reconstruction</h1>

<p>
  <a href="https://scholar.google.com/citations?user=pfzhh0IAAAAJ"><b>Zhelun Shen</b></a> &nbsp;&middot;&nbsp;
  <a href="https://scholar.google.com/citations?user=OefyYf0AAAAJ"><b>Junpeng Jing</b></a> &nbsp;&middot;&nbsp;
  <a href="https://scholar.google.com/citations?user=suaDwBQAAAAJ"><b>Shangchen Zhou</b></a> &nbsp;&middot;&nbsp;
  <a href="https://scholar.google.com/citations?user=Z_UoQFsAAAAJ"><b>Jiankang Deng</b></a>
</p>

<p>MVP Lab &amp; Imperial College London</p>

<p>
  <a href="https://countrng.github.io/"><img src="https://img.shields.io/badge/Project_Page-green" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.24299"><img src="https://img.shields.io/badge/arXiv-2612.24299-b31b1b" alt="arXiv"></a>
  <a href="https://huggingface.co/gallenszl/CountRnG"><img src="https://img.shields.io/badge/Model-CountRnG--256-blue" alt="Model"></a>
</p>

<img src="assets/teaser.jpg" width="100%" alt="CountRnG: unposed input images, novel views with depth, 3D reconstruction, and comparison with other methods">

</div>

<br>

**Feed-forward 3D reconstruction from unposed images.** Given any number of unposed input views, CountRnG renders
appearance and depth at arbitrary camera poses and fuses them into a 3D reconstruction (top left). It achieves
state-of-the-art results across multiple tasks (top right). Bottom: reconstruction results comparison on diverse
objects.

## Updates

- [Dec 2026] The paper is available on [arXiv](https://arxiv.org/abs/2612.24299).
- [Dec 2026] We have released the two models, the inference code and the visualization code.

### To Do

- [ ] Release all training logs and fitting code for the **Equivalent-Sample Law**.
- [ ] Release the training code for **CountRnG**.

## Pretrained models

| Model | Resolution | Checkpoint | Date | Note |
| :--- | :---: | :---: | :---: | :--- |
| `CountRnG-256` | 256 | [`countrng_256.safetensors`](https://huggingface.co/gallenszl/CountRnG/resolve/main/countrng_256.safetensors) | <sub>Dec 2026</sub> | <sub>Reproduces the reported GSO metrics.</sub> |
| `CountRnG-256-real` | 256 | [`countrng_256_real.safetensors`](https://huggingface.co/gallenszl/CountRnG/resolve/main/countrng_256_real.safetensors) | <sub>Dec 2026</sub> | <sub>For in-the-wild real data.</sub> |

Both checkpoints are on [Hugging Face](https://huggingface.co/gallenszl/CountRnG). Each is a single 6.3 GB file and is all
the model needs at inference.

## Quick Start for In-the-Wild Data

First, clone this repository and install the dependencies
([docs/INSTALL.md](docs/INSTALL.md) has the details):

```bash
git clone https://github.com/gallenszl/CountRnG.git
cd CountRnG
conda create -n countrng python=3.10 -y
conda activate countrng
pip install -r requirements.txt
```

Now, take four photos of an object from different sides with your phone, with the object in the centre of every photo
(each photo is cut to its centred square), put them in a folder named after the object (here `my_object`), and run
`CountRnG-256-real`, our model for in-the-wild real data:

```bash
WEIGHTS=path/to/countrng_256_real.safetensors PHOTOS=path/to/my_object OUT=outputs/my_object \
bash tools/recon3d/run_photos.sh
```

The result is a point cloud, `outputs/my_object/obj/my_object/cloud.ply`, and next to it `viewer.html`: open it in a
browser to drag the point cloud around (it loads three.js from the internet).

We provide our own photos in `examples/` as samples, so that the results below can be reproduced (for example
`PHOTOS=examples/bread`). Top: the four photos; bottom: the point cloud.

<table>
  <tr>
    <td align="center" width="25%"><img src="assets/wild/c1_photos.jpg" width="100%" alt="4 photos of bread"><br><img src="assets/wild/c1.webp" width="100%" alt="point cloud of bread"><br><sub>Bread</sub></td>
    <td align="center" width="25%"><img src="assets/wild/c3_photos.jpg" width="100%" alt="4 photos of a game controller"><br><img src="assets/wild/c3.webp" width="100%" alt="point cloud of a game controller"><br><sub>Game controller</sub></td>
    <td align="center" width="25%"><img src="assets/wild/c5_photos.jpg" width="100%" alt="4 photos of a tissue box"><br><img src="assets/wild/c5.webp" width="100%" alt="point cloud of a tissue box"><br><sub>Tissue box</sub></td>
    <td align="center" width="25%"><img src="assets/wild/c6_photos.jpg" width="100%" alt="4 photos of a cap"><br><img src="assets/wild/c6.webp" width="100%" alt="point cloud of a cap"><br><sub>Cap</sub></td>
  </tr>
  <tr>
    <td align="center" width="25%"><img src="assets/wild/c7_photos.jpg" width="100%" alt="4 photos of a handheld console"><br><img src="assets/wild/c7.webp" width="100%" alt="point cloud of a handheld console"><br><sub>Handheld console</sub></td>
    <td align="center" width="25%"><img src="assets/wild/c8_photos.jpg" width="100%" alt="4 photos of a neck pillow"><br><img src="assets/wild/c8.webp" width="100%" alt="point cloud of a neck pillow"><br><sub>Neck pillow</sub></td>
    <td align="center" width="25%"><img src="assets/wild/c11_photos.jpg" width="100%" alt="4 photos of slippers"><br><img src="assets/wild/c11.webp" width="100%" alt="point cloud of slippers"><br><sub>Slippers</sub></td>
    <td align="center" width="25%"><img src="assets/wild/c12_photos.jpg" width="100%" alt="4 photos of a sneaker"><br><img src="assets/wild/c12.webp" width="100%" alt="point cloud of a sneaker"><br><sub>Sneaker</sub></td>
  </tr>
</table>

**Images, depth and camera poses.** Besides the point cloud, `outputs/my_object/export/my_object.npz` keeps what the
model predicts for every queried view: the N photos first, then 32 views on a circle around the object.

```python
import numpy as np

pred = np.load("outputs/my_object/export/my_object.npz")
poses = pred["c2w_pred"]   # [N, 4, 4] estimated camera-to-world poses of the photos (x right, y down, z forward)
cameras = pred["c2w"]      # [V, 4, 4] camera of every view: the N photos, then the 32 views on the circle
intrinsics = pred["K"]     # [V, 4] fx, fy, cx, cy of every view at 256 x 256
images = pred["render"]    # [V, 3, 256, 256] uint8, the image predicted for every view
depth = pred["depth"]      # [V, 256, 256] the depth predicted for every view
points = pred["pts"]       # [V, 3, 256, 256] the 3D point predicted for every pixel
conf = pred["conf"]        # [V, 256, 256] confidence of the points
```

The first N views are the photos themselves, so `depth[:N]` is the depth of the photos. Lengths are in the frame of
the first photo's camera, up to an unknown scale. For images and depth at cameras of your choice, save their
camera-to-world matrices as `c2w` (an [M, 4, 4] array in the same frame; optionally `K`, an [M, 4] array) in an `.npz`
file and add `CAMERAS=path/to/cameras.npz` to the command: the predictions for these cameras go to
`outputs/my_object/export/my_object_cameras.npz`, with the same keys.

## Results on GSO dataset

### Evaluation

Download the GSO renderings of [RnG](https://github.com/XiangMochu/RnG) (`gso_render_25v.tar` in its
[data repository](https://huggingface.co/datasets/MochuXiang/FluffyElephant/tree/main)), extract them, and run

```bash
bash scripts/eval_gso.sh path/to/countrng_256.safetensors path/to/gso_render_rv outputs/eval_gso
```

The script evaluates the 1,030 objects with 4 unposed input views each and prints the CountRnG row of the table
below, every column except the Chamfer distance (CD). To use 1, 2 or 8 input views instead, add the number as a
fourth argument:

```bash
bash scripts/eval_gso.sh path/to/countrng_256.safetensors path/to/gso_render_rv outputs/eval_gso 8
```

<img src="assets/table1.png" width="100%" alt="Table 1. Quantitative comparison of reconstruction and generation on GSO at 256×256. A dash means the model cannot deliver that result.">

### Visualization

The per-view predictions are fused into one point cloud and one mesh, and the mesh is rendered with Blender:

<p align="center">
  <img src="assets/recon_row.jpg" width="100%" alt="Meshes reconstructed from 4 unposed input views">
  <br>
  <sub>Four sample cases we provide as an example: meshes reconstructed from 4 unposed input views (reproduce them with <code>tools/recon3d/run_gso_samples.sh</code>).</sub>
</p>

```bash
WEIGHTS=path/to/countrng_256.safetensors GSO_DIR=path/to/gso_render_rv OUT=outputs/recon3d \
NAMES="BIRD_RATTLE" PY_MESH=path/to/open3d-env/bin/python BLENDER=path/to/blender \
bash tools/recon3d/run_example.sh
```

The results are in `outputs/recon3d/obj/BIRD_RATTLE/`: `cloud.ply` (the point cloud), `mesh.ply` (the mesh) and
`render_mesh.png` (the rendering).

* The point cloud needs nothing beyond `requirements.txt`.
* The mesh needs [open3d](https://www.open3d.org/). We used a separate environment
  (`pip install open3d==0.18.0 numpy==1.26.4 scipy opencv-python-headless`), given as `PY_MESH`.
* The rendering is optional and needs [Blender](https://www.blender.org/download/lts/) 4.5, given as `BLENDER`;
  without `BLENDER` it is skipped.
* `N_INPUT=N` uses N input views instead of 4.

## Citation

```bibtex
@misc{shen2026countrng,
      title={CountRnG: Make Every Training Sample Count in Unified 3D Reconstruction},
      author={Zhelun Shen and Junpeng Jing and Shangchen Zhou and Jiankang Deng},
      year={2026},
      eprint={2612.24299},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.24299},
}
```

## Acknowledgements

This code builds on [RnG](https://github.com/XiangMochu/RnG), [VGGT](https://github.com/facebookresearch/vggt),
[LVSM](https://github.com/Haian-Jin/LVSM), [RAE](https://github.com/bytetriper/RAE),
[DINOv2](https://github.com/facebookresearch/dinov2) and
[FlashAttention](https://github.com/Dao-AILab/flash-attention). The cross-view cleaning of the 3D reconstruction
follows [DUSt3R](https://github.com/naver/dust3r). We thank the authors for releasing their work.

## License

This project is released under the [CC BY-NC-SA 4.0](LICENSE) license, for non-commercial research use only.
