# Installation

## Environment

The numbers in the README were obtained with Python 3.10, PyTorch 2.7.0 built for CUDA 12.8, on an NVIDIA H200.

```bash
conda create -n countrng python=3.10 -y
conda activate countrng
pip install -r requirements.txt
```

`requirements.txt` pins the versions we used. Other recent versions of PyTorch are expected to work, but two packages
affect the numbers directly and should be kept: `Pillow` (the input views are resized with it) and `numpy<2`.

The first evaluation downloads the VGG-16 weights that LPIPS uses (through torchvision, into `$TORCH_HOME`).

## FlashAttention-3 (optional)

The backbone runs its attention with [FlashAttention-3](https://github.com/Dao-AILab/flash-attention) when the
module `flash_attn_interface` can be imported and the tensors are bf16; otherwise it uses PyTorch's
`scaled_dot_product_attention`. The backend in use is printed at start-up and recorded in `metric_protocol.txt` of
every evaluation folder. The environment variable `RNG_ATTENTION_BACKEND` selects it explicitly: `auto` (default),
`fa3` or `sdpa`.

The two backends give slightly different numbers. The numbers of the paper were obtained with FlashAttention-3,
which needs a Hopper GPU (H100 / H200) and is built from source:

```bash
conda install -y -c nvidia cuda-nvcc=12.8.93          # a CUDA compiler matching the PyTorch build
git clone https://github.com/Dao-AILab/flash-attention.git
cd flash-attention && git checkout 2e53092aa70fccd3f04013a01a52dc20c619e62b
cd hopper && python setup.py install
python -c "from flash_attn_interface import flash_attn_func; print('FlashAttention-3 OK')"
```

The build takes a while; it can be shortened by disabling the variants that are not needed here (only bf16 is used),
with the `FLASH_ATTENTION_DISABLE_*` environment variables documented in `hopper/setup.py`.

## 3D reconstruction tools

Point clouds need nothing beyond `requirements.txt`. Meshing needs open3d and rendering needs Blender; see the
Visualization section of the [README](../README.md).
