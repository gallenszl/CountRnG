# Copyright (c) 2025 Haian Jin. Created for the LVSM project (ICLR 2025).
#
# Evaluation entry point of CountRnG. For every object of the evaluation split it runs the model on the input
# views, renders the target views (RGB + point map), and writes per-object metrics (novel view synthesis, depth,
# pose of the input views) to inference_out_dir, followed by the averages over all objects.
#
# Launch with torch.distributed.run, from the repository root (one process per GPU; one GPU is enough):
#   python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 inference.py \
#       --config configs/countrng_256.yaml inference.weights=<weights file> \
#       training.val_dataset_cfgs.root_dir=<gso_render_rv> inference_out_dir=<output directory>

import hashlib
import importlib
import os
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
import torch.distributed as dist
from setup import init_config, init_distributed
from utils.metric_utils import export_results, summarize_evaluation, summarize_evaluation_depth, summarize_evaluation_pose

# Load config and read(override) arguments from CLI. Unknown keys are rejected: a misspelled override must not be
# ignored silently. The two extra keys are not in the config file.
config = init_config(strict=True, extra_keys=("inference_out_dir", "training.checkpoint_dir"))

weights_path = config.inference.get("weights", None) or config.training.get("checkpoint_dir", None)
if not weights_path:
    raise ValueError("no weights given: pass inference.weights=<path to the released .safetensors file>")
if not config.get("inference_out_dir", None):
    raise ValueError("no output directory given: pass inference_out_dir=<directory>")
# The averages are computed over every object folder found in the output directory, so results of an earlier run
# must not be mixed in.
if os.path.isdir(config.inference_out_dir) and any(name.isdigit() for name in os.listdir(config.inference_out_dir)):
    raise ValueError(f"{config.inference_out_dir} already contains results: choose a new output directory")

os.environ["OMP_NUM_THREADS"] = str(config.training.get("num_threads", 1))

# Set up DDP training/inference and Fix random seed
ddp_info = init_distributed(seed=777)
# cuDNN auto-tuning picks convolution algorithms by timing them, so two runs of the same command can give
# slightly different numbers. It is off for evaluation: results are then the same in every run.
torch.backends.cudnn.benchmark = bool(config.inference.get("cudnn_benchmark", False))
if ddp_info.is_main_process:
    print(f"[eval] torch.backends.cudnn.benchmark = {torch.backends.cudnn.benchmark}", flush=True)
dist.barrier()


# Set up tf32
torch.backends.cuda.matmul.allow_tf32 = config.training.use_tf32
torch.backends.cudnn.allow_tf32 = config.training.use_tf32
amp_dtype_mapping = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
    'tf32': torch.float32
}


def apply_training_network_dtype(model, config):
    if not config.training.get('use_bf16', False):
        return model

    model = model.to(amp_dtype_mapping['bf16'])
    # As in training: the backbone weights use bf16; the heads (and the loss, when there is one) stay fp32.
    model.camera_head.to(torch.float32)
    model.point_head.to(torch.float32)
    model.rgb_head.to(torch.float32)
    if hasattr(model, "loss_computer"):   # only the training model has one
        model.loss_computer.to(torch.float32)
    return model


# Load data: the evaluation set
dataset_name = config.training.get("val_dataset_name")
module, class_name = dataset_name.rsplit(".", 1)
Dataset = importlib.import_module(module).__dict__[class_name]
dataset = Dataset(config)

datasampler = DistributedSampler(dataset)
dataloader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=False,
    num_workers=config.training.num_workers,
    prefetch_factor=config.training.prefetch_factor,
    persistent_workers=True,
    pin_memory=False,
    drop_last=True,
    sampler=datasampler
)

dist.barrier()



# Import model and load the weights
module, class_name = config.model.class_name.rsplit(".", 1)
Model = importlib.import_module(module).__dict__[class_name]
model = Model(config).to(ddp_info.device)
model = apply_training_network_dtype(model, config)

model = DDP(model, device_ids=[ddp_info.local_rank])
# inference.weights: the released weights file (.safetensors) or a training checkpoint (.pt).
# load_ckpt is strict and raises if anything is missing, so evaluation never runs on partly loaded weights.
model.module.load_ckpt(weights_path)


if ddp_info.is_main_process:
    print(f"Running inference; save results to: {config.inference_out_dir}")
    # avoid multiple processes downloading LPIPS at the same time
    import lpips
    # Suppress the warning by setting weights_only=True
    import warnings
    warnings.filterwarnings('ignore', category=FutureWarning)

dist.barrier()


datasampler.set_epoch(0)
model.eval()

# The metrics are computed inside the same bf16 autocast block as the forward pass (as in the evaluation code of
# RnG): LPIPS and the conversion of predicted points to depth run in bf16. Keep it that way to reproduce the paper.
with torch.no_grad(), torch.autocast(
    enabled=config.training.use_amp,
    device_type="cuda",
    dtype=amp_dtype_mapping[config.training.amp_dtype],
):
    for batch in dataloader:
        batch = {k: v.to(ddp_info.device) if type(v) == torch.Tensor else v for k, v in batch.items()}
        result = model(batch, target_has_input=False, is_valid=True)
        export_results(result, config.inference_out_dir, compute_metrics=config.inference.get("compute_metrics"),
                       eval_resolution=int(config.inference.get("eval_resolution", 0)),
                       lowres_px=int(config.training.get("lowres_px", 0)))
    torch.cuda.empty_cache()


dist.barrier()

if ddp_info.is_main_process:
    # Every object of the evaluation set must have been written, and nothing else.
    written = sum(1 for name in os.listdir(config.inference_out_dir) if name.isdigit())
    if written != len(dataset):
        raise RuntimeError(f"{written} object folders were written to {config.inference_out_dir}, "
                           f"but the evaluation set has {len(dataset)} objects")
    # Record what the numbers were computed from, next to the settings written by export_results.
    view_table = config.inference.get("view_idx_file_path", None)
    val_cfg = config.training.val_dataset_cfgs
    with open(os.path.join(config.inference_out_dir, "metric_protocol.txt"), "a") as f:
        f.write(f"weights={os.path.basename(weights_path)} ({os.path.getsize(weights_path)} bytes)\n")
        if view_table is not None:
            with open(view_table, "rb") as vf:
                f.write(f"view_table={view_table} sha256={hashlib.sha256(vf.read()).hexdigest()}\n")
        else:
            f.write("view_table=none (14 views per object drawn with random.seed(0))\n")
        f.write(f"num_input_views={val_cfg.training.num_input_views}\nnum_target_views={val_cfg.training.num_target_views}\n")
        f.write(f"objects={len(dataset)}\nprocesses={ddp_info.world_size}\n")

if ddp_info.is_main_process and config.inference.get("compute_metrics", False):
    summarize_evaluation(config.inference_out_dir)
    summarize_evaluation_depth(config.inference_out_dir)
    summarize_evaluation_pose(config.inference_out_dir)
dist.barrier()
dist.destroy_process_group()
exit(0)
