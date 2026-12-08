# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from einops import rearrange
import torch
import os
import math
import torch.nn as nn
from easydict import EasyDict as edict

from model.vggt.models.aggregator import Aggregator, Aggregator_with_kv_cache
from model.vggt.heads.camera_head import CameraHead
from model.vggt.heads.dpt_head import DPTHead
from model.vggt.stage1.decoders import GeneralDecoder
from transformers import AutoConfig
from einops.layers.torch import Rearrange
from utils import data_utils


def init_weights(module, std=0.02):
    """Initialize weights for linear and embedding layers (from the LVSM code base).

    Args:
        module: Module to initialize
        std: Standard deviation for normal initialization
    """
    if isinstance(module, (nn.Linear, nn.Embedding)):
        torch.nn.init.normal_(module.weight, mean=0.0, std=std)
        if isinstance(module, nn.Linear) and module.bias is not None:
            torch.nn.init.zeros_(module.bias)


class RAE_Head(nn.Module):
    def __init__(self,
        dim_in: int,
        patch_size: int,
        output_dim: int,
        activation: str,
        conf_activation: str,
        rae_latent_dim: int = 768,
        rae_decoder_config_path: str = None,
        rae_decoder_patch_size: int = 16,
        rae_num_patches: int = 1024,
        rae_normalization_stat_path: str = None,
        stats_from_checkpoint: bool = False,
        clamp_in_training: bool = True,
        eps: float = 1e-5):
        super().__init__()

        # Upstream RAE (RAE/src/stage1/rae.py decode()) does NOT clamp: stage-1
        # trains a bare Linear head and lets L1+LPIPS pull the output into [0,1];
        # clamp only appears in its sampling scripts. This head historically
        # clamped in training too (commit 3fc0b79, undocumented). Default True
        # keeps that legacy behavior so in-flight runs resubmit unchanged; set
        # training.clamp_rgb_in_training=false to align with upstream (eval still
        # clamps as a safety net, since `self.training` is False there).
        self.clamp_in_training = clamp_in_training
        self.patch_size = patch_size
        self.rae_latent_dim = rae_latent_dim
        self.rae_num_patches = rae_num_patches
        self.eps = eps

        # Trainable projection: aggregator token dim -> RAE latent dim
        self.linear = nn.Linear(dim_in, rae_latent_dim)

        # Build GeneralDecoder from config
        decoder_config = AutoConfig.from_pretrained(rae_decoder_config_path)
        decoder_config.hidden_size = rae_latent_dim  # 768
        decoder_config.patch_size = rae_decoder_patch_size  # 16
        decoder_config.image_size = int(rae_decoder_patch_size * math.sqrt(rae_num_patches))
        self.rae_decoder = GeneralDecoder(decoder_config, num_patches=rae_num_patches)

        # Freeze decoder and enable gradient checkpointing
        for param in self.rae_decoder.parameters():
            param.requires_grad = False
        self.rae_decoder.gradient_checkpointing = True

        # ImageNet mean/std for denormalization (used by RAE's DINOv2 encoder)
        self.register_buffer('encoder_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('encoder_std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # Latent normalization stats (z-score)
        if rae_normalization_stat_path is not None:
            stats = torch.load(rae_normalization_stat_path, map_location='cpu')
            latent_mean = stats.get('mean', None)
            latent_var = stats.get('var', None)
            if latent_mean is not None:
                # Stats shape is [C, H, W] (e.g. [768, 32, 32])
                # Reshape to [1, N, C] for broadcasting with [BV, N, C] tokens
                # where N = H*W, C = latent_dim
                if latent_mean.dim() == 3:  # [C, H, W] -> [1, H*W, C]
                    C, H_lat, W_lat = latent_mean.shape
                    latent_mean = latent_mean.reshape(C, H_lat * W_lat).permute(1, 0).unsqueeze(0)
                elif latent_mean.dim() == 4:  # [1, C, H, W] -> [1, H*W, C]
                    latent_mean = latent_mean.squeeze(0)
                    C, H_lat, W_lat = latent_mean.shape
                    latent_mean = latent_mean.reshape(C, H_lat * W_lat).permute(1, 0).unsqueeze(0)
                elif latent_mean.dim() == 1:  # [C] -> [1, 1, C]
                    latent_mean = latent_mean.unsqueeze(0).unsqueeze(0)
                self.register_buffer('latent_mean', latent_mean)
            else:
                self.register_buffer('latent_mean', torch.zeros(1))
            if latent_var is not None:
                if latent_var.dim() == 3:  # [C, H, W] -> [1, H*W, C]
                    C, H_lat, W_lat = latent_var.shape
                    latent_var = latent_var.reshape(C, H_lat * W_lat).permute(1, 0).unsqueeze(0)
                elif latent_var.dim() == 4:  # [1, C, H, W] -> [1, H*W, C]
                    latent_var = latent_var.squeeze(0)
                    C, H_lat, W_lat = latent_var.shape
                    latent_var = latent_var.reshape(C, H_lat * W_lat).permute(1, 0).unsqueeze(0)
                elif latent_var.dim() == 1:  # [C] -> [1, 1, C]
                    latent_var = latent_var.unsqueeze(0).unsqueeze(0)
                self.register_buffer('latent_var', latent_var)
            else:
                self.register_buffer('latent_var', torch.ones(1))
            self.do_normalization = True
            print(f"RAE_Head: loaded normalization stats from {rae_normalization_stat_path}")
        elif stats_from_checkpoint:
            # Inference: the statistics are stored in the weights file. Register NaN placeholders of the final
            # shape so that weights which do not provide them can never go unnoticed (strict loading fails,
            # and a forgotten load gives NaN images instead of plausible-looking wrong ones).
            nan = torch.full((1, rae_num_patches, rae_latent_dim), float("nan"))
            self.register_buffer('latent_mean', nan.clone())
            self.register_buffer('latent_var', nan.clone())
            self.do_normalization = True
        else:
            raise ValueError("RAE_Head needs the latent normalization statistics: give "
                             "model.rae_decoder.normalization_stat_path (training) or build the inference model, "
                             "which reads them from the weights file")

    def train(self, mode: bool = True):
        super().train(mode)
        self.rae_decoder.eval()  # always keep decoder in eval mode
        return self

    def unfreeze_decoder(self):
        """Unfreeze the parameters of the RAE decoder."""
        print("Unfreezing RAE decoder parameters...")
        for param in self.rae_decoder.parameters():
            param.requires_grad = True
        print(f"  Unfroze {sum(p.numel() for p in self.rae_decoder.parameters())} parameters")

    def forward(self,
        aggregated_tokens_list,
        images: torch.Tensor,
        patch_start_idx: int,
        frames_chunk_size: int = 10):

        B, S, _, H, W = images.shape
        # aggregated_tokens_list contains target view tokens only (last column, V=1)
        # x = aggregated_tokens_list[-1]  # [B, 1, N, 2*embed_dim]
        x = aggregated_tokens_list[-1][:,:,patch_start_idx:]
        _, V, N, C = x.shape
        x = rearrange(x, 'b v n c -> (b v) n c')  # [B, N, 2048]

        # Project to RAE latent space
        z = self.linear(x)  # [B, 1024, 768]

        # Inverse z-score normalization
        if self.do_normalization:
            z = z * torch.sqrt(self.latent_var + self.eps) + self.latent_mean

        # Decode through frozen GeneralDecoder (grads flow to self.linear via computation graph)
        output = self.rae_decoder(z, drop_cls_token=False).logits  # [B, 1024, 768]
        x_rec = self.rae_decoder.unpatchify(output)  # [B, 3, 512, 512]

        # Denormalize with ImageNet mean/std
        x_rec = x_rec * self.encoder_std + self.encoder_mean
        # eval always clamps (safety net); training clamps only under the legacy flag
        if self.clamp_in_training or not self.training:
            x_rec = x_rec.clamp(0, 1)
        
        # Reshape to caller expected format: [B, V, H, W, C]
        preds = rearrange(x_rec, '(b v) c h w -> b v h w c', b=B, v=S)

        # Confidence placeholder (not used in rgb loss computation)
        conf = torch.ones_like(preds)

        return preds, conf



class VGGT4LVSM(nn.Module):
    """CountRnG at inference time: the backbone (frozen DINOv2 encoder + alternating-attention aggregator),
    the camera head, the point head, the RGB head (linear layer + frozen RAE decoder) and the tokenizer of the
    queried target rays. Nothing is read from pretrained-model files: all weights come from `load_ckpt`.
    The training-only parts (pretrained initialisation, representation-alignment teacher, losses) are in the
    training subclass."""

    # Entries of a training checkpoint that the inference model does not have.
    TRAINING_ONLY_PREFIXES = ("align_target_encoder.", "align_projector.", "loss_computer.")

    def __init__(self, config, embed_dim=1024, **kwargs):
        super().__init__()
        self.config = config
        img_size = self.config.model.image_tokenizer.image_size
        patch_size = self.config.model.image_tokenizer.patch_size
        self.img_size = img_size
        self.patch_size = patch_size

        self.embed_dim = embed_dim
        self.kwargs = kwargs
        self._build_modules()

    def _build_modules(self):
        """Build exactly the modules whose weights are in the released file."""
        img_size, patch_size, embed_dim = self.img_size, self.patch_size, self.embed_dim
        if self.kwargs.get('use_kv_cache', False):
            self.aggregator = Aggregator_with_kv_cache(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)
        else:
            self.aggregator = Aggregator(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)

        self.camera_head = CameraHead(dim_in=2 * embed_dim)
        self.point_head = DPTHead(dim_in=2 * embed_dim, patch_size=patch_size, output_dim=4, activation="inv_log", conf_activation="expp1")

        self.process_data = data_utils.ProcessData(self.config)
        self.process_val_data = data_utils.ProcessData(self.config.training.val_dataset_cfgs)

        rae_cfg = self.config.model.rae_decoder
        self.rgb_head = RAE_Head(
            dim_in=2 * embed_dim,
            patch_size=patch_size,
            output_dim=4,
            activation="sigmoid",
            conf_activation="expp1",
            rae_latent_dim=rae_cfg.latent_dim,
            rae_decoder_config_path=rae_cfg.config_path,
            rae_decoder_patch_size=rae_cfg.decoder_patch_size,
            rae_num_patches=(img_size // patch_size) ** 2,
            stats_from_checkpoint=True,
            clamp_in_training=self.config.training.get("clamp_rgb_in_training", True),
        )
        self.add_pose_tokenizer()

    def _alignment_features(self, aggregated_tokens_list, patch_start_idx, target, has_target_image):
        return None

    def _compute_losses(self, **kwargs):
        return None

    def add_pose_tokenizer(self):
        self.pose_tokenizer = nn.Sequential(
            Rearrange(
                "b v c (hh ph) (ww pw) -> b v (hh ww) (ph pw c)",
                ph=self.patch_size,
                pw=self.patch_size),
            nn.Linear(
                6 * (self.patch_size**2),
                self.embed_dim,
                bias=False))
        self.pose_tokenizer.apply(init_weights)

    def get_posed_input(self, images=None, ray_o=None, ray_d=None, method="default_plucker"):
        if method == "custom_plucker":
            o_dot_d = torch.sum(-ray_o * ray_d, dim=2, keepdim=True)
            nearest_pts = ray_o + o_dot_d * ray_d
            pose_cond = torch.cat([ray_d, nearest_pts], dim=2)
            
        elif method == "aug_plucker":
            o_dot_d = torch.sum(-ray_o * ray_d, dim=2, keepdim=True)
            nearest_pts = ray_o + o_dot_d * ray_d
            o_cross_d = torch.cross(ray_o, ray_d, dim=2)
            pose_cond = torch.cat([o_cross_d, ray_d, nearest_pts], dim=2)
            
        else:  # default_plucker
            o_cross_d = torch.cross(ray_o, ray_d, dim=2)
            pose_cond = torch.cat([o_cross_d, ray_d], dim=2)

        if images is None:
            return pose_cond
        else:
            return images, pose_cond

    def forward(self, data_batch, has_target_image=True, target_has_input=None, 
                exclude_bg=False, is_valid=False):
        if target_has_input is None:
            target_has_input = self.config.training.target_has_input

        if is_valid:
            process_data = self.process_val_data
        else:
            process_data = self.process_data

        input, target = process_data(
            data_batch, 
            has_target_image=has_target_image, 
            target_has_input=target_has_input, 
            compute_rays=True)

        # Process input images
        input_pose_cond = self.get_posed_input(ray_o=input.ray_o, ray_d=input.ray_d)
        b, v_input, c, h, w = input_pose_cond.size()

        # Process target pose
        target_pose_cond = self.get_posed_input(ray_o=target.ray_o, ray_d=target.ray_d)
        b, v_target, c, h, w = target_pose_cond.size()

        # b, (v_input + v_target), c, h, w
        pose_cond = torch.concat([input_pose_cond, target_pose_cond], dim=1)
        # (b v) n c
        pose_tokens = self.pose_tokenizer(pose_cond)
        
        aggregated_tokens_list, patch_start_idx = self.aggregator(input.image, pose_tokens, posed_input=not self.config.unposed)

        aggregated_tokens_list = [i.float() for i in aggregated_tokens_list]
        target_pose_cond = target_pose_cond.float()

        # discard input view tokens and camera/register tokens.
        # because each feat has dimension [b, v, ...],
        # the v dimension is [i, ..., o]: only the last one is the output
        target_views_tokens_list = [feat[:,-1:] for feat in aggregated_tokens_list]

        input_views_tokens_list = [feat[:, :-1] for feat in aggregated_tokens_list]

        # Training-only hook (representation alignment); None at inference.
        align_pkg = self._alignment_features(aggregated_tokens_list, patch_start_idx, target, has_target_image)

        with torch.cuda.amp.autocast(enabled=False):
            rendered_images, conf = self.rgb_head(
                target_views_tokens_list, images=target_pose_cond, patch_start_idx=patch_start_idx)
            rendered_images = rearrange(rendered_images, 'b v h w c -> b v c h w')

            # Resize RAE output (512) to the working image size. (h, w) come from
            # the pose-cond tensors above and equal the config image_size, so at
            # the production 448 this is bit-identical to the old hard-coded
            # (448, 448); it also unblocks test-time resolution probes (e.g. 518).
            if rendered_images.shape[-2:] != (h, w):
                B, V = rendered_images.shape[:2]
                rendered_images = rendered_images.view(B * V, *rendered_images.shape[2:])
                rendered_images = torch.nn.functional.interpolate(
                    rendered_images, size=(h, w), mode='bilinear', align_corners=True
                )
                rendered_images = rendered_images.view(B, V, *rendered_images.shape[1:])

            target_points, pts_conf = self.point_head(
                target_views_tokens_list, images=target_pose_cond, patch_start_idx=patch_start_idx)
            target_points = rearrange(target_points, 'b v h w c -> b v c h w', c=3)

            pose_enc_list = self.camera_head(input_views_tokens_list)

        pts_conf = rearrange(pts_conf, 'b v h w -> b v 1 h w')

        # Training-only hook (losses); None at inference.
        loss_metrics = self._compute_losses(
            input=input, target=target, rendered_images=rendered_images, target_points=target_points,
            pts_conf=pts_conf, pose_enc_list=pose_enc_list, image_hw=(h, w), v_target=v_target,
            exclude_bg=exclude_bg, align_pkg=align_pkg) if has_target_image else None

        result = edict(
            input=input,
            target=target,
            loss_metrics=loss_metrics,
            render=rendered_images,
            points=target_points,
            camera=pose_enc_list
            )
        
        return result

    def forward_pose_only(self, input_images, return_all=False):
        ### disable all attention mask
        for block in self.aggregator.global_blocks:
            block.attn.mask_attention = None
            block.attn.mode = 'save_cache'

        aggregated_tokens_list, patch_start_idx = self.aggregator.forward_pose_only(input_images)
        aggregated_tokens_list = [i.float() for i in aggregated_tokens_list]
        with torch.cuda.amp.autocast(enabled=False):
            pose_enc_list = self.camera_head(aggregated_tokens_list)

        ### recover all attention mask
        _, _, _, h, w = input_images.shape
        num_patch_tokens = (h // self.patch_size) * (w // self.patch_size)
        target_token_count = self.aggregator.patch_start_idx + num_patch_tokens
        for block in self.aggregator.global_blocks:
            block.attn.mask_attention = target_token_count

        if return_all:
            return pose_enc_list
        return pose_enc_list[-1]

    def forward_rendering_using_kv_cache(self, target_c2w=None, target=None, target_pose_cond=None):
        for block in self.aggregator.global_blocks:
            block.attn.mode = 'read_cache'

        if target_pose_cond is None:
            if target is None:
                if target_c2w is None:
                    raise ValueError("Provide target_pose_cond, target, or target_c2w for kv-cache rendering.")
                target = self.process_data.forward_target_view_without_input(target_c2w)
            target_pose_cond = self.get_posed_input(ray_o=target.ray_o, ray_d=target.ray_d)
        b, v_target, c, h, w = target_pose_cond.size()

        pose_cond = target_pose_cond
        pose_cond = self.pose_tokenizer(pose_cond)
        grid_hw = (h // self.patch_size, w // self.patch_size)

        aggregated_tokens_list, patch_start_idx = self.aggregator.forward_target_view_reading_kv_cache(
            pose_cond, grid_hw=grid_hw)

        aggregated_tokens_list = [i.float() for i in aggregated_tokens_list]
        target_pose_cond = target_pose_cond.float()

        target_views_tokens_list = aggregated_tokens_list

        with torch.cuda.amp.autocast(enabled=False):
            rendered_images, conf = self.rgb_head(
                target_views_tokens_list, images=target_pose_cond, patch_start_idx=patch_start_idx)
            rendered_images = rearrange(rendered_images, 'b v h w c -> b v c h w')
            if rendered_images.shape[-2:] != target_pose_cond.shape[-2:]:
                B, V = rendered_images.shape[:2]
                rendered_images = rendered_images.view(B * V, *rendered_images.shape[2:])
                rendered_images = torch.nn.functional.interpolate(
                    rendered_images, size=target_pose_cond.shape[-2:], mode='bilinear', align_corners=True
                )
                rendered_images = rendered_images.view(B, V, *rendered_images.shape[1:])

            target_points, pts_conf = self.point_head(
                target_views_tokens_list, images=target_pose_cond, patch_start_idx=patch_start_idx)
            target_points = rearrange(target_points, 'b v h w c -> b v c h w', c=3)

        pts_conf = rearrange(pts_conf, 'b v h w -> b v 1 h w')

        result = edict(
            target=target,
            render=rendered_images,
            points=target_points,
            points_conf=pts_conf)
        
        # for block in self.aggregator.global_blocks:
        #     block.attn.mode = 'save_cache'

        return result

    @torch.no_grad()
    def load_ckpt(self, load_path):
        """Load weights strictly. `load_path` is the released inference weights (.safetensors) or a training
        checkpoint (.pt with the weights under "model"). Entries that exist only for training
        (TRAINING_ONLY_PREFIXES) are skipped when this model does not have them. Anything else that is missing,
        unexpected, of a different shape or not finite is an error: evaluation never runs on partly loaded weights."""
        if not os.path.isfile(load_path):
            raise FileNotFoundError(f"weights file not found (a file is required, not a directory): {load_path}")
        if load_path.endswith(".safetensors"):
            from safetensors.torch import load_file
            state = load_file(load_path, device="cpu")
        else:
            state = torch.load(load_path, map_location="cpu", weights_only=True)["model"]
        own = self.state_dict()
        skipped = {k for k in state if k not in own and k.startswith(self.TRAINING_ONLY_PREFIXES)}
        state = {k: v for k, v in state.items() if k not in skipped}
        missing = sorted(set(own) - set(state))
        unexpected = sorted(set(state) - set(own))
        if missing or unexpected:
            raise RuntimeError(f"weights do not match the model: {len(missing)} missing {missing[:5]}, "
                               f"{len(unexpected)} unexpected {unexpected[:5]} ({load_path})")
        wrong_shape = [k for k in own if tuple(own[k].shape) != tuple(state[k].shape)]
        if wrong_shape:
            raise RuntimeError(f"weights with a different shape: {wrong_shape[:5]} ({load_path})")
        nonfinite = [k for k, v in state.items() if v.is_floating_point() and not torch.isfinite(v).all()]
        if nonfinite:
            raise RuntimeError(f"non-finite values in the weights: {nonfinite[:5]} ({load_path})")
        self.load_state_dict(state, strict=True)
        print(f"Loaded {len(state)} tensors from {load_path} ({len(skipped)} training-only entries skipped); all keys matched.")
        return 0
