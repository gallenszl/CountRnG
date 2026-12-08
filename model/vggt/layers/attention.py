# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/master/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/models/vision_transformer.py

import logging
import os
import warnings
import torch

from torch import Tensor
from torch import nn

from model.vggt.layers.fa3_backend import flash_attention, masked_attention_1029
from model.vggt.layers.norm import DtypePreservingLayerNorm


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: nn.Module = DtypePreservingLayerNorm,
        qk_norm: bool = False,
        fused_attn: bool = True,  # use F.scaled_dot_product_attention or not
        rope=None,
        mask_attention=None
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.fused_attn = fused_attn

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)
        self.rope = rope
        self.mask_attention = mask_attention

    def forward(self, x: Tensor, pos=None) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        if self.rope is not None:
            q = self.rope(q, pos)
            k = self.rope(k, pos)

        if self.fused_attn:
            x = masked_attention_1029(
                q,
                k,
                v,
                self.mask_attention,
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )
        else:
            raise AssertionError('still using vanilla attention :-(')
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Attention_with_kv_cache(Attention):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mode = 'save_cache' # save_cache or read_cache

    def forward(self, x: Tensor, pos=None) -> Tensor:
        if self.mode == 'save_cache':
            return self.forward_save_cache(x, pos)
        elif self.mode == 'read_cache':
            return self.forward_read_cache(x, pos)
        else:
            raise AssertionError('mode not supported')

    def forward_save_cache(self, x: Tensor, pos=None) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        if self.rope is not None:
            q = self.rope(q, pos)
            k = self.rope(k, pos)

        # save kv_cache
        # if hasattr(self, 'kv_cache'):
        #     del self.kv_cache
        
        if self.mask_attention is None:
            self.kv_cache = {
                'k': k,
                'v': v}
        else:
            self.kv_cache = {
                'k': k[:, :, :-self.mask_attention, :],
                'v': v[:, :, :-self.mask_attention, :]}
        print('cached kv', self.kv_cache['k'].shape, self.kv_cache['v'].shape)

        if self.fused_attn:
            x = masked_attention_1029(
                q,
                k,
                v,
                self.mask_attention,
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )
        else:
            raise AssertionError('still using vanilla attention :-(')
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x
    
    def forward_read_cache(self, x: Tensor, pos=None) -> Tensor:
        assert hasattr(self, 'kv_cache'), 'kv_cache not saved yet'
        
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        if self.rope is not None:
            q = self.rope(q, pos)
            k = self.rope(k, pos)

        assert q.shape[2] == self.mask_attention, 'only pass target view tokens when using kv_cache'

        # use kv_cache. The cache holds the keys / values of one set of input views (batch 1). Several target views can be
        # queried in one call as a batch, one view per batch element (the assert above): they all read the same cache, so it
        # is expanded to the batch (a view, no copy). With one view per call (B = 1) nothing changes.
        kc, vc = self.kv_cache['k'], self.kv_cache['v']
        if kc.shape[0] != B:
            kc, vc = kc.expand(B, -1, -1, -1), vc.expand(B, -1, -1, -1)
        k = torch.cat([kc, k], 2)
        v = torch.cat([vc, v], 2)

        x = flash_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class MemEffAttention(Attention):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.is_vanilla = False
    
    def forward(self, x: Tensor, attn_bias=None, pos=None) -> Tensor:
        # assert pos is None

        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)

        q, k, v = qkv.unbind(2)

        q, k = self.q_norm(q), self.k_norm(k)

        ### mod
        if self.rope is not None:
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            q = self.rope(q, pos)
            k = self.rope(k, pos)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)

        if attn_bias is None:
            x = flash_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )
            x = x.transpose(1, 2).reshape([B, N, C])
        else:
            raise NotImplementedError("attention bias (nested tensors) is not supported")

        x = self.proj(x)
        x = self.proj_drop(x)
        return x
