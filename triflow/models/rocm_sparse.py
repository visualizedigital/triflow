# Added by Spellcast3D (2026-12-01) to this fork of TriFlow, derived from TriFlow (Copyright (c) 2026 Haoxuan Li),
# under its licence (the Automotive Development Public Non-Commercial License v1.0, see LICENSE). See CHANGES.md.
"""Use flex_gemm with the published TRELLIS and Direct3D-S2 checkpoint layouts."""
from importlib import import_module
from math import prod, sqrt
from weakref import ref

import torch
from torch import nn
from torch.nn.modules.utils import _triple


class TensorData:
    """The F/C storage interface used by both upstream SparseTensor implementations."""
    def __init__(self, feats, coords, stride=1, spatial_range=None, **kwargs):
        self.F = feats
        self.C = coords
        self.stride = stride
        self.spatial_range = spatial_range
        self._caches = {}

    @property
    def coords(self):
        return self.C


class TrellisConv(nn.Module):
    direct3d = False

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1,
                 padding=None, bias=True, indice_key=None):
        super().__init__()
        self.size = _triple(kernel_size)
        if (_triple(stride) != (1, 1, 1) or self.size not in ((1, 1, 1), (3, 3, 3))
                or padding not in (None, 0, self.size[0] // 2)):
            raise NotImplementedError("TriFlow uses stride-one submanifold convolutions")
        self.dilation = _triple(dilation)
        self.conv = nn.Module()
        if self.direct3d:
            volume = prod(self.size)
            shape = (in_channels, out_channels) if volume == 1 else (volume, in_channels, out_channels)
            weight = self.conv.kernel = nn.Parameter(torch.empty(shape))
        else:
            weight = self.conv.weight = nn.Parameter(torch.empty(out_channels, *self.size, in_channels))
        bound = 1 / sqrt(in_channels * prod(self.size))
        nn.init.uniform_(weight, -bound, bound)
        self.conv.register_parameter("bias", nn.Parameter(torch.zeros(out_channels)) if bias else None)

    def forward(self, x):
        if self.direct3d:
            # TorchSparse 385f5ce get_kernel_offsets iterates z, y, x for odd kernels (x fastest).
            kernel = self.conv.kernel
            weight = kernel.reshape(*reversed(self.size), *kernel.shape[-2:]).permute(4, 2, 1, 0, 3)
        else:
            weight = self.conv.weight
        if self.direct3d and self.size == (1, 1, 1):
            # TorchSparse handles pointwise kernels with AMP-aware matmul and a separate bias add.
            out = x.feats @ self.conv.kernel
            if self.conv.bias is not None:
                out.add_(self.conv.bias)
            return x.replace(out)
        feats = x.feats
        # TorchSparse casts both operands to FP16 when either is half. TRELLIS' flow uses FP32 features.
        dtype = torch.float16 if self.direct3d and torch.float16 in (feats.dtype, weight.dtype) else feats.dtype
        with torch.autocast(feats.device.type, enabled=False):
            weight = weight.to(dtype).contiguous()
            bias = self.conv.bias
            feats = feats.to(dtype).contiguous()
            if self.size == (1, 1, 1):
                out = nn.functional.linear(feats, weight[:, 0, 0, 0], bias)
            else:
                from flex_gemm.ops.spconv import sparse_submanifold_conv3d

                key = (self.size, self.dilation, torch.is_grad_enabled())
                entry = x.data._caches.get(key)
                if entry is None or entry[0]() is not x.coords:
                    dims = (x.coords[:, 1:].amax(0) + 1).tolist()
                    entry = (ref(x.coords), dims, None)
                shape = torch.Size([x.shape[0], feats.shape[1], *entry[1]])
                # spconv fuses inference bias into the accumulation. TorchSparse adds it after rounding.
                out, cache = sparse_submanifold_conv3d(feats, x.coords.int().contiguous(), shape,
                                                       weight, None if self.direct3d else bias, entry[2], self.dilation)
                if entry[2] is None:
                    if not torch.is_grad_enabled():
                        for name in ("valid_signal_i", "valid_signal_o", "valid_signal_seg"):
                            if hasattr(cache, name):
                                delattr(cache, name)
                    x.data._caches[key] = (entry[0], entry[1], cache)
            if self.direct3d and bias is not None:
                out.add_(bias)
        return x.replace(out)


class Direct3DConv(TrellisConv):
    direct3d = True


class SparseInverseConv3d(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        raise NotImplementedError("TriFlow's released models do not use inverse sparse convolution")


def install():
    """Bind the two libraries' public layer factories before constructing the models.
    Keep their tensor operations, scale, layout and attention caches in their native classes.
    """
    for name, conv in (("trellis", TrellisConv), ("direct3d_s2", Direct3DConv)):
        sparse = import_module(f"{name}.modules.sparse")
        basic = import_module(f"{name}.modules.sparse.basic")
        basic.BACKEND = "torchsparse"  # chooses F/C storage and replace() in the native Python tensor wrapper
        basic.SparseTensorData = TensorData
        sparse.SparseConv3d = conv
        sparse.SparseInverseConv3d = SparseInverseConv3d
