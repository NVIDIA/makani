# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Optional, Tuple, List
from dataclasses import dataclass

from abc import ABCMeta, abstractmethod

import torch
import torch.nn as nn

import torch_harmonics as th
import torch_harmonics.distributed as thd

from makani.utils.grids import GridQuadrature, spherical_bandlimit
from makani.distributed import comm
from makani.data.features import get_wind_channels
from makani.distributed.mappings import reduce_from_parallel_region
from torch_harmonics.distributed import split_tensor_along_dim


def _compute_channel_weighting_helper(
    channel_names: List[str], channel_weight_type: str, time_diff_scale: torch.Tensor = None
) -> torch.Tensor:
    """
    auxiliary routine for predetermining channel weighting
    """

    # initialize empty tensor
    channel_weights = torch.ones(len(channel_names), dtype=torch.float32)

    if channel_weight_type == "constant":
        # nothing to do here
        pass

    elif channel_weight_type == "auto":

        for c, chn in enumerate(channel_names):
            if chn in ["u10m", "v10m", "u100m", "v100m", "tp", "sp", "msl", "tcwv", "sst"]:
                channel_weights[c] = 0.1
            elif chn in ["t2m", "2d"]:
                channel_weights[c] = 1.0
            elif chn[0] in ["z", "u", "v", "t", "r", "q"]:
                pressure_level = float(chn[1:])
                channel_weights[c] = 0.001 * pressure_level
            else:
                channel_weights[c] = 0.01

    elif channel_weight_type == "new auto":

        for c, chn in enumerate(channel_names):
            if chn in ["u10m", "v10m", "u100m", "v100m", "tp", "sp", "msl", "tcwv", "sst"]:
                channel_weights[c] = 0.1
            elif chn in ["t2m", "2d"]:
                channel_weights[c] = 2.0
            elif chn[0] in ["z", "u", "v", "t", "r", "q"]:
                pressure_level = float(chn[1:])
                channel_weights[c] = max(0.3, 0.001 * pressure_level)
            else:
                channel_weights[c] = 0.01

    elif channel_weight_type == "custom":

        weight_dict = {
            "u10m": 0.0037454564357253584,
            "v10m": 0.0031170353648495284,
            "u100m": 0.003769711955006904,
            "v100m": 0.0031352227345726185,
            "t2m": 0.012677452364115778,
            "sp": 0.015285068386494079,
            "msl": 0.009071787341075057,
            "tcwv": 0.026559985751436477,
            "u50": 0.006971333585456881,
            "u100": 0.005758677866964381,
            "u150": 0.005307960678288598,
            "u200": 0.0054915693809966925,
            "u250": 0.005143796945970392,
            "u300": 0.004881395005330393,
            "u400": 0.004641379569852355,
            "u500": 0.004722972449376466,
            "u600": 0.0045655400343972505,
            "u700": 0.004274954866969274,
            "u850": 0.00394871467079016,
            "u925": 0.003876401915997666,
            "u1000": 0.003693958885577892,
            "v50": 0.0029775261093895116,
            "v100": 0.0030503389749466344,
            "v150": 0.0036099618876629424,
            "v200": 0.003693958885577892,
            "v250": 0.003761591950795796,
            "v300": 0.003827548631576873,
            "v400": 0.0035566579697697527,
            "v500": 0.0034787232333803753,
            "v600": 0.0033011702517144583,
            "v700": 0.0031254032450236213,
            "v850": 0.002936223729561914,
            "v925": 0.0030840071755531095,
            "v1000": 0.0031073292938735737,
            "z50": 0.022460695346070078,
            "z100": 0.02676351054646664,
            "z150": 0.023053717005372253,
            "z200": 0.02400438574786183,
            "z250": 0.021493157700393208,
            "z300": 0.028864777903420638,
            "z400": 0.02666135974285417,
            "z500": 0.022902545090582926,
            "z600": 0.02275334284243581,
            "z700": 0.017729127544740594,
            "z850": 0.014197715960625596,
            "z925": 0.011105367651236556,
            "z1000": 0.00890979113855586,
            "t50": 0.008819793248267415,
            "t100": 0.01133973417634382,
            "t150": 0.00903657988696998,
            "t200": 0.007848625002952577,
            "t250": 0.009674897856825198,
            "t300": 0.013179766514392064,
            "t400": 0.013777665192559749,
            "t500": 0.015768117951755742,
            "t600": 0.015086989746496315,
            "t700": 0.013643117680913659,
            "t850": 0.012631602626813369,
            "t925": 0.013279992875718238,
            "t1000": 0.012169470823393369,
            "q50": 0.018286063488554435,
            "q100": 0.03204255161755869,
            "q150": 0.029349900221125182,
            "q200": 0.04037731937935141,
            "q250": 0.036006578621792754,
            "q300": 0.036381647149103094,
            "q400": 0.031184268984945508,
            "q500": 0.028511331643378747,
            "q600": 0.025587092500468107,
            "q700": 0.021167503795841796,
            "q850": 0.021039988712734315,
            "q925": 0.02718006323979686,
            "q1000": 0.04157902531326068,
        }

        for c, chn in enumerate(channel_names):
            channel_weights[c] = weight_dict.get(chn, 1.0)

    elif channel_weight_type == "pangu":

        weight_dict = {
            "u10m": 0.77,
            "v10m": 0.66,
            "t2m": 3.0,
            "msl": 1.5,
            "u50": 0.77,
            "u100": 0.77,
            "u150": 0.77,
            "u200": 0.77,
            "u250": 0.77,
            "u300": 0.77,
            "u400": 0.77,
            "u500": 0.77,
            "u600": 0.77,
            "u700": 0.77,
            "u850": 0.77,
            "u925": 0.77,
            "u1000": 0.77,
            "v50": 0.54,
            "v100": 0.54,
            "v150": 0.54,
            "v200": 0.54,
            "v250": 0.54,
            "v300": 0.54,
            "v400": 0.54,
            "v500": 0.54,
            "v600": 0.54,
            "v700": 0.54,
            "v850": 0.54,
            "v925": 0.54,
            "v1000": 0.54,
            "z50": 3.0,
            "z100": 3.0,
            "z150": 3.0,
            "z200": 3.0,
            "z250": 3.0,
            "z300": 3.0,
            "z400": 3.0,
            "z500": 3.0,
            "z600": 3.0,
            "z700": 3.0,
            "z850": 3.0,
            "z925": 3.0,
            "z1000": 3.0,
            "t50": 1.5,
            "t100": 1.5,
            "t150": 1.5,
            "t200": 1.5,
            "t250": 1.5,
            "t300": 1.5,
            "t400": 1.5,
            "t500": 1.5,
            "t600": 1.5,
            "t700": 1.5,
            "t850": 1.5,
            "t925": 1.5,
            "t1000": 1.5,
            "q50": 0.6,
            "q100": 0.6,
            "q150": 0.6,
            "q200": 0.6,
            "q250": 0.6,
            "q300": 0.6,
            "q400": 0.6,
            "q500": 0.6,
            "q600": 0.6,
            "q700": 0.6,
            "q850": 0.6,
            "q925": 0.6,
            "q1000": 0.6,
        }

        for c, chn in enumerate(channel_names):
            channel_weights[c] = weight_dict.get(chn, 1.0)
    else:
        raise NotImplementedError(f"Unknown channel weighting type {channel_weight_type}")

    # normalize
    channel_weights = channel_weights / torch.sum(channel_weights)

    # get the time differences and weigh them additionally
    if time_diff_scale is not None:
        channel_weights = channel_weights * time_diff_scale

    return channel_weights


def abs_pow(x: torch.Tensor, exponent: float, eps: float = 1.0e-12) -> torch.Tensor:
    """``|x| ** exponent`` with a finite gradient where ``x`` vanishes.

    For exponents below one the derivative of ``|x| ** exponent`` diverges at
    zero, so wherever two ensemble members, or a member and the observation,
    coincide the backward pass would produce ``0 * inf = NaN``. Values below
    ``eps`` are therefore evaluated at ``eps``, which keeps the derivative
    finite, and then replaced by an exact zero, which sends no gradient back
    to them. The forward value is unchanged; this is the same guard the energy
    scores apply before taking roots. Exponents of one and above have a finite
    derivative at zero and are computed directly.
    """
    x = x.abs()
    if exponent >= 1.0:
        return x.pow(exponent)
    small = x < eps
    return torch.where(small, 0.0, torch.where(small, eps, x).pow(exponent))


@dataclass
class LossType(object):
    Deterministic = 1
    Probabilistic = 2


def root_with_zero_grad(power: torch.Tensor, p: float = 2.0) -> torch.Tensor:
    """Take the p-th root of a norm's power, choosing zero gradient at zero power.

    For ``p > 1``, evaluate the root at one where the power vanishes so its
    backward stays finite, then return exact zeros at those entries. Every
    nonzero power keeps its usual root and derivative.
    """
    if p <= 1.0:
        root = power.pow(1.0 / p)
    else:
        zero = power == 0.0
        safe_power = torch.where(zero, 1.0, power)
        root = torch.where(zero, 0.0, safe_power.pow(1.0 / p))
    return root


def clamped_sqrt(power: torch.Tensor) -> torch.Tensor:
    """
    The norm of a power, ``sqrt(power)``, with the power clamped to the smallest positive number of its dtype.

    Where the power is zero, the norm is tiny but positive, so that a division by it stays finite and so does the
    gradient of the square root. The clamp touches nothing else: a guard that adds a fixed ``eps`` instead depends on
    the scale of the data, and swamps the powers of the small scales.
    """
    return torch.sqrt(torch.clamp(power, min=torch.finfo(power.dtype).tiny))


def norm_product(power_a: torch.Tensor, power_b: torch.Tensor) -> torch.Tensor:
    """
    The product of the norms of two powers, ``sqrt(power_a) * sqrt(power_b)``, the denominator of a coherence.

    Each norm is clamped, see :func:`clamped_sqrt`, so that a coherence is 0 where either field has no power, and
    the product does not underflow where both have little.
    """
    return clamped_sqrt(power_a) * clamped_sqrt(power_b)


def sum_channels_per_step(x: torch.Tensor, dim: int, channels_per_step: int) -> torch.Tensor:
    """
    Sum the channels of each lead step.

    In multistep training the lead steps are stacked along the channel dimension, ``channels_per_step`` channels
    each, ``[step 0: c_0, c_1, ...; step 1: c_0, c_1, ...]``. A loss that reduces over its channels has to do so per
    step, so that it gives one value per step, as the loss handler weights them; with a single step, this is the sum
    over the channels, keeping the dimension.
    """
    dim = dim % x.dim()
    return x.unflatten(dim, (-1, channels_per_step)).sum(dim=dim + 1)


def compute_alpha_per_step(
    n_future: int,
    schedule: str = "linear",
    alpha_min: float = 0.0,
    alpha_max: float = 1.0,
    training_progress: Optional[float] = None,
    annealing: str = "quadratic",
    sigmoid_t0_frac: Optional[float] = None,
    sigmoid_beta: float = 5.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Compute alpha (spread weight) per lead step for tempered energy score.
    alpha_per_step[k] is used at step k (0 .. n_future).
    """
    n_steps = n_future + 1
    k = torch.arange(n_steps, dtype=torch.float32, device=device)
    if schedule == "linear":
        # alpha_k = alpha_min + (alpha_max - alpha_min) * (k / (n_steps - 1)), k=0..n_future
        if n_steps <= 1:
            alpha = torch.full((n_steps,), alpha_max, dtype=torch.float32, device=device)
        else:
            alpha = alpha_min + (alpha_max - alpha_min) * (k / (n_steps - 1))
    elif schedule == "sigmoid":
        # alpha_k = alpha_max * sigmoid(beta * (t_k - t0) / t_max)
        t0_frac = sigmoid_t0_frac if sigmoid_t0_frac is not None else 0.5
        t_norm = (k / max(n_steps - 1, 1)) - t0_frac
        alpha = alpha_max * torch.sigmoid(sigmoid_beta * t_norm)
    else:
        alpha = torch.full((n_steps,), alpha_max, dtype=torch.float32, device=device)
    if training_progress is not None:
        if annealing == "linear":
            g = training_progress
        elif annealing == "quadratic":
            g = training_progress**2
        else:
            g = training_progress
        alpha = alpha * g
    return alpha


# geometric base loss class
class GeometricBaseLoss(nn.Module, metaclass=ABCMeta):
    """
    Geometric base loss class used by all geometric losses
    """

    def __init__(
        self,
        grid,
        crop_shape: Tuple[int, int],
        crop_offset: Tuple[int, int],
        channel_names: List[str],
        spatial_distributed: Optional[bool] = False,
    ):
        super().__init__()

        self.grid = grid
        self.img_shape = tuple(grid.shape)
        self.crop_shape = crop_shape
        self.crop_offset = crop_offset
        self.channel_names = channel_names
        self.spatial_distributed = comm.is_distributed("spatial") and spatial_distributed

        self.quadrature = GridQuadrature(
            grid,
            crop_shape=self.crop_shape,
            crop_offset=self.crop_offset,
            normalize=True,
            distributed=self.spatial_distributed,
        )

    @property
    def type(self):
        return LossType.Deterministic

    @property
    def n_channels(self):
        return len(self.channel_names)

    @torch.compiler.disable(recursive=False)
    def compute_channel_weighting(self, channel_weight_type: str, time_diff_scale: torch.Tensor = None) -> torch.Tensor:
        return _compute_channel_weighting_helper(
            self.channel_names, channel_weight_type, time_diff_scale=time_diff_scale
        )

    @abstractmethod
    def forward(
        self, prd: torch.Tensor, tar: torch.Tensor, wgt: Optional[torch.Tensor] = None, **kwargs
    ) -> torch.Tensor:
        pass


class SpectralBaseLoss(nn.Module, metaclass=ABCMeta):
    """
    Geometric base loss class used by all geometric losses
    """

    def __init__(
        self,
        grid,
        crop_shape: Tuple[int, int],
        crop_offset: Tuple[int, int],
        channel_names: List[str],
        lmax: Optional[int] = None,
        spatial_distributed: Optional[bool] = False,
    ):
        super().__init__()

        self.grid = grid
        self.img_shape = tuple(grid.shape)
        self.crop_shape = crop_shape
        self.crop_offset = crop_offset
        self.channel_names = channel_names
        self.spatial_distributed = comm.is_distributed("spatial") and spatial_distributed

        # clamp lmax/mmax to the grid's spherical bandlimit
        bandlimit = spherical_bandlimit(grid)
        if lmax is None or lmax > bandlimit:
            lmax = bandlimit

        # SHT for the computation of SH coefficients
        if self.spatial_distributed and (comm.get_size("spatial") > 1):
            if not thd.is_initialized():
                polar_group = None if (comm.get_size("h") == 1) else comm.get_group("h")
                azimuth_group = None if (comm.get_size("w") == 1) else comm.get_group("w")
                thd.init(polar_group, azimuth_group)
            self.sht = thd.DistributedRealSHT(grid, lmax=lmax, mmax=lmax)
        else:
            self.sht = th.RealSHT(grid, lmax=lmax, mmax=lmax).float()

        # get the local l weights
        l_weights = torch.ones(self.sht.lmax, dtype=torch.float32)
        m_weights = 2 * torch.ones(self.sht.mmax, dtype=torch.float32)
        m_weights[0] = 1.0
        # normalize to 1/(4pi) to match the geometric quadrature normalization (Parseval)
        m_weights = m_weights / (4.0 * torch.pi)

        # get meshgrid of weights:
        l_weights, m_weights = torch.meshgrid(l_weights, m_weights, indexing="ij")

        # use the product weights
        lm_weights = l_weights * m_weights

        # split the tensors along all dimensions:
        if self.spatial_distributed and comm.get_size("h") > 1:
            lm_weights = split_tensor_along_dim(lm_weights, dim=-2, num_chunks=comm.get_size("h"))[comm.get_rank("h")]
        if self.spatial_distributed and comm.get_size("w") > 1:
            lm_weights = split_tensor_along_dim(lm_weights, dim=-1, num_chunks=comm.get_size("w"))[comm.get_rank("w")]
        lm_weights = lm_weights.contiguous()

        # register
        self.register_buffer("lm_weights", lm_weights, persistent=False)

    def weighted_lm_weights(self, spectral_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        The lm_weights, times the weights of the spectral coefficients if given. Spectral losses weight the
        coefficients (l, m) of the local spectral domain, not the points of the grid, so the weights end in the
        local shape of the lm_weights.
        """
        if spectral_weights is None:
            return self.lm_weights
        if tuple(spectral_weights.shape[-2:]) != tuple(self.lm_weights.shape):
            raise ValueError(
                f"spectral losses weight the spectral coefficients, so the weights have to end in the shape "
                f"{tuple(self.lm_weights.shape)} of the local (l, m) domain, but found {tuple(spectral_weights.shape)}."
            )
        return spectral_weights * self.lm_weights

    def sum_over_m(self, coeffs: torch.Tensor) -> torch.Tensor:
        """
        Parseval sum of SH coefficient powers over the orders m, by the weights of each order in lm_weights:
        m=0 once and m>0 twice for the conjugate symmetry, divided by 4π. Reduced over the ranks in w if the
        loss is spatially distributed, so each rank holds the sum for its degrees l.
        """
        out = torch.sum(self.lm_weights * coeffs, dim=-1)
        if self.spatial_distributed and (comm.get_size("w") > 1):
            out = reduce_from_parallel_region(out, "w")
        return out

    def sum_over_l(self, values: torch.Tensor) -> torch.Tensor:
        """
        Sum over the degrees l, the last dimension, reduced over the ranks in h if the loss is spatially distributed.
        """
        out = torch.sum(values, dim=-1)
        if self.spatial_distributed and (comm.get_size("h") > 1):
            out = reduce_from_parallel_region(out, "h")
        return out

    @property
    def type(self):
        return LossType.Deterministic

    @property
    def n_channels(self):
        return len(self.channel_names)

    @torch.compiler.disable(recursive=False)
    def compute_channel_weighting(self, channel_weight_type: str, time_diff_scale: torch.Tensor = None) -> torch.Tensor:
        return _compute_channel_weighting_helper(
            self.channel_names, channel_weight_type, time_diff_scale=time_diff_scale
        )

    @abstractmethod
    def forward(
        self, prd: torch.Tensor, tar: torch.Tensor, wgt: Optional[torch.Tensor] = None, **kwargs
    ) -> torch.Tensor:
        pass


class VortDivBaseLoss(nn.Module, metaclass=ABCMeta):
    """
    Base loss class for losses that score the wind channels in vorticity/divergence
    space (via a vector-SHT round-trip on each u/v pair). All non-wind channels are
    passed through unchanged so they still contribute to the loss.
    """

    def __init__(
        self,
        grid,
        crop_shape: Tuple[int, int],
        crop_offset: Tuple[int, int],
        channel_names: List[str],
        lmax: Optional[int] = None,
        spatial_distributed: Optional[bool] = False,
    ):
        super().__init__()

        self.grid = grid
        self.img_shape = tuple(grid.shape)
        self.crop_shape = crop_shape
        self.crop_offset = crop_offset
        self.channel_names = channel_names
        self.spatial_distributed = comm.is_distributed("spatial") and spatial_distributed

        # get the wind channels
        wind_chans = get_wind_channels(self.channel_names)
        self.register_buffer("wind_chans", torch.LongTensor(wind_chans))

        if self.spatial_distributed and (comm.get_size("spatial") > 1):
            if not thd.is_initialized():
                polar_group = None if (comm.get_size("h") == 1) else comm.get_group("h")
                azimuth_group = None if (comm.get_size("w") == 1) else comm.get_group("w")
                thd.init(polar_group, azimuth_group)
            self.vsht = thd.DistributedRealVectorSHT(grid, lmax=lmax, mmax=lmax)
            self.isht = thd.DistributedInverseRealVectorSHT(self.vsht.grid, lmax=lmax, mmax=lmax)
        else:
            self.vsht = th.RealVectorSHT(grid, lmax=lmax, mmax=lmax)
            self.isht = th.InverseRealVectorSHT(self.vsht.grid, lmax=lmax, mmax=lmax)

        self.quadrature = GridQuadrature(
            grid,
            crop_shape=self.crop_shape,
            crop_offset=self.crop_offset,
            normalize=True,
            distributed=self.spatial_distributed,
        )

    @property
    def type(self):
        return LossType.Deterministic

    @property
    def n_channels(self):
        # the loss is scored over all channels: wind pairs in vort/div space plus every
        # other channel passed through unchanged
        return len(self.channel_names)

    @torch.compiler.disable(recursive=False)
    def compute_channel_weighting(self, channel_weight_type: str, time_diff_scale: torch.Tensor = None) -> torch.Tensor:

        # weighting for ALL channels (in the original channel order); non-wind channels
        # keep their normal weight
        chw = _compute_channel_weighting_helper(
            self.channel_names, channel_weight_type, time_diff_scale=time_diff_scale
        )

        # average the u and v component weightings so the vorticity and divergence
        # derived from each wind pair are weighted equally
        wind = self.wind_chans.to(chw.device)
        u_idx, v_idx = wind[0::2], wind[1::2]
        avg = (chw[u_idx] + chw[v_idx]) / 2
        chw[u_idx] = avg
        chw[v_idx] = avg

        return chw

    @abstractmethod
    def forward(
        self, prd: torch.Tensor, tar: torch.Tensor, wgt: Optional[torch.Tensor] = None, **kwargs
    ) -> torch.Tensor:
        pass


class GradientBaseLoss(nn.Module, metaclass=ABCMeta):
    """
    Gradient base loss class used by all gradient based losses
    """

    def __init__(
        self,
        grid,
        crop_shape: Tuple[int, int],
        crop_offset: Tuple[int, int],
        channel_names: List[str],
        lmax: Optional[int] = None,
        spatial_distributed: Optional[bool] = False,
    ):
        super().__init__()

        self.grid = grid
        self.img_shape = tuple(grid.shape)
        self.crop_shape = crop_shape
        self.crop_offset = crop_offset
        self.channel_names = channel_names
        self.spatial_distributed = comm.is_distributed("spatial") and spatial_distributed

        if self.spatial_distributed and (comm.get_size("spatial") > 1):
            if not thd.is_initialized():
                polar_group = None if (comm.get_size("h") == 1) else comm.get_group("h")
                azimuth_group = None if (comm.get_size("w") == 1) else comm.get_group("w")
                thd.init(polar_group, azimuth_group)
            self.sht = thd.DistributedRealSHT(grid, lmax=lmax, mmax=lmax)
            self.ivsht = thd.DistributedInverseRealVectorSHT(self.sht.grid, lmax=lmax, mmax=lmax)
        else:
            self.sht = th.RealSHT(grid, lmax=lmax, mmax=lmax)
            self.ivsht = th.InverseRealVectorSHT(self.sht.grid, lmax=lmax, mmax=lmax)

        self.quadrature = GridQuadrature(
            grid,
            crop_shape=self.crop_shape,
            crop_offset=self.crop_offset,
            normalize=True,
            distributed=self.spatial_distributed,
        )

    @property
    def type(self):
        return LossType.Deterministic

    @property
    def n_channels(self):
        return len(self.channel_names)

    @torch.compiler.disable(recursive=False)
    def compute_channel_weighting(self, channel_weight_type: str, time_diff_scale: torch.Tensor = None) -> torch.Tensor:
        return _compute_channel_weighting_helper(
            self.channel_names, channel_weight_type, time_diff_scale=time_diff_scale
        )

    @abstractmethod
    def forward(
        self, prd: torch.Tensor, tar: torch.Tensor, wgt: Optional[torch.Tensor] = None, **kwargs
    ) -> torch.Tensor:
        pass
