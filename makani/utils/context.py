# SPDX-FileCopyrightText: Copyright (c) 20245 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import torch
from typing import Optional
from contextlib import contextmanager


@contextmanager
def rng_context(cpu_rng: torch.Generator, device_rng: Optional[torch.Generator] = None):
    """
    Run with the supplied generators as the temporary global RNG sources.

    On exit, save the advanced states back to the supplied generators and
    restore the original global RNG states.

    Parameters
    ----------
    cpu_rng : torch.Generator
        Generator supplying the temporary CPU RNG state.
    device_rng : torch.Generator, optional
        Generator supplying the temporary RNG state for the current CUDA device.
        Used when CUDA is available.

    Examples
    --------
    >>> original_state = torch.get_rng_state()
    >>> generator = torch.Generator().manual_seed(42)
    >>> with rng_context(generator):
    ...     sample = torch.randn(4)
    >>> torch.equal(sample, torch.randn(4, generator=torch.Generator().manual_seed(42)))
    True
    >>> torch.equal(original_state, torch.get_rng_state())
    True
    """

    # Backup and set CPU RNG state
    cpu_backup = torch.get_rng_state()
    torch.set_rng_state(cpu_rng.get_state())

    # Backup and set device RNG state if provided
    device_backup = None
    if device_rng is not None and torch.cuda.is_available():
        device_backup = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(device_rng.get_state())
    try:
        yield

    finally:
        # Restore states
        cpu_rng.set_state(torch.get_rng_state())
        torch.set_rng_state(cpu_backup)
        if device_backup is not None:
            device_rng.set_state(torch.cuda.get_rng_state())
            torch.cuda.set_rng_state(device_backup)
