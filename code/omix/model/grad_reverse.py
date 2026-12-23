# Copyright 2026 Tencent AI for Life Sciences Lab (The O-MIX Authors).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
#
# Adapted from scGPT (https://github.com/bowang-lab/scGPT)
# Copyright (c) 2023 Bo Wang Lab — licensed under the MIT License
# (see THIRD_PARTY_NOTICES.md for the full retained MIT license text).
# Modifications for O-MIX: adapted for bulk multi-omics pretraining with
# Performer linear attention and multimodal integration.

import torch
from torch.autograd import Function


class GradReverse(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output.neg() * ctx.lambd, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return GradReverse.apply(x, lambd)
