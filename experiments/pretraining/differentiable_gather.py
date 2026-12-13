"""Train Orthrus with DCL gradients through gathered keys on both GPUs."""

import torch
from torch.distributed.nn.functional import all_gather
from torch.nn import functional as F

from train import main
from orthrus.losses import DCLLoss, gather_batch_sizes, world_size


class DifferentiableGatherDCL(DCLLoss):
    """Retain Orthrus DCL score and weighting with an autograd-aware gather."""

    def forward(self, out0, out1, pairing_types=None):
        out0 = F.normalize(out0, dim=1)
        out1 = F.normalize(out1, dim=1)
        out0_all, out1_all = out0, out1
        if self.gather_distributed and world_size() > 1:
            sizes = gather_batch_sizes(out0)
            paired = torch.cat((out0, out1), dim=1)
            padded = F.pad(paired, (0, 0, 0, max(sizes) - paired.size(0)))
            gathered = all_gather(padded)
            out0_all, out1_all = torch.cat([
                shard[:size] for shard, size in zip(gathered, sizes)
            ]).chunk(2, dim=1)

        loss0, metrics0 = self._loss(out0, out1, out0_all, out1_all, pairing_types)
        loss1, metrics1 = self._loss(out1, out0, out1_all, out0_all, pairing_types)
        loss = (loss0 + loss1) * 0.5
        return loss, {
            "mean_loss": loss.detach().item(),
            **{key: (metrics0[key] + metrics1[key]) * 0.5 for key in metrics0},
        }


if __name__ == "__main__":
    main(
        loss_factory=lambda: DifferentiableGatherDCL(ortho_weight=0.8),
        loss_config={"type": "dcl_differentiable_gather", "temperature": 0.1, "ortho_weight": 0.8},
    )
