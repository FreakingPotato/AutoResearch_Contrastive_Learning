"""Train Orthrus with differentiable keys and a shared DCL negative partition."""

import torch

from differentiable_gather import DifferentiableGatherDCL
from train import main
from orthrus.losses import gather_batch_sizes, rank


class SingleLogSumExpDCL(DifferentiableGatherDCL):
    """Normalize negative logits jointly over the two views."""

    def _loss(self, out0, out1, out0_all, out1_all, pairing_types=None):
        sizes = gather_batch_sizes(out0)
        row = torch.arange(out0.size(0), device=out0.device)
        diagonal = row + sum(sizes[:rank()])
        sim_00 = torch.einsum("nc,mc->nm", out0, out0_all) / self.temperature
        sim_01 = torch.einsum("nc,mc->nm", out0, out1_all) / self.temperature
        positive = sim_01[row, diagonal]
        positive_loss = -positive
        if self.weight_fn:
            positive_loss = positive_loss * self.weight_fn(out0, out1)
        if pairing_types is not None:
            self.pairing_weights = self.pairing_weights.to(positive_loss.device)
            positive_loss = positive_loss * self.pairing_weights[pairing_types]

        mask = torch.arange(sum(sizes), device=out0.device) == diagonal[:, None]
        same_view = sim_00.masked_fill(mask, -torch.inf)
        other_view = sim_01.masked_fill(mask, -torch.inf)
        negative_loss = torch.logsumexp(torch.cat((same_view, other_view), dim=1), dim=1)
        total_loss = (positive_loss + negative_loss).mean()
        return total_loss, {
            "accuracy": (sim_01.argmax(dim=1) == diagonal).float().mean().item(),
            "positive_pair_similarity": positive.mean().item(),
            "negative_pair_similarity": ((sim_00[~mask].mean() + sim_01[~mask].mean()) / 2).item(),
            "positive_loss": positive_loss.mean().item(),
            "negative_loss": negative_loss.mean().item(),
        }


if __name__ == "__main__":
    main(
        loss_factory=lambda: SingleLogSumExpDCL(ortho_weight=0.8),
        loss_config={"type": "dcl_differentiable_gather_single_logsumexp",
                     "temperature": 0.1, "ortho_weight": 0.8},
    )
