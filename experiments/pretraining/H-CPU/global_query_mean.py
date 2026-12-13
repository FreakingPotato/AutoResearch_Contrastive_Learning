"""CPU reference for equally weighting global query pairs in B's objective."""

from torch import distributed as dist

from orthrus.losses import world_size
from single_logsumexp import SingleLogSumExpDCL


class GlobalQueryMeanDCL(SingleLogSumExpDCL):
    def forward(self, out0, out1, pairing_types=None):
        if out0.device.type != "cpu" or out1.device.type != "cpu":
            raise ValueError("The staged H reference accepts CPU projections only.")
        if dist.is_initialized() and dist.get_backend() != "gloo":
            raise ValueError("The staged H reference uses Gloo for distributed checks.")
        ranks = world_size()
        if ranks > 1 and not self.gather_distributed:
            raise ValueError("Distributed H requires the differentiable gather from B.")

        local_loss, metrics = super().forward(out0, out1, pairing_types)
        # DDP averages parameter gradients after gather backward has summed
        # key-side contributions. Scale the full symmetric objective once.
        scale = ranks * out0.size(0) / metrics["global_pair_count"]
        scaled_loss = local_loss * scale
        metrics["unscaled_local_mean_loss"] = metrics["mean_loss"]
        metrics["mean_loss"] = scaled_loss.detach().item()
        metrics["ddp_loss_scale"] = scale
        return scaled_loss, metrics

    def _loss(self, out0, out1, out0_all, out1_all, pairing_types=None):
        loss, metrics = super()._loss(out0, out1, out0_all, out1_all, pairing_types)
        # B already trimmed each gathered shard to the actual key count.
        metrics["global_pair_count"] = out0_all.size(0)
        return loss, metrics
