"""Use the upstream stopped-key gather and a joint DCL negative partition."""

from single_logsumexp import SingleLogSumExpDCL
from train import main
from orthrus.losses import DCLLoss


class FJointStop(DCLLoss):
    """Keep the upstream forward path and use B's joint negative reduction."""

    _loss = SingleLogSumExpDCL._loss


LOSS_CONFIG = {"type": "dcl_stop_key_single_logsumexp", "temperature": 0.1, "ortho_weight": 0.8}


def make_loss():
    return FJointStop(temperature=LOSS_CONFIG["temperature"], ortho_weight=LOSS_CONFIG["ortho_weight"])


if __name__ == "__main__":
    main(loss_factory=make_loss, loss_config=LOSS_CONFIG)
