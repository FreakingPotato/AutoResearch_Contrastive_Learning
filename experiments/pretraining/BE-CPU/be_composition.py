"""CPU reference composition of the reviewed B objective and E input layout."""

from padding_rebatch import initialize as initialize_e
from padding_rebatch import validate_recovery as validate_recovery
from padding_window import rebatch_loader as rebatch_loader
from single_logsumexp import SingleLogSumExpDCL


def initialize(args):
    model, metadata, original = initialize_e(args)
    model.c_loss_fn = SingleLogSumExpDCL(temperature=0.1, ortho_weight=0.8)
    metadata.update(
        entry="be_composition.py",
        phase="scratch_be_composition",
        variant="be_composition",
        loss={
            "type": "dcl_differentiable_gather_single_logsumexp",
            "temperature": 0.1,
            "ortho_weight": 0.8,
        },
    )
    return model, metadata, original
