"""Margin between matched and batch-shuffled conditioning losses."""
import torch.nn.functional as F


def margin_regularization(positive_loss, negative_loss, margin):
    # Both branches remain on the graph; the hinge follows the batch reduction.
    return F.relu(positive_loss + margin - negative_loss)


def margin_is_active(config, stage, scales):
    return (
        stage == "stage1" and config.enabled and config.weight > 0
        and config.margin > 0
        and (config.max_scales <= 0 or scales <= config.max_scales)
    )
