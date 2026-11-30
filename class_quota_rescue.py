"""Plan class-limited radius rescue from an epoch-start teacher snapshot."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class RescuePlan:
    agreed_labels_by_id: torch.Tensor
    planned_labels_by_id: torch.Tensor
    high_counts: np.ndarray
    quotas: np.ndarray

    def matches(self, sample_ids, online_labels):
        planned = self.planned_labels_by_id[sample_ids.cpu()].to(online_labels.device)
        return planned.eq(online_labels)

    def planned_counts(self):
        selected = self.planned_labels_by_id[self.planned_labels_by_id >= 0]
        return torch.bincount(selected, minlength=len(self.quotas)).numpy()


def class_quotas(high_counts):
    """Cap rescue at the deficit to the median of nonempty classes."""
    positive = high_counts[high_counts > 0]
    if positive.size == 0:
        return np.zeros_like(high_counts)
    deficit = np.maximum(np.floor(np.median(positive) - high_counts), 0).astype(np.int64)
    allowance = np.maximum(5, np.ceil(0.2 * high_counts).astype(np.int64))
    return np.minimum(deficit, allowance)


@torch.no_grad()
def plan_class_quota_rescue(target_memory, augmented_probs, thresholds, bank,
                            previous_agreed_labels, radius_enabled):
    """Use only predictions, reference memories and stable target sample IDs."""
    features, original_probs, sample_ids = target_memory
    if not torch.equal(sample_ids.sort().values, torch.arange(sample_ids.numel())):
        raise ValueError('Class-quota snapshot requires contiguous, unique target sample IDs')

    original_conf, labels = original_probs.max(dim=1)
    augmented_conf, augmented_labels = augmented_probs.max(dim=1)
    agreement = labels.eq(augmented_labels)
    confidence = torch.minimum(original_conf, augmented_conf)
    high = agreement & confidence.ge(thresholds[labels])
    agreed_by_id = torch.full_like(labels, -1)
    agreed_by_id[sample_ids[agreement]] = labels[agreement]

    rescue = torch.zeros_like(high)
    if radius_enabled and previous_agreed_labels is not None:
        rescue = agreement & ~high & previous_agreed_labels[sample_ids].eq(labels)

    passed = torch.zeros_like(high)
    support = torch.zeros_like(confidence)
    for rows in (high | rescue).nonzero(as_tuple=True)[0].split(128):
        if rows.numel() == 0:
            continue
        radius = rescue[rows]
        if radius.any():
            radius &= bank.radius_accepts(features[rows], labels[rows]).cpu()
        selected, _, scores, *_ = bank.select(
            features[rows], labels[rows], high[rows], agreement[rows], sample_ids[rows],
            radius_candidates=radius,
        )
        passed[rows] = selected.cpu()
        support[rows] = scores.cpu()

    high_counts = torch.bincount(labels[high & passed], minlength=bank.num_classes).numpy()
    quotas = class_quotas(high_counts)
    planned_by_id = torch.full_like(labels, -1)
    candidates = (rescue & passed).numpy()
    labels_np, ids_np = labels.numpy(), sample_ids.numpy()
    confidence_np, support_np = confidence.numpy(), support.numpy()
    for class_id in np.flatnonzero(quotas):
        rows = np.flatnonzero(candidates & (labels_np == class_id))
        ids = ids_np[rows]
        order = np.lexsort((ids, -confidence_np[rows], -support_np[rows]))
        planned_by_id[ids[order[:quotas[class_id]]]] = int(class_id)

    return RescuePlan(agreed_by_id, planned_by_id, high_counts, quotas)
