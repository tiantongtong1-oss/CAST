import unittest

import numpy as np
import torch

from class_quota_rescue import class_quotas, plan_class_quota_rescue


class SnapshotBank:
    num_classes = 3

    def radius_accepts(self, features, labels):
        return features[:, 0].bool()

    def select(self, features, labels, high, agreement, sample_ids, radius_candidates):
        passed = (high | radius_candidates) & agreement & features[:, 1].bool()
        return passed, None, features[:, 2]


class ClassQuotaRescueTests(unittest.TestCase):
    def test_quotas_floor_deficits_and_cap_allocations(self):
        counts = np.array([0, 2, 30, 100, 101, 125, 130])
        np.testing.assert_array_equal(class_quotas(counts), [5, 5, 6, 0, 0, 0, 0])
        np.testing.assert_array_equal(class_quotas(np.array([0, 0, 0])), [0, 0, 0])

    def snapshot(self):
        ids = torch.tensor([0, 1, 2, 3, 4, 5, 10, 6, 9, 8, 7, 11, 12, 13, 14, 15, 16, 17])
        labels = torch.tensor([0, 1, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 2])
        confidence = torch.tensor([.95] * 6 + [.58, .58, .7, .65, .55, .6, .6, .6, .6, .93, .95, .95])
        probs = (1 - confidence[:, None]).repeat(1, 3) / 2
        probs.scatter_(1, labels[:, None], confidence[:, None])
        augmented = probs.clone()
        augmented[13] = torch.tensor([.2, .6, .2])
        features = torch.ones((len(ids), 3))
        features[:, 2] = torch.tensor([.9] * 6 + [.9, .9, .8, .9, .95, 1., 1., 1., 1., 1., 1., 1.])
        features[11, 0] = 0
        features[[12, 15], 1] = 0
        previous = torch.empty_like(labels)
        previous[ids] = labels
        previous[14] = 1
        return (features, probs, ids), augmented, previous

    def test_candidate_gates_priority_and_online_label_match(self):
        memory, augmented, previous = self.snapshot()
        plan = plan_class_quota_rescue(
            memory, augmented, torch.full((3,), .75), SnapshotBank(), previous, True,
        )
        np.testing.assert_array_equal(plan.high_counts, [1, 4, 3])
        np.testing.assert_array_equal(plan.quotas, [2, 0, 0])
        np.testing.assert_array_equal(plan.planned_counts(), [2, 0, 0])
        self.assertEqual(plan.planned_labels_by_id.ge(0).nonzero().flatten().tolist(), [7, 8])
        self.assertEqual(plan.agreed_labels_by_id[13].item(), -1)
        self.assertEqual(plan.matches(torch.tensor([8, 7, 9]), torch.tensor([0, 1, 0])).tolist(),
                         [True, False, False])

        # With the strongest candidate removed, sample ID breaks the confidence/support tie.
        revised_history = previous.clone()
        revised_history[7] = 1
        next_plan = plan_class_quota_rescue(
            memory, augmented, torch.full((3,), .75), SnapshotBank(), revised_history, True,
        )
        self.assertEqual(next_plan.planned_labels_by_id.ge(0).nonzero().flatten().tolist(), [6, 8])

    def test_no_rescue_without_previous_snapshot_or_during_warmup(self):
        memory, augmented, previous = self.snapshot()
        for history, enabled in [(None, True), (previous, False)]:
            plan = plan_class_quota_rescue(
                memory, augmented, torch.full((3,), .75), SnapshotBank(), history, enabled,
            )
            np.testing.assert_array_equal(plan.quotas, [2, 0, 0])
            self.assertFalse(plan.planned_labels_by_id.ge(0).any())
            self.assertEqual(plan.agreed_labels_by_id[8].item(), 0)


if __name__ == '__main__':
    unittest.main()
