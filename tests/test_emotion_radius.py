import unittest
from emotion_radius import balanced_quantile, grouped_radii, POSITIVE_CLASSES, NEGATIVE_CLASSES


class GroupQuantileTests(unittest.TestCase):
    def test_groups_partition_seven_labels(self):
        self.assertEqual(POSITIVE_CLASSES, (0, 3, 6))
        self.assertEqual(NEGATIVE_CLASSES, (1, 2, 4, 5))
        self.assertEqual(sorted(POSITIVE_CLASSES + NEGATIVE_CLASSES), list(range(7)))

    def test_class_balance_and_duplication_invariance(self):
        distances = {0: [0.] * 100, 3: [1., 2.], 6: [3., 4.]}
        q = balanced_quantile(distances, POSITIVE_CLASSES, .9)
        self.assertEqual(q, 4.)
        distances[0] *= 10
        self.assertEqual(balanced_quantile(distances, POSITIVE_CLASSES, .9), q)

    def test_both_groups_use_q85(self):
        d = {0: list(range(100)), 1: list(range(100))}
        positive, negative = grouped_radii(d)
        self.assertEqual(positive, 84.)
        self.assertEqual(negative, 84.)

    def test_empty_groups_and_invalid_distances(self):
        self.assertEqual(grouped_radii({}), (None, None))
        with self.assertRaises(ValueError):
            balanced_quantile({1: [float('nan')]}, NEGATIVE_CLASSES, .95)


try:
    import torch
    from fused_knn import FusedKNNBank
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'PyTorch unavailable')
class SharedRadiusRoutingTests(unittest.TestCase):
    def test_every_label_shares_one_radius_and_uses_own_prototype(self):
        bank = FusedKNNBank(2)
        bank.class_prototypes[:] = torch.tensor([1., 0.])
        bank.class_center_ready.fill_(True)
        bank.radius_ready.fill_(True)
        bank.shared_radius.fill_(.1)
        queries = torch.tensor([[1., .25]]).repeat(7, 1)
        self.assertEqual(bank.radius_accepts(queries, torch.arange(7)).tolist(),
                         [False] * 7)
        bank.shared_radius.fill_(.5)
        self.assertEqual(bank.radius_accepts(queries, torch.arange(7)).tolist(), [True] * 7)
        bank.class_prototypes[1] = torch.tensor([-1., 0.])
        self.assertFalse(bank.radius_accepts(queries[:1], torch.tensor([1])).item())

    def test_empty_refresh_clears_radius_readiness(self):
        bank = FusedKNNBank(2)
        bank.radius_ready.fill_(True)
        bank.set_source_memory(torch.empty(0, 2), torch.empty(0, dtype=torch.long))
        self.assertFalse(bank.radius_ready.item())


if __name__ == '__main__':
    unittest.main()
