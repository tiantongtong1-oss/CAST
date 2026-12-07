import unittest
from pathlib import Path
try:
    import torch
    from fused_knn import FusedKNNBank
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'PyTorch unavailable')
class PrototypeRadiusTests(unittest.TestCase):
    def test_radius_uses_normalized_class_prototypes(self):
        bank = FusedKNNBank(2, 3, k=2)
        features = torch.tensor([[1., 0.]] * 30 + [[0., 1.], [0., 2.], [1., 0.]])
        bank.set_source_memory(features, torch.tensor([0] * 30 + [1] * 3))
        z = torch.nn.functional.normalize(features[-3:], dim=1)
        prototype = torch.tensor([1., 2.]) / (5. ** .5)
        torch.testing.assert_close(bank.class_prototypes[1], prototype)
        expected = (z.double() - prototype.double()).norm(dim=1).max()
        torch.testing.assert_close(bank.shared_radius, expected)
        self.assertFalse(bank.radius_accepts(features[-1:], torch.tensor([1])).item())
        self.assertEqual(bank.class_counts.tolist(), [30, 3, 0])
        self.assertEqual(bank.class_center_ready.tolist(), [True, True, False])
        bank.shared_radius.fill_(.1)
        query = torch.tensor([[5., 0.]] * 5)
        self.assertEqual(bank.radius_accepts(query, torch.tensor([0, 1, 2, -1, 3])).tolist(),
                         [True, False, False, False, False])

    def test_shared_radius_is_class_balanced_q90(self):
        bank = FusedKNNBank(2, 2)
        angles = torch.arange(1, 11) * .05
        angles = torch.cat((angles, -angles))
        spread = torch.stack((angles.sin(), angles.cos()), dim=1)
        features = torch.cat((torch.tensor([[1., 0.]]).repeat(100, 1), spread))
        bank.set_source_memory(features, torch.tensor([0] * 100 + [1] * 20))

        # The compact class carries half the mass. The 16th of 20 points
        # reaches Q90 in the spread class. Q85 would use the 14th point.
        points = bank.source_features[-20:].double()
        distances = (points - bank.class_prototypes[1].double()).norm(dim=1).sort().values
        self.assertEqual(bank.shared_radius.ndim, 0)
        torch.testing.assert_close(bank.shared_radius, distances[15])
        self.assertGreater(bank.shared_radius.item(), distances[13].item())

    def test_distance_weighting_recomputes_radius_using_all_source_features(self):
        features = torch.tensor([[1., 0.], [2., 0.], [0., 1.]])
        labels = torch.zeros(3, dtype=torch.long)
        baseline = FusedKNNBank(2, 1)
        baseline.set_source_memory(features, labels)
        weighted = FusedKNNBank(2, 1, radius_prototype_decay=1.0)
        weighted.set_source_memory(features, labels)

        points = baseline.source_features.double()
        distances = (points - baseline.class_prototypes[0].double()).norm(dim=1)
        weights = (-distances / distances.max()).exp()
        expected = torch.nn.functional.normalize((weights[:, None] * points).sum(dim=0), dim=0)
        torch.testing.assert_close(weighted.class_prototypes[0], expected.float())
        self.assertGreater(weighted.class_prototypes[0, 0].item(),
                           baseline.class_prototypes[0, 0].item())
        expected_radius = (points - weighted.class_prototypes[0].double()).norm(dim=1).max()
        torch.testing.assert_close(weighted.shared_radius, expected_radius)
        torch.testing.assert_close(weighted.source_features, baseline.source_features)

    def test_distance_decay_must_be_finite_and_nonnegative(self):
        for value in (-1.0, float('inf'), float('nan')):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'radius_prototype_decay'):
                FusedKNNBank(2, radius_prototype_decay=value)

    def test_scale_invariance_and_class_duplication(self):
        features = torch.tensor([[1., 0.], [2., .4], [3., .9],
                                 [0., 1.], [.2, 2.], [.6, 3.]])
        labels = torch.tensor([0, 0, 0, 1, 1, 1])
        bank = FusedKNNBank(2, 2)
        bank.set_source_memory(features, labels)
        centers, radius = bank.class_prototypes.clone(), bank.shared_radius.clone()
        bank.set_source_memory(features * torch.tensor([1., 2., 3., 4., 5., 6.])[:, None], labels)
        torch.testing.assert_close(bank.class_prototypes, centers)
        torch.testing.assert_close(bank.shared_radius, radius)
        bank.set_source_memory(torch.cat((features[:3].repeat(3, 1), features[3:])),
                               torch.tensor([0] * 9 + [1] * 3))
        torch.testing.assert_close(bank.shared_radius, radius)

    def test_refresh_singleton_empty_and_strict_zero_radius(self):
        bank = FusedKNNBank(2, 2)
        bank.set_source_memory(torch.tensor([[1., 0.], [1., .2], [0., 1.], [.2, 1.]]),
                               torch.tensor([0, 0, 1, 1]))
        bank.set_source_memory(torch.tensor([[1., 0.], [2., 0.], [0., 1.]]),
                               torch.tensor([0, 0, 1]))
        self.assertEqual(bank.class_center_ready.tolist(), [True, False])
        self.assertEqual(bank.shared_radius.item(), 0.)
        self.assertFalse(bank.radius_accepts(torch.tensor([[1., 0.]]), torch.tensor([0])).item())
        bank.set_source_memory(torch.empty(0, 2), torch.empty(0, dtype=torch.long))
        self.assertFalse(bank.radius_ready.item())

    def test_cancelled_prototype_cannot_rescue(self):
        bank = FusedKNNBank(2, 2)
        bank.set_source_memory(torch.tensor([[1., 0.], [-1., 0.]]), torch.tensor([0, 0]))
        self.assertEqual(bank.class_counts.tolist(), [2, 0])
        self.assertFalse(bank.class_center_ready.any().item())
        self.assertFalse(bank.radius_ready.item())


class SharedIntegrationTests(unittest.TestCase):
    def test_training_wiring_and_typo_fixes(self):
        source = (Path(__file__).resolve().parents[1] / 'train.py').read_text()
        self.assertIn('radius_accepts(teacher_reference_features, pseudo_targets)', source)
        self.assertIn('scores = torch.cat((conf1, conf2), dim=0)', source)
        self.assertNotIn('doubsle', source)
        self.assertIn('radius_candidates=radius_candidates', source)
        self.assertIn('Shared_R', source)


if __name__ == '__main__':
    unittest.main()
