import math
import unittest
from unittest.mock import patch

import torch

from util.loss import L1AGLLoss, L1AGLCropRMSELoss, L1CropRMSELoss, crop_rmse_sum


class CropRMSETests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.target = torch.randn(4, 2, 4, dtype=torch.float64) + 2
        self.prediction = torch.randn_like(self.target)
        self.mask = torch.tensor([
            [[1, 1, 1, 1], [1, 1, 1, 1]],
            [[1, 0, 0, 0], [1, 0, 0, 0]],
            [[0, 0, 0, 0], [0, 0, 0, 0]],
            [[1, 1, 1, 1], [1, 0, 0, 0]],
        ], dtype=torch.bool)
        self.target[~self.mask] = float('nan')
        self.cities = torch.tensor([0, 1, 0, 1])

    def criterion(self, combined=False, sync=False, weight=1.):
        if combined:
            return L1AGLCropRMSELoss(city_means=[1.25, 4.], agl_weight=3.4,
                                    rmse_weight=weight, sync_distributed=sync)
        return L1CropRMSELoss(rmse_weight=weight, sync_distributed=sync)

    def normalizers(self, criterion, combined=False):
        args = (self.target, self.mask, self.cities) if combined else (self.target, self.mask)
        return criterion.batch_normalizers(*args)

    def evaluate(self, criterion, pred, target, mask, cities, normalizers, combined=False):
        if combined:
            return criterion(pred, target, mask, cities, normalizers)
        return criterion(pred, target, mask, normalizers)

    def test_equal_crop_weighting_is_not_pooled_rmse(self):
        pred = torch.tensor([[[1., 2., 3., 4.]], [[8., 99., 99., 99.]], [[99., 99., 99., 99.]]],
                            dtype=torch.float64)
        mask = torch.tensor([[[1, 1, 1, 1]], [[1, 0, 0, 0]], [[0, 0, 0, 0]]], dtype=torch.bool)
        target = torch.zeros_like(pred).masked_fill(~mask, float('nan'))
        criterion = L1CropRMSELoss(sync_distributed=False)
        normalizers = criterion.batch_normalizers(target, mask)
        self.assertEqual(normalizers.tolist(), [5, 2])
        actual = criterion(pred, target, mask, normalizers)
        expected = 18 / 5 + (math.sqrt(7.5) + 8) / 2
        self.assertAlmostEqual(actual.item(), expected, places=6)
        self.assertGreater(abs(actual.item() - (18 / 5 + math.sqrt(94 / 5))), 0.5)

    def test_perfect_and_empty_crops_have_finite_zero_gradients(self):
        for combined in (False, True):
            for empty in (False, True):
                target = torch.ones(3, 2, 4, dtype=torch.float64)
                mask = torch.zeros_like(target, dtype=torch.bool) if empty else torch.ones_like(target, dtype=torch.bool)
                pred = target.clone().requires_grad_()
                target = target.masked_fill(~mask, float('nan'))
                criterion = self.criterion(combined)
                cities = torch.zeros(3, dtype=torch.long)
                normals = criterion.batch_normalizers(target, mask, cities) if combined else criterion.batch_normalizers(target, mask)
                loss = self.evaluate(criterion, pred, target, mask, cities, normals, combined)
                loss.backward()
                self.assertEqual(loss.item(), 0)
                self.assertTrue(torch.isfinite(pred.grad).all())
                self.assertFalse(pred.grad.any())

    def test_value_and_gradient_match_explicit_per_crop_reference(self):
        pred = self.prediction.clone().requires_grad_()
        criterion = self.criterion(weight=0.7)
        actual = criterion(pred, self.target, self.mask, self.normalizers(criterion))
        errors = [(pred[i][mask] - self.target[i][mask]) for i, mask in enumerate(self.mask) if mask.any()]
        expected = torch.cat(errors).abs().mean() + 0.7 * torch.stack([x.square().mean().sqrt() for x in errors]).mean()
        grad, = torch.autograd.grad(actual, pred, retain_graph=True)
        reference, = torch.autograd.grad(expected, pred)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(grad, reference)

    def test_combined_loss_preserves_agl_and_adds_only_rmse(self):
        old = L1AGLLoss(city_means=[1.25, 4.], agl_weight=3.4, sync_distributed=False)
        old_normalizers = old.batch_normalizers(self.target, self.mask, self.cities)
        baseline = old(self.prediction, self.target, self.mask, self.cities, old_normalizers)
        for weight in (0., 1., 2.):
            criterion = self.criterion(combined=True, weight=weight)
            actual = self.evaluate(criterion, self.prediction, self.target, self.mask, self.cities,
                                   self.normalizers(criterion, True), True)
            expected = baseline + weight * crop_rmse_sum(self.prediction, self.target, self.mask) / 3
            torch.testing.assert_close(actual, expected)

    def test_microbatch_value_and_gradient_match_full_batch(self):
        for combined in (False, True):
            for size in (1, 2):
                criterion = self.criterion(combined)
                normals = self.normalizers(criterion, combined)
                full = self.prediction.clone().requires_grad_()
                loss = self.evaluate(criterion, full, self.target, self.mask, self.cities, normals, combined)
                full_grad, = torch.autograd.grad(loss, full)
                pred = self.prediction.clone().requires_grad_()
                micro_loss = 0
                for start in range(0, 4, size):
                    s = slice(start, start + size)
                    micro_loss = micro_loss + self.evaluate(criterion, pred[s], self.target[s], self.mask[s],
                                                           self.cities[s], normals, combined)
                micro_grad, = torch.autograd.grad(micro_loss, pred)
                torch.testing.assert_close(micro_loss, loss)
                torch.testing.assert_close(micro_grad, full_grad)

    def test_ddp_averaged_gradients_with_microbatches_and_an_empty_rank(self):
        for combined in (False, True):
            for empty_rank in (False, True):
                mask = self.mask.clone()
                if empty_rank:
                    mask[2:] = False
                target = self.target.masked_fill(~mask, float('nan'))
                reference = self.criterion(combined)
                normalizers = (reference.batch_normalizers(target, mask, self.cities) if combined
                               else reference.batch_normalizers(target, mask))
                full = self.prediction.clone().requires_grad_()
                expected = self.evaluate(reference, full, target, mask, self.cities, normalizers, combined)
                expected_grad, = torch.autograd.grad(expected, full)
                partial_values = []
                for step in (0, 1):
                    ids = torch.tensor([step, step + 2])
                    partial_values.append(self.evaluate(reference, full[ids], target[ids], mask[ids],
                                                         self.cities[ids], normalizers, combined).item())
                counts = mask.sum(dim=(1, 2))
                centered = (target - torch.tensor([1.25, 4.])[self.cities, None, None]).masked_fill(~mask, 0)
                membership = self.cities[:, None] == torch.arange(2)
                global_city_stats = torch.stack(((membership * counts[:, None]).sum(dim=0).double(),
                                                 (membership * centered.square().sum(dim=(1, 2))[:, None]).sum(dim=0)))
                grads = []
                for rank in (0, 1):
                    call = [0]
                    def all_reduce(tensor, op=None):
                        if tensor.shape == (2, 2):
                            tensor.copy_(global_city_stats)
                        elif tensor.shape == (2,):
                            tensor.copy_(torch.tensor([mask.sum(), mask.flatten(1).any(dim=1).sum()]))
                        elif tensor.dtype == torch.int64:
                            tensor.copy_(mask.flatten(1).any(dim=1).sum())
                        else:
                            tensor.fill_(partial_values[call[0]])
                            call[0] += 1
                    criterion = self.criterion(combined, sync=True)
                    s = slice(rank * 2, rank * 2 + 2)
                    pred = self.prediction[s].clone().requires_grad_()
                    with patch('util.loss.dist.is_available', return_value=True), \
                            patch('util.loss.dist.is_initialized', return_value=True), \
                            patch('util.loss.dist.get_world_size', return_value=2), \
                            patch('util.loss.dist.all_reduce', side_effect=all_reduce):
                        norms = (criterion.batch_normalizers(target[s], mask[s], self.cities[s]) if combined
                                 else criterion.batch_normalizers(target[s], mask[s]))
                        local = 0
                        for step in (0, 1):
                            z = slice(step, step + 1)
                            local = local + self.evaluate(criterion, pred[z], target[s][z], mask[s][z],
                                                          self.cities[s][z], norms, combined)
                        local.backward()
                    torch.testing.assert_close(local.detach(), expected.detach())
                    grads.append(pred.grad / 2)
                torch.testing.assert_close(torch.cat(grads), expected_grad)


if __name__ == '__main__':
    unittest.main()
