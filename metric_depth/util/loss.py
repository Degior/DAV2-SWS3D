import math

import torch
import torch.distributed as dist
from torch import nn
import torch.nn.functional as F


class SiLogLoss(nn.Module):
    def __init__(self, lambd=0.5):
        super().__init__()
        self.lambd = lambd

    def forward(self, pred, target, valid_mask):
        valid_mask = valid_mask.detach()
        diff_log = torch.log(target[valid_mask]) - torch.log(pred[valid_mask])
        loss = torch.sqrt(torch.pow(diff_log, 2).mean() -
                          self.lambd * torch.pow(diff_log.mean(), 2))

        return loss


class BerHuLoss(nn.Module):
    def __init__(self, eps=1e-6, sync_distributed=True):
        super().__init__()
        self.eps = eps
        self.sync_distributed = sync_distributed

    def forward(self, pred, target, valid_mask=None):
        if valid_mask is not None:
            valid_mask = valid_mask.detach().bool()
            pred = pred[valid_mask]
            target = target[valid_mask]

        distributed = (
            self.sync_distributed and dist.is_available()
            and dist.is_initialized() and dist.get_world_size() > 1
        )
        if pred.numel() == 0 and not distributed:
            return pred.sum() * 0.0

        error = pred - target
        abs_error = torch.abs(error)

        max_error = abs_error.detach().max() if abs_error.numel() else abs_error.new_zeros(())
        if distributed:
            dist.all_reduce(max_error, op=dist.ReduceOp.MAX)
        c = (0.2 * max_error).clamp_min(self.eps)

        l1_part = abs_error <= c
        l2_part = abs_error > c

        loss = torch.zeros_like(abs_error)
        loss[l1_part] = abs_error[l1_part]
        loss[l2_part] = (error[l2_part] ** 2 + c.square()) / (2 * c)

        if not distributed:
            return torch.mean(loss)

        reduction_dtype = torch.float64 if loss.dtype == torch.float64 else torch.float32
        local_sum = loss.sum(dtype=reduction_dtype)
        count = torch.tensor(pred.numel(), device=pred.device, dtype=torch.int64)
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
        denominator = count.clamp_min(1).to(reduction_dtype)
        global_sum = local_sum.detach().clone()
        dist.all_reduce(global_sum, op=dist.ReduceOp.SUM)
        backward_loss = local_sum * dist.get_world_size() / denominator
        global_loss = global_sum / denominator
        return backward_loss + (global_loss - backward_loss.detach())


class L1MSELoss(nn.Module):
    def __init__(self, mse_weight=0.05, sync_distributed=True):
        super().__init__()
        if not math.isfinite(mse_weight) or mse_weight < 0:
            raise ValueError('mse_weight must be finite and nonnegative')
        self.mse_weight = mse_weight
        self.sync_distributed = sync_distributed

    def forward(self, pred, target, valid_mask=None, global_valid_count=None):
        if valid_mask is not None:
            valid_mask = valid_mask.detach().bool()
            pred, target = pred[valid_mask], target[valid_mask]
        distributed = (
            self.sync_distributed and dist.is_available()
            and dist.is_initialized() and dist.get_world_size() > 1
        )
        error = pred - target
        values = error.abs() + self.mse_weight * error.square()
        reduction_dtype = torch.float64 if values.dtype == torch.float64 else torch.float32
        local_sum = values.sum(dtype=reduction_dtype)
        if global_valid_count is None:
            count = torch.tensor(pred.numel(), device=pred.device, dtype=torch.int64)
            if distributed:
                dist.all_reduce(count, op=dist.ReduceOp.SUM)
        else:
            count = global_valid_count.detach().to(device=pred.device)
        denominator = count.clamp_min(1).to(reduction_dtype)
        if not distributed:
            return local_sum / denominator
        global_sum = local_sum.detach().clone()
        dist.all_reduce(global_sum, op=dist.ReduceOp.SUM)
        backward_loss = local_sum * dist.get_world_size() / denominator
        return backward_loss + (global_sum / denominator - backward_loss.detach())


class L1AGLLoss(nn.Module):
    def __init__(self, city_means, agl_weight, sync_distributed=True, focal=False,
                 height_weights=(1.0, 1.0, 1.0)):
        super().__init__()
        if not math.isfinite(agl_weight) or agl_weight < 0:
            raise ValueError('agl_weight must be finite and nonnegative')
        self.register_buffer('city_means', torch.as_tensor(city_means, dtype=torch.float32))
        self.agl_weight = agl_weight
        self.sync_distributed = sync_distributed
        self.focal = focal
        if len(height_weights) != 3 or any(not math.isfinite(w) or w <= 0 for w in height_weights):
            raise ValueError('height_weights must contain three finite positive values')
        self.height_weights = tuple(height_weights)

    def _world_size(self):
        if self.sync_distributed and dist.is_available() and dist.is_initialized():
            return dist.get_world_size()
        return 1

    def batch_normalizers(self, target, valid_mask, city_indices):
        return self._batch_normalizers(
            target, valid_mask, city_indices, self.city_means, self._pixel_weights(target, valid_mask),
        )

    def _pixel_weights(self, target, valid_mask):
        if self.height_weights == (1.0, 1.0, 1.0):
            return None
        low, mid, high = self.height_weights
        weights = torch.full_like(target, low)
        weights = torch.where(target >= 5, mid, weights)
        weights = torch.where(target >= 20, high, weights)
        return weights.masked_fill(~valid_mask, 0)

    @torch.no_grad()
    def _batch_normalizers(self, target, valid_mask, city_indices, means, pixel_weights=None):
        centered = (target - means[city_indices, None, None]).masked_fill(~valid_mask, 0)
        count_per_image = valid_mask.sum(dim=(1, 2))
        target_sse_per_image = centered.square().sum(dim=(1, 2))

        membership = city_indices[:, None] == torch.arange(means.numel(), device=target.device)
        city_counts = (membership * count_per_image[:, None]).sum(dim=0)
        city_target_sse = (membership * target_sse_per_image[:, None]).sum(dim=0)
        totals = torch.stack((city_counts.double(), city_target_sse.double()))
        if pixel_weights is not None:
            per_image_weights = pixel_weights.sum(dim=(1, 2), dtype=torch.float64)
            city_weight_sums = (membership * per_image_weights[:, None]).sum(dim=0)
            totals = torch.cat((totals, city_weight_sums[None]))
        if self._world_size() > 1:
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)

        city_counts, city_target_sse = totals[:2].unbind()
        # A city with zero target variation around its reference mean has no defined R² term.
        present = (city_counts > 0) & (city_target_sse > 0)
        city_weights = present / ((city_target_sse + 1e-8) * present.sum().clamp_min(1))
        if pixel_weights is not None:
            city_weights = city_weights * city_counts / totals[2].clamp_min(1e-8)
        return city_counts.sum().clamp_min(1), city_weights

    def forward(self, pred, target, valid_mask, city_indices, normalizers):
        return self._distributed_loss(self._local_loss(pred, target, valid_mask, city_indices, normalizers))

    @staticmethod
    def _city_squared_error(squared_error, city_indices, city_weights, dtype):
        per_image = squared_error.sum(dim=(1, 2), dtype=dtype)
        return (per_image * city_weights[city_indices].to(dtype)).sum()

    def _local_loss(self, pred, target, valid_mask, city_indices, normalizers):
        valid_count, city_weights = normalizers
        error = (pred - target).masked_fill(~valid_mask, 0)
        reduction_dtype = torch.float64 if error.dtype == torch.float64 else torch.float32
        absolute_error = error.abs()
        l1 = absolute_error.sum(dtype=reduction_dtype) / valid_count.to(reduction_dtype)
        squared_error = error.square()
        if self.focal:
            squared_error = squared_error * torch.tanh(0.1 * absolute_error)
        pixel_weights = self._pixel_weights(target, valid_mask)
        if pixel_weights is not None:
            squared_error = squared_error * pixel_weights
        agl = self._city_squared_error(squared_error, city_indices, city_weights, reduction_dtype)
        return l1 + self.agl_weight * agl

    def _distributed_loss(self, local_loss):
        world_size = self._world_size()
        if world_size == 1:
            return local_loss
        global_loss = local_loss.detach().clone()
        dist.all_reduce(global_loss, op=dist.ReduceOp.SUM)
        backward_loss = local_loss * world_size
        return backward_loss + (global_loss - backward_loss.detach())


def crop_rmse_sum(pred, target, valid_mask):
    """Sum per-crop RMSE values; an empty crop contributes zero and has zero gradient."""
    if pred.ndim != 3 or pred.shape != target.shape or pred.shape != valid_mask.shape:
        raise ValueError('Crop RMSE expects matching [batch, height, width] tensors')
    valid_mask = valid_mask.bool()
    error = (pred - target).masked_fill(~valid_mask, 0)
    dtype = torch.float64 if error.dtype == torch.float64 else torch.float32
    error = error.to(dtype)
    counts = valid_mask.flatten(1).sum(dim=1).clamp_min(1).to(dtype)
    # vector_norm is exact RMSE here and has a finite zero gradient at perfect predictions.
    return (torch.linalg.vector_norm(error.flatten(1), dim=1) / counts.sqrt()).sum()


class L1CropRMSELoss(nn.Module):
    def __init__(self, rmse_weight=1.0, sync_distributed=True):
        super().__init__()
        if not math.isfinite(rmse_weight) or rmse_weight < 0:
            raise ValueError('rmse_weight must be finite and nonnegative')
        self.rmse_weight = rmse_weight
        self.sync_distributed = sync_distributed

    def _world_size(self):
        if self.sync_distributed and dist.is_available() and dist.is_initialized():
            return dist.get_world_size()
        return 1

    @torch.no_grad()
    def batch_normalizers(self, target, valid_mask):
        valid_mask = valid_mask.bool()
        totals = torch.stack((valid_mask.sum(), valid_mask.flatten(1).any(dim=1).sum()))
        if self._world_size() > 1:
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        return totals.clamp_min(1)

    def forward(self, pred, target, valid_mask, normalizers):
        pixel_count, crop_count = normalizers
        error = (pred - target).masked_fill(~valid_mask.bool(), 0)
        dtype = torch.float64 if error.dtype == torch.float64 else torch.float32
        local_loss = error.abs().sum(dtype=dtype) / pixel_count.to(dtype)
        local_loss = local_loss + self.rmse_weight * crop_rmse_sum(pred, target, valid_mask) / crop_count
        world_size = self._world_size()
        if world_size == 1:
            return local_loss
        global_loss = local_loss.detach().clone()
        dist.all_reduce(global_loss, op=dist.ReduceOp.SUM)
        backward_loss = local_loss * world_size
        return backward_loss + (global_loss - backward_loss.detach())


class L1AGLCropRMSELoss(L1AGLLoss):
    def __init__(self, *args, rmse_weight=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        if not math.isfinite(rmse_weight) or rmse_weight < 0:
            raise ValueError('rmse_weight must be finite and nonnegative')
        self.rmse_weight = rmse_weight

    @torch.no_grad()
    def batch_normalizers(self, target, valid_mask, city_indices):
        agl = super().batch_normalizers(target, valid_mask, city_indices)
        crop_count = valid_mask.bool().flatten(1).any(dim=1).sum()
        if self._world_size() > 1:
            dist.all_reduce(crop_count, op=dist.ReduceOp.SUM)
        return agl, crop_count.clamp_min(1)

    def forward(self, pred, target, valid_mask, city_indices, normalizers):
        agl_normalizers, crop_count = normalizers
        local_loss = self._local_loss(pred, target, valid_mask, city_indices, agl_normalizers)
        local_loss = local_loss + self.rmse_weight * crop_rmse_sum(pred, target, valid_mask) / crop_count
        return self._distributed_loss(local_loss)


class L1AGLMagScaleLoss(L1AGLLoss):
    scale_weight = 20.0

    def __init__(self, city_means, agl_weight, mag_city_means, sync_distributed=True, focal=False,
                 height_weights=(1.0, 1.0, 1.0)):
        super().__init__(city_means, agl_weight, sync_distributed=sync_distributed,
                         focal=focal, height_weights=height_weights)
        self.register_buffer('mag_city_means', torch.as_tensor(mag_city_means, dtype=torch.float32))

    def batch_normalizers(self, target, valid_mask, city_indices, mag_target, scale_target):
        agl = super().batch_normalizers(target, valid_mask, city_indices)
        _, mag_weights = self._batch_normalizers(mag_target, valid_mask, city_indices, self.mag_city_means)
        # The training sampler and drop_last give all ranks the same batch size.
        scale_count = scale_target.numel() * self._world_size()
        return agl, mag_weights, scale_count

    def forward(self, pred, target, valid_mask, city_indices, normalizers, mag_target, scale_target):
        agl_normalizers, mag_weights, scale_count = normalizers
        height_loss = self._local_loss(pred['depth'], target, valid_mask, city_indices, agl_normalizers)
        mag_error = (pred['mag'] - mag_target).masked_fill(~valid_mask, 0)
        mag_loss = self._city_squared_error(mag_error.square(), city_indices, mag_weights, height_loss.dtype)
        scale_loss = (pred['scale'] - scale_target).square().sum() / scale_count
        return self._distributed_loss(height_loss + mag_loss + self.scale_weight * scale_loss)


def r2_loss(pred, target):
    eps = 1e-8

    target_mean = torch.mean(target)

    ss_tot = torch.sum((target - target_mean) ** 2)
    ss_res = torch.sum((target - pred) ** 2)

    loss = (ss_res + eps) / (ss_tot + eps)
    return loss


class MSELoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, target, valid_mask):
        valid_mask = valid_mask.detach()
        pred_h = pred[valid_mask]
        gt_h = target[valid_mask]

        if pred_h.numel() == 0:
            return pred_h.sum() * 0.0

        loss = F.mse_loss(pred_h, gt_h)

        return loss


class HeightLoss(nn.Module):
    def __init__(
            self,
            lambda_scale=0.1,
            lambda_angle=0.1,
            depth_beta=1.0,
            scale_beta=0.1,
            eps=1e-6
    ):
        super().__init__()

        self.lambda_scale = lambda_scale
        self.lambda_angle = lambda_angle
        self.depth_beta = depth_beta
        self.scale_beta = scale_beta
        self.eps = eps

    def forward(self, pred, target, valid_mask, return_components=False):
        pred_h = pred["depth"]
        gt_h = target["depth"]

        if valid_mask is not None:
            valid_mask = valid_mask.detach().bool()
            pred_h = pred_h[valid_mask]
            gt_h = gt_h[valid_mask]

        if pred_h.numel() == 0:
            loss_h = pred["depth"].sum() * 0.0
        else:
            loss_h = F.smooth_l1_loss(
                pred_h,
                gt_h,
                beta=self.depth_beta
            )

        pred_scale = pred["scale"]
        gt_scale = torch.log(target["scale"].clamp_min(self.eps))

        loss_scale = F.smooth_l1_loss(
            pred_scale,
            gt_scale,
            beta=self.scale_beta
        )

        pred_angle_vec = pred["angle_vec"]

        gt_angle = target["angle"]
        gt_angle_vec = torch.stack([
            torch.sin(gt_angle),
            torch.cos(gt_angle)
        ], dim=-1)

        gt_angle_vec = F.normalize(gt_angle_vec, p=2, dim=-1, eps=self.eps)
        pred_angle_vec = F.normalize(pred_angle_vec, p=2, dim=-1, eps=self.eps)

        loss_angle = 1.0 - F.cosine_similarity(
            pred_angle_vec,
            gt_angle_vec,
            dim=-1,
            eps=self.eps
        ).mean()

        loss = (
            loss_h
            + self.lambda_scale * loss_scale
            + self.lambda_angle * loss_angle
        )

        if return_components:
            return loss, {
                "depth": loss_h.detach(),
                "scale": loss_scale.detach(),
                "angle": loss_angle.detach(),
            }

        return loss
