import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class LLoss(nn.Module):
    """
    位置敏感损失：将质心对齐转换为极坐标系下的距离与角度约束
    """

    def __init__(self):
        super(LLoss, self).__init__()
        self.eps = 1e-8

    def forward(self, pred, target):
        B, _, H, W = pred.shape
        device = pred.device

        # 1. 生成归一化坐标网格 [0, 1]
        y_grid, x_grid = torch.meshgrid(
            torch.linspace(0, 1, H, device=device),
            torch.linspace(0, 1, W, device=device),
            indexing='ij'
        )
        x_grid = x_grid.view(1, 1, H, W)
        y_grid = y_grid.view(1, 1, H, W)

        # 2. 计算预测与真值的质心 (Vectorized)
        def get_centroid(mask):
            m_sum = torch.sum(mask, dim=(2, 3), keepdim=True) + self.eps
            cx = torch.sum(mask * x_grid, dim=(2, 3), keepdim=True) / m_sum
            cy = torch.sum(mask * y_grid, dim=(2, 3), keepdim=True) / m_sum
            return cx.view(B), cy.view(B)

        p_cx, p_cy = get_centroid(pred)
        t_cx, t_cy = get_centroid(target)

        # 3. 极坐标转换与损失计算 [cite: 471]
        # 角度损失 (atan2 比 arctan 更稳定)
        p_angle = torch.atan2(p_cy, p_cx + self.eps)
        t_angle = torch.atan2(t_cy, t_cx + self.eps)
        angle_loss = (4.0 / (torch.pi ** 2)) * torch.pow(p_angle - t_angle, 2)

        # 长度损失
        p_len = torch.sqrt(p_cx ** 2 + p_cy ** 2 + self.eps)
        t_len = torch.sqrt(t_cx ** 2 + t_cy ** 2 + self.eps)
        length_loss = (torch.min(p_len, t_len) + self.eps) / (torch.max(p_len, t_len) + self.eps)

        return (1.0 - length_loss + angle_loss).mean()


class SLSIoULoss(nn.Module):
    """
    尺度敏感损失：结合面积惩罚因子(Alpha)与动态样本权重(Beta)
    """

    def __init__(self, warm_epoch=5):
        super(SLSIoULoss, self).__init__()
        self.eps = 1e-8
        self.warm_epoch = warm_epoch
        self.lloss = LLoss()

    def forward(self, pred_logits, target, epoch, with_shape=True):
        pred = torch.sigmoid(pred_logits)

        # 1. 基础统计量计算
        intersection = (pred * target).sum(dim=(1, 2, 3))
        pred_sum = pred.sum(dim=(1, 2, 3))
        target_sum = target.sum(dim=(1, 2, 3))

        # 2. 动态样本权重 (Beta)：解决 Batch 内样本不平衡问题
        beta = target_sum / (target_sum.sum() + self.eps)

        # 3. 基础 Soft-IoU
        iou = (intersection + self.eps) / (pred_sum + target_sum - intersection + self.eps)

        # 4. 阶段性损失逻辑
        if epoch > self.warm_epoch:
            # 开启面积惩罚因子 (Alpha)
            dis = torch.pow((pred_sum - target_sum) / 2, 2)
            alpha = (torch.min(pred_sum, target_sum) + dis + self.eps) / \
                    (torch.max(pred_sum, target_sum) + dis + self.eps)

            siou_loss = alpha * iou
            main_loss = (beta * (1 - siou_loss)).sum()

            if with_shape:
                return main_loss + self.lloss(pred, target)
            return main_loss
        else:
            # 热身阶段仅计算基础 IoU
            return (beta * (1 - iou)).sum()


class Criterion(nn.Module):
    """
    总损失函数：融合 BCE 与 SLS-IoU
    """

    def __init__(self, warm_epoch=5):
        super(Criterion, self).__init__()
        self.sls_iou = SLSIoULoss(warm_epoch=warm_epoch)
        # 标准 BCE，不使用硬编码权重以增强泛化性
        self.bce = nn.BCEWithLogitsLoss()

    def _cal_single_loss(self, pred, target, epoch):
        l_bce = self.bce(pred, target)
        l_sls = self.sls_iou(pred, target, epoch)
        return l_bce + l_sls

    def forward(self, preds, target, epoch):
        if isinstance(preds, (list, tuple)):
            
            weights = [1.0, 0.5, 0.25]
            total_loss = 0.0
            for i, p in enumerate(preds):
                # 动态尺寸对齐
                if p.shape[-2:] != target.shape[-2:]:
                    curr_t = F.interpolate(target, size=p.shape[-2:], mode='nearest')
                else:
                    curr_t = target
                total_loss += self._cal_single_loss(p, curr_t, epoch) * weights[i]
            return total_loss

        return self._cal_single_loss(preds, target, epoch)