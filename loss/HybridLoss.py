import torch
import torch.nn as nn
import torch.nn.functional as F


class SSIMLoss(nn.Module):
    def __init__(self, window_size=11, size_average=True, channel=3):
        super().__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = channel
        self.register_buffer("window", self.create_window(window_size, channel))

    def gaussian(self, window_size, sigma):
        positions = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        gauss = torch.exp(-(positions ** 2) / (2 * sigma ** 2))
        return gauss / gauss.sum()

    def create_window(self, window_size, channel):
        window_1d = self.gaussian(window_size, 1.5).unsqueeze(1)
        window_2d = window_1d.mm(window_1d.t()).unsqueeze(0).unsqueeze(0)
        return window_2d.expand(channel, 1, window_size, window_size).contiguous()

    def forward(self, img1, img2):
        channel = img1.shape[1]
        if channel != self.channel:
            self.window = self.create_window(self.window_size, channel).to(img1)
            self.channel = channel

        window = self.window.to(img1)
        padding = self.window_size // 2
        mu1 = F.conv2d(img1, window, padding=padding, groups=channel)
        mu2 = F.conv2d(img2, window, padding=padding, groups=channel)
        mu1_sq, mu2_sq = mu1.square(), mu2.square()
        mu1_mu2 = mu1 * mu2

        sigma1_sq = (F.conv2d(img1 * img1, window, padding=padding, groups=channel) - mu1_sq).clamp_min(0)
        sigma2_sq = (F.conv2d(img2 * img2, window, padding=padding, groups=channel) - mu2_sq).clamp_min(0)
        sigma12 = F.conv2d(img1 * img2, window, padding=padding, groups=channel) - mu1_mu2

        c1, c2 = 0.01 ** 2, 0.03 ** 2
        numerator = (2 * mu1_mu2 + c1) * (2 * sigma12 + c2)
        denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-8
        ssim_map = numerator / denominator

        if torch.isnan(ssim_map).any():
            return torch.tensor(0.0, device=img1.device, requires_grad=True)
        if self.size_average:
            return 1 - ssim_map.mean()
        return 1 - ssim_map.mean(dim=(1, 2, 3))


class GDLLoss(nn.Module):
    def __init__(self, p=1):
        super().__init__()
        self.p = p

    def forward(self, gen_frames, gt_frames):
        gen_dx = (gen_frames[:, :, 1:, :] - gen_frames[:, :, :-1, :]).abs()
        gt_dx = (gt_frames[:, :, 1:, :] - gt_frames[:, :, :-1, :]).abs()
        gen_dy = (gen_frames[:, :, :, 1:] - gen_frames[:, :, :, :-1]).abs()
        gt_dy = (gt_frames[:, :, :, 1:] - gt_frames[:, :, :, :-1]).abs()
        grad_diff_x = (gen_dx - gt_dx).abs().pow(self.p)
        grad_diff_y = (gen_dy - gt_dy).abs().pow(self.p)
        return grad_diff_x.mean() + grad_diff_y.mean()


class HybridLoss(nn.Module):
    def __init__(self, w_l1=1.0, w_ssim=0.5, w_gdl=0.1):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.ssim = SSIMLoss()
        self.gdl = GDLLoss()
        self.w_l1 = w_l1
        self.w_ssim = w_ssim
        self.w_gdl = w_gdl

    def forward(self, pred, target):
        loss_l1 = self.l1(pred, target)
        loss_ssim = self.ssim(pred, target)
        loss_gdl = self.gdl(pred, target)
        return self.w_l1 * loss_l1 + self.w_ssim * loss_ssim + self.w_gdl * loss_gdl