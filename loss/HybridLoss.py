import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SSIMLoss(nn.Module):
    def __init__(self, window_size=11, size_average=True, channel=3):
        super(SSIMLoss, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = channel
        self.register_buffer('window', self.create_window(window_size, channel))

    def gaussian(self, window_size, sigma):
        gauss = torch.Tensor([torch.exp(-(torch.tensor(x - window_size // 2)**2) / float(2 * sigma**2))
                             for x in range(window_size)])
        return gauss / gauss.sum()

    def create_window(self, window_size, channel):
        _1D_window = self.gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
        return window

    def forward(self, img1, img2):
        (_, channel, _, _) = img1.size()
        if channel != self.channel:
            self.window = self.create_window(self.window_size, channel).to(img1.device)
            self.channel = channel

        mu1 = F.conv2d(img1, self.window, padding=self.window_size // 2, groups=channel)
        mu2 = F.conv2d(img2, self.window, padding=self.window_size // 2, groups=channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = torch.clamp(F.conv2d(img1 * img1, self.window, padding=self.window_size // 2, groups=channel) - mu1_sq, min=0)
        sigma2_sq = torch.clamp(F.conv2d(img2 * img2, self.window, padding=self.window_size // 2, groups=channel) - mu2_sq, min=0)
        sigma12 = F.conv2d(img1 * img2, self.window, padding=self.window_size // 2, groups=channel) - mu1_mu2

        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        eps = 1e-8

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2) + eps)

        if torch.isnan(ssim_map).any():
            return torch.tensor(0.0, device=img1.device, requires_grad=True)

        loss = 1 - ssim_map.mean() if self.size_average else 1 - ssim_map.mean(1).mean(1).mean(1)
        return loss


class GDLLoss(nn.Module):

    def __init__(self, p=1):
        super(GDLLoss, self).__init__()
        self.p = p

    def forward(self, gen_frames, gt_frames):

        gen_dx = torch.abs(gen_frames[:, :, 1:, :] - gen_frames[:, :, :-1, :])
        gt_dx = torch.abs(gt_frames[:, :, 1:, :] - gt_frames[:, :, :-1, :])

        gen_dy = torch.abs(gen_frames[:, :, :, 1:] - gen_frames[:, :, :, :-1])
        gt_dy = torch.abs(gt_frames[:, :, :, 1:] - gt_frames[:, :, :, :-1])

        grad_diff_x = torch.abs(gen_dx - gt_dx) ** self.p
        grad_diff_y = torch.abs(gen_dy - gt_dy) ** self.p

        return torch.mean(grad_diff_x) + torch.mean(grad_diff_y)


class HybridLoss(nn.Module):

    def __init__(self, w_l1=0.1, w_ssim=0.8, w_gdl=0.1):
        super(HybridLoss, self).__init__()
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

        total_loss = (self.w_l1 * loss_l1 +
                      self.w_ssim * loss_ssim +
                      self.w_gdl * loss_gdl)

        return total_loss

