import torch
import torch.nn as nn
import torch.nn.functional as F


def spatial_broadcast(slots, resolution):
    batch, count, dim = slots.shape
    height, width = resolution
    slots_vis = slots.view(batch, count, dim, 1, 1).expand(
        batch, count, dim, height, width
    )
    x = torch.linspace(-1, 1, width, device=slots.device)
    y = torch.linspace(-1, 1, height, device=slots.device)
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
    grid = torch.stack([grid_x, grid_y], dim=0).view(1, 1, 2, height, width)
    grid = grid.expand(batch, count, 2, height, width)
    combined = torch.cat([slots_vis, grid], dim=2)
    return combined.view(batch * count, dim + 2, height, width)


class VisionEncoder(nn.Module):
    def __init__(self, start_channels=64, slot_dim=512):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(6, start_channels, 7, stride=2, padding=3),
            nn.GroupNorm(8, start_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc2 = self._make_layer(start_channels, start_channels, stride=2)
        self.enc3 = self._make_layer(start_channels, start_channels, stride=2)
        self.enc4 = self._make_layer(start_channels, start_channels, stride=2)
        self.to_slot_feat = nn.Conv2d(start_channels, slot_dim, 1)

    def _make_layer(self, in_ch, out_ch, stride):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, img1, img2):
        s224 = torch.cat([img1, img2], dim=1)
        s112 = self.enc1(s224)
        s56 = self.enc2(s112)
        s28 = self.enc3(s56)
        s14 = self.enc4(s28)
        return self.to_slot_feat(s14), (s14, s28, s56, s112, s224)


class SlotAttention(nn.Module):
    def __init__(self, num_slots=8, dim=512, iters=3, eval_seed=0):
        super().__init__()
        self.num_slots = num_slots
        self.iters = iters
        self.scale = dim ** -0.5
        self.slots_mu = nn.Parameter(torch.zeros(1, 1, dim))
        self.slots_sigma = nn.Parameter(torch.ones(1, 1, dim))

        rng = torch.Generator(device="cpu").manual_seed(eval_seed)
        self.register_buffer(
            "eval_noise", torch.randn(1, num_slots, dim, generator=rng, device="cpu"),
            persistent=False,
        )

        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.gru = nn.GRUCell(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(inplace=True), nn.Linear(dim, dim))
        self.norm_input = nn.LayerNorm(dim)
        self.norm_slot = nn.LayerNorm(dim)
        self.norm_mlp = nn.LayerNorm(dim)

    def set_eval_noise(self, noise):
        noise = torch.as_tensor(noise, device=self.eval_noise.device, dtype=self.eval_noise.dtype)
        if noise.shape != self.eval_noise.shape:
            raise ValueError(f"Expected slot noise shape {tuple(self.eval_noise.shape)}")
        self.eval_noise.copy_(noise)

    def forward(self, x):
        batch, _, dim = x.shape
        if self.training:
            noise = torch.randn(batch, self.num_slots, dim, device=x.device)
        else:
            noise = self.eval_noise.expand(batch, -1, -1)
        slots = self.slots_mu + self.slots_sigma * noise

        x = self.norm_input(x)
        k, v = self.to_k(x), self.to_v(x)
        for _ in range(self.iters):
            previous = slots
            q = self.to_q(self.norm_slot(slots))
            attn = (torch.einsum("bkd,bnd->bkn", q, k) * self.scale).softmax(dim=1)
            attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-6)
            updates = torch.einsum("bkn,bnd->bkd", attn, v)
            slots = self.gru(updates.reshape(-1, dim), previous.reshape(-1, dim))
            slots = slots.view(batch, self.num_slots, dim)
            slots = slots + self.mlp(self.norm_mlp(slots))
        return slots


class SlotSpatialDecoder(nn.Module):
    def __init__(self, slot_dim=512, hidden_dim=128):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(slot_dim + 2, hidden_dim, 4, stride=2, padding=1),
            nn.GroupNorm(8, hidden_dim), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(hidden_dim, hidden_dim // 2, 4, stride=2, padding=1),
            nn.GroupNorm(8, hidden_dim // 2), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(hidden_dim // 2, hidden_dim // 4, 4, stride=2, padding=1),
            nn.GroupNorm(8, hidden_dim // 4), nn.LeakyReLU(0.2),
            nn.Conv2d(hidden_dim // 4, 4, 3, padding=1),
        )

    def forward(self, slots):
        batch, count, _ = slots.shape
        broadcast = spatial_broadcast(slots, (14, 14))
        decoded = self.decoder(broadcast).view(batch, count, 4, 112, 112)
        slot_feats = decoded[:, :, :3]
        slot_masks = F.softmax(decoded[:, :, 3:], dim=1)
        return (slot_feats * slot_masks).sum(dim=1), slot_masks


class ResidualRefineBlock(nn.Module):
    def __init__(self, in_ch, dilation=2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8, in_ch), nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, in_ch, 3, padding=1),
            nn.GroupNorm(8, in_ch),
        )

    def forward(self, x):
        return F.relu(x + self.conv(x))


class DetailRefinementNetwork(nn.Module):
    def __init__(self, enc_skip_ch=64, out_ch=64):
        super().__init__()
        self.skip_map_112 = nn.Conv2d(enc_skip_ch, 32, 1)
        self.skip_map_224 = nn.Conv2d(6, 16, 1)
        self.layer_112 = nn.Sequential(
            nn.Conv2d(3 + 32, out_ch, 3, padding=1),
            ResidualRefineBlock(out_ch, dilation=2),
            ResidualRefineBlock(out_ch, dilation=1),
        )
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(out_ch, out_ch, 4, stride=2, padding=1),
            nn.GroupNorm(8, out_ch), nn.ReLU(inplace=True),
        )
        self.layer_224 = nn.Sequential(
            nn.Conv2d(out_ch + 16, out_ch, 3, padding=1),
            ResidualRefineBlock(out_ch, dilation=1),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
        )

    def forward(self, recon_112, skips):
        _, _, _, s112, s224 = skips
        x = torch.cat([recon_112, self.skip_map_112(s112)], dim=1)
        x = self.upsample(self.layer_112(x))
        x = torch.cat([x, self.skip_map_224(s224)], dim=1)
        return self.layer_224(x)


class TNet_Visual(nn.Module):
    def __init__(self, eval_slot_seed=0):
        super().__init__()
        self.encoder = VisionEncoder(start_channels=64, slot_dim=512)
        self.slot_attn = SlotAttention(num_slots=8, dim=512, iters=3, eval_seed=eval_slot_seed)
        self.slot_decoder = SlotSpatialDecoder(slot_dim=512, hidden_dim=128)
        self.refinement = DetailRefinementNetwork(enc_skip_ch=64, out_ch=64)
        self.out_conv = nn.Sequential(nn.Conv2d(64, 3, 1), nn.Sigmoid())

    def forward(self, img1, img2):
        slot_in, skips = self.encoder(img1, img2)
        tokens = slot_in.flatten(2).transpose(1, 2)
        slots = self.slot_attn(tokens)
        recon_112, slot_masks = self.slot_decoder(slots)
        output = self.out_conv(self.refinement(recon_112, skips))
        return output, slot_masks