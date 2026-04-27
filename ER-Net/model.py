import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft

# =========================================================
# 1. 辅助注意力组件：Global_Local_Attention (GLA)
# =========================================================
class Global_Local_Attention(nn.Module):

    def __init__(self, in_c, out_c):
        super().__init__()
        self.global_branch = nn.Conv2d(in_c, in_c, 5, padding=4, dilation=2, groups=in_c)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, in_c // 16)
        self.shared_conv = nn.Sequential(nn.Conv2d(in_c, mip, 1), nn.BatchNorm2d(mip), nn.SiLU())
        self.conv_h = nn.Conv2d(mip, out_c, 1)
        self.conv_w = nn.Conv2d(mip, out_c, 1)

    def forward(self, x):
        g_feat = self.global_branch(x)
        n, c, h, w = x.size()
        x_h = self.pool_h(g_feat)
        x_w = self.pool_w(g_feat).permute(0, 1, 3, 2)
        y = self.shared_conv(torch.cat([x_h, x_w], dim=2))
        h_feat, w_feat = torch.split(y, [h, w], dim=2)
        return x * self.conv_h(h_feat).sigmoid() * self.conv_w(w_feat.permute(0, 1, 3, 2)).sigmoid()


# =========================================================
# 2. 频谱纯化模块：SPM (Spectral Purification Module)
# =========================================================
class Spectral_Purification_Module(nn.Module):
    def __init__(self, dim):
        super(Spectral_Purification_Module, self).__init__()
        self.freq_gate = nn.Sequential(
            nn.Conv2d(dim, dim // 4, 1),
            nn.SiLU(),
            nn.Conv2d(dim // 4, dim, 1),
            nn.Sigmoid()
        )
        self.complex_weight = nn.Parameter(torch.randn(dim, 1, 1, 2) * 0.02)
        self.raw_refine = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        res = self.raw_refine(x)
        x_fft = torch.fft.rfftn(x, dim=(-2, -1), norm='ortho')
        weight = torch.view_as_complex(self.complex_weight)
        x_fft = x_fft * weight
        x_ifft = torch.fft.irfftn(x_fft, s=(H, W), dim=(-2, -1), norm='ortho')
        gate = self.freq_gate(x)
        return res + x_ifft * gate


# =========================================================
# 3. 边缘感知基础块：ER_Block
# =========================================================
class ER_Block(nn.Module):

    def __init__(self, in_c, out_c):
        super(ER_Block, self).__init__()
        self.proj = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()
        self.edge_aware_1 = nn.Sequential(
            nn.Conv2d(out_c, out_c, 3, padding=1, groups=out_c, bias=False),
            nn.BatchNorm2d(out_c), nn.SiLU()
        )
        self.edge_aware_2 = nn.Sequential(
            nn.Conv2d(out_c, out_c, 3, padding=2, dilation=2, groups=out_c, bias=False),
            nn.BatchNorm2d(out_c), nn.SiLU()
        )
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_c * 2, out_c, 1),
            nn.Sigmoid()
        )
        self.fuse_conv = nn.Conv2d(out_c * 2, out_c, 1)
        self.gla = Global_Local_Attention(out_c, out_c)
        self.shortcut = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()
        self.gamma = nn.Parameter(torch.ones(1) * 0.01)

    def forward(self, x):
        res = self.shortcut(x)
        x_proj = self.proj(x)
        g1, g2 = self.edge_aware_1(x_proj), self.edge_aware_2(x_proj)
        cat_feat = torch.cat([g1, g2], dim=1)
        att = self.gate(cat_feat)
        fused = self.fuse_conv(cat_feat * att.repeat(1, 2, 1, 1))
        out = self.gla(fused)
        return F.silu(res + self.gamma * out)


# =========================================================
# 4. 演化修复单元与残差协同融合 (ERU & RSF)
# =========================================================
class Evolutionary_Refinement_Unit(nn.Module):

    def __init__(self, size=5):
        super().__init__()
        self.size, self.center = size, size // 2

    def get_batch_kernels(self, orders, sigmas, device):
        B = orders.shape[0]
        y, x = torch.meshgrid(torch.arange(self.size, device=device) - self.center,
                              torch.arange(self.size, device=device) - self.center, indexing='ij')
        dist = torch.sqrt(x ** 2 + y ** 2).unsqueeze(0).unsqueeze(0)
        dist_mask = (dist > 0) & (dist <= self.center)
        orders, sigmas = orders.view(B, 1, 1, 1), sigmas.view(B, 1, 1, 1)
        kernel = torch.zeros((B, 1, self.size, self.size), device=device)
        kernel[:, :, self.center, self.center] = 1.0
        coeff = (orders * (orders - 1)) / (dist + 1e-7)
        decay = torch.exp(-dist ** 2 / (2 * sigmas ** 2 + 1e-8))
        sign = ((-1) ** dist.floor())
        val = coeff * sign * decay
        kernel = torch.where(dist_mask.expand(B, 1, -1, -1), val, kernel)
        return kernel / (torch.abs(kernel).sum(dim=(2, 3), keepdim=True) + 1e-8)

    def adaptive_signal_rectifier(self, x, tau, alpha):

        return x * torch.sigmoid(alpha * (torch.abs(x) - tau))


class Residual_Synergistic_Fusion(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.p_refine = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.s_refine = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)


        self.verification_gate = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1),
            nn.BatchNorm2d(dim),
            nn.SiLU(),
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim),
            nn.Conv2d(dim, 1, 1),
            nn.Sigmoid()
        )


        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // 4, 1),
            nn.SiLU(),
            nn.Conv2d(dim // 4, dim, 1),
            nn.Sigmoid()
        )
        self.out_conv = nn.Conv2d(dim, dim, 1)

    def forward(self, f_p, f_s):
        fp = self.p_refine(f_p)
        fs = self.s_refine(f_s)


        innovation = fp - fs
        spatial_mask = self.verification_gate(torch.cat([fp, fs], dim=1))
        channel_conf = self.channel_gate(fp * fs)


        f_verified = fs + spatial_mask * innovation * channel_conf
        return self.out_conv(f_verified)


# =========================================================
# 5. 尺度校准桥：SCB (Scale Calibration Bridge)
# =========================================================
class Scale_Calibration_Bridge(nn.Module):

    def __init__(self, c_e2, c_e3):
        super().__init__()
        in_c = c_e2 + c_e3
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_c, in_c // 4, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(in_c // 4, in_c, 1, bias=False),
            nn.Sigmoid()
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(in_c, c_e3, 1, bias=False),
            nn.BatchNorm2d(c_e3),
            nn.SiLU()
        )

    def forward(self, f_e2, f_e3):
        concat = torch.cat([f_e2, f_e3], dim=1)
        att_weights = self.channel_attention(concat)
        weighted_concat = concat * att_weights
        return self.fusion(weighted_concat)


# =========================================================
# 6. 演化修复中枢：ER_Hub (Evolutionary Refinement Hub)
# =========================================================
class ER_Hub(nn.Module):

    def __init__(self, c_e2, c_e3, c_deep, depth=3):
        super().__init__()
        self.depth = depth
        self.eru = Evolutionary_Refinement_Unit()
        self.perceiver = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 5), nn.Sigmoid())
        self.scale_calibration = Scale_Calibration_Bridge(c_e2, c_e3)
        self.phy_norm, self.phy_refine = nn.InstanceNorm2d(c_e3), nn.Conv2d(c_e3, c_e3, 3, padding=1)
        self.sem_refine = nn.Conv2d(c_deep, c_e3, 1)
        self.fusion = Residual_Synergistic_Fusion(c_e3)

    def _get_scene_descriptor(self, x):

        B = x.shape[0]
        mu, std = x.mean(dim=(2, 3), keepdim=True), x.std(dim=(2, 3), keepdim=True)
        peak = x.view(B, -1).max(dim=1)[0].view(-1, 1, 1, 1)
        cv = std / (mu + 1e-6)
        sparsity = torch.mean(torch.abs(x - mu)) / (peak + 1e-6)
        offset = mu
        return torch.cat([mu, std, peak, cv, sparsity, offset], dim=1).flatten(1)

    def forward(self, f_e2, f_e3, f_deep, x_raw):
        B, _, H, W = f_e3.shape
        x_low = F.interpolate(x_raw, size=(H, W), mode='bilinear', align_corners=True)
        params = self.perceiver(self._get_scene_descriptor(x_low))

        f_e2_down = F.interpolate(f_e2, size=(H, W), mode='bilinear', align_corners=True)
        f_aligned = self.scale_calibration(f_e2_down, f_e3)


        bg, t_phy, velocity = F.avg_pool2d(F.pad(x_low, [7] * 4, 'reflect'), 15, stride=1), torch.zeros_like(x_low), torch.zeros_like(x_low)
        m_coeff = (params[:, 4] * 0.4 + 0.5).view(B, 1, 1, 1)
        kernels = self.eru.get_batch_kernels(params[:, 0] * 0.5 + 0.25, params[:, 1] * 1.5 + 0.5, x_raw.device)
        taus, alphas = (params[:, 2] * 0.05).view(B, 1, 1, 1), (params[:, 3] * 15.0 + 10.0).view(B, 1, 1, 1)

        for _ in range(self.depth):
            t_pre = t_phy + m_coeff * velocity
            mom = F.conv2d((x_low - bg - t_pre).reshape(1, B, H, W), kernels, padding=2, groups=B).reshape(B, 1, H, W)
            new_t = self.eru.adaptive_signal_rectifier(t_pre + mom, taus, alphas)
            velocity, t_phy = new_t - t_phy, new_t
            bg = F.avg_pool2d(F.pad(x_low - t_phy, [5] * 4, 'reflect'), 11, stride=1)


        f_p = self.phy_refine(self.phy_norm(f_aligned * (1.0 + t_phy)))
        f_s = self.sem_refine(F.interpolate(f_deep, size=(H, W), mode='bilinear', align_corners=True))
        return self.fusion(f_p, f_s)


# =========================================================
# 7. 主架构：ER_Net (Evolutionary Refinement Network)
# =========================================================
class ER_Net(nn.Module):

    def __init__(self, n_channels=1, n_classes=1, base_c=64):
        super(ER_Net, self).__init__()
        c = [base_c, base_c * 2, base_c * 4]

        def make_encoder_layer(in_c, out_c, num_blocks, use_purify=True):
            layers = [ER_Block(in_c, out_c)]
            for _ in range(1, num_blocks):
                layers.append(ER_Block(out_c, out_c))
            if use_purify:
                layers.append(Spectral_Purification_Module(out_c))
            return nn.Sequential(*layers)

        def make_decoder_layer(in_c, out_c, num_blocks):
            layers = [ER_Block(in_c, out_c)]
            for _ in range(1, num_blocks):
                layers.append(ER_Block(out_c, out_c))
            return nn.Sequential(*layers)


        self.e1 = make_encoder_layer(n_channels, c[0], 2, use_purify=False)
        self.down1 = nn.PixelUnshuffle(2)


        self.e2 = make_encoder_layer(c[0] * 4, c[1], 2, use_purify=True)
        self.down2 = nn.PixelUnshuffle(2)
        self.e3 = make_encoder_layer(c[1] * 4, c[2], 3, use_purify=True)
        self.down3 = nn.PixelUnshuffle(2)


        self.hub = ER_Hub(c[1], c[2], c[2] * 4)


        self.up3 = nn.PixelShuffle(2)
        self.dec3 = make_decoder_layer(c[2] + c[2], c[2], 3)
        self.up2 = nn.PixelShuffle(2)
        self.dec2 = make_decoder_layer(c[2] // 4 + c[1], c[1], 2)
        self.up1 = nn.PixelShuffle(2)
        self.dec1 = make_decoder_layer(c[1] // 4 + c[0], c[0], 2)

        self.head = nn.Conv2d(c[0], n_classes, 1)

    def forward(self, x):

        f1 = self.e1(x)
        f2 = self.e2(self.down1(f1))
        f3 = self.e3(self.down2(f2))
        f4 = self.down3(f3)


        central = self.hub(f2, f3, f4, x)


        d3 = self.dec3(torch.cat([central, f3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), f2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), f1], dim=1))

        return self.head(d1)


# =========================================================
# 8. 运行测试
# =========================================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ER_Net(base_c=64).to(device)
    dummy_input = torch.randn(2, 1, 256, 256).to(device)

    print(f"--- ER-Net: Evolutionary Refinement Network for ISTD ---")
    print(f"Components: SPM + ER-Hub (ERU / SCB / RSF)")
    print(f"Total Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.3f} M")

    with torch.no_grad():
        output = model(dummy_input)

    print(f"Output Shape: {output.shape}")