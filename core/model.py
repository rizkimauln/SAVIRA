"""Arsitektur RRDBNet dan utilitas inferensi super-resolusi 4x untuk aplikasi SAVIRA."""

from typing import Callable, Optional
import io
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter

SCALE = 4
SUPERSAMPLE_SIZE = 512
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_DIR = os.path.join(BASE_DIR, "Model_Checkpoints")
PRETRAINED_DIR = os.path.join(BASE_DIR, "Pretrained_Weights")
EVALUATION_DIR = os.path.join(BASE_DIR, "Evaluation_Results")
INFERENCE_DIR = os.path.join(BASE_DIR, "Inference_Outputs")

FINAL_KEY = "SAVIRA Akhir (Utama)"
PRETRAINED_KEY = "ESRGAN Pra-Latih"

# Daftar bobot model sesuai struktur direktori formal
CHECKPOINTS = {
    FINAL_KEY: {
        "path": os.path.join(CHECKPOINT_DIR, "final_model.pth"),
        "desc": "Model akhir SAVIRA terkalibrasi (Alpha 0.90 · LPIPS 0.4351 · Ketajaman 75.3%).",
    },
    "SAVIRA Hasil Latih (EMA)": {
        "path": os.path.join(CHECKPOINT_DIR, "adversarial_model.pth"),
        "desc": "Generator EMA hasil pelatihan Blind Real-ESRGAN satu tahap (Ketajaman 77.5%).",
    },
    PRETRAINED_KEY: {
        "path": os.path.join(PRETRAINED_DIR, "pretrained_model.pth"),
        "desc": "Bobot dasar Real-ESRGAN x4plus resmi sebagai pembanding (Ketajaman 47.9%).",
    },
}


# Blok padat residual dasar
class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


# Modul komposit RRDB
class RRDB(nn.Module):
    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb3(self.rdb2(self.rdb1(x)))
        return out * 0.2 + x


# Arsitektur utama Generator RRDBNet
class RRDBNet(nn.Module):
    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        num_feat: int = 64,
        num_block: int = 23,
        num_grow_ch: int = 32,
    ):
        super().__init__()
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


# Modul penajaman referensi Unsharp Masking (identik dengan notebook)
class USMSharp(nn.Module):
    def __init__(self, radius: int = 8, sigma: float = 1.3):
        super().__init__()
        ksize = radius * 2 + 1
        coords = torch.arange(ksize, dtype=torch.float32) - radius
        g1d = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
        g1d = g1d / g1d.sum()
        g2d = (g1d.unsqueeze(1) * g1d.unsqueeze(0)).view(1, 1, ksize, ksize)
        self.pad = radius
        self.register_buffer("kernel", g2d.repeat(3, 1, 1, 1))

    @torch.no_grad()
    def forward(self, img: torch.Tensor, weight: float = 0.45, threshold: float = 7.0 / 255.0) -> torch.Tensor:
        padded = F.pad(img, (self.pad, self.pad, self.pad, self.pad), mode="reflect")
        blur = F.conv2d(padded, self.kernel, groups=3)
        residual = img - blur
        mask = (torch.abs(residual) > threshold).float()
        soft_mask = F.conv2d(
            F.pad(mask, (self.pad, self.pad, self.pad, self.pad), mode="reflect"),
            self.kernel,
            groups=3,
        )
        sharp = (img + weight * residual).clamp(0.0, 1.0)
        return soft_mask * sharp + (1.0 - soft_mask) * img


_USM_REF = USMSharp(radius=8, sigma=1.3).eval()


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def available_checkpoints() -> dict:
    return {k: v for k, v in CHECKPOINTS.items() if os.path.exists(v["path"])}


def load_state(name: str) -> dict:
    """Pembacaan kamus parameter dari berkas bobot model."""
    raw = torch.load(CHECKPOINTS[name]["path"], map_location="cpu", weights_only=True)
    return raw.get("params_ema", raw.get("params", raw)) if isinstance(raw, dict) else raw


def load_model(name: str, device: Optional[torch.device] = None) -> RRDBNet:
    """Inisialisasi model murni sesuai bobot tersimpan tanpa modifikasi tambahan."""
    device = device or get_device()
    state = load_state(name)
    model = RRDBNet()
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    arr = (t.clamp(0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def compute_edge_strength(rgb_np: np.ndarray) -> float:
    """Pengukuran kekuatan gradien tepi (identik dengan notebook)."""
    luma = 0.299 * rgb_np[:, :, 0] + 0.587 * rgb_np[:, :, 1] + 0.114 * rgb_np[:, :, 2]
    dx = np.abs(luma[:, 1:] - luma[:, :-1]).mean()
    dy = np.abs(luma[1:, :] - luma[:-1, :]).mean()
    return float(dx + dy)


# Perhitungan posisi awal tiap blok ubin
def _tile_starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] != length - tile:
        positions.append(length - tile)
    return positions


# Jendela bobot perataan tepi dua dimensi
def _build_feather_window(h: int, w: int, overlap_hr: int, win_device: torch.device) -> torch.Tensor:
    wy = torch.ones(h, dtype=torch.float32, device=win_device)
    wx = torch.ones(w, dtype=torch.float32, device=win_device)
    ramp_y = min(overlap_hr, h // 2)
    ramp_x = min(overlap_hr, w // 2)
    if ramp_y > 1:
        taper_y = torch.linspace(0.05, 1.0, ramp_y, device=win_device)
        wy[:ramp_y] = taper_y
        wy[-ramp_y:] = taper_y.flip(0)
    if ramp_x > 1:
        taper_x = torch.linspace(0.05, 1.0, ramp_x, device=win_device)
        wx[:ramp_x] = taper_x
        wx[-ramp_x:] = taper_x.flip(0)
    return (wy.unsqueeze(1) * wx.unsqueeze(0)).unsqueeze(0).unsqueeze(0)


@torch.no_grad()
def enhance_image_tiled(
    model: nn.Module,
    pil_img: Image.Image,
    tile_size: int = 256,
    overlap: int = 32,
    progress: Optional[Callable[[int, int], None]] = None,
) -> Image.Image:
    """Inferensi murni RRDBNet 4x (identik dengan notebook tanpa pra-filter atau pasca-filter)."""
    device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    img_t = pil_to_tensor(pil_img).to(device)
    _, _, h, w = img_t.shape

    if h <= tile_size and w <= tile_size:
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            sr = model(img_t).float().clamp(0.0, 1.0)
        if progress:
            progress(1, 1)
        return tensor_to_pil(sr)

    eff_h, eff_w = min(tile_size, h), min(tile_size, w)
    stride_y = max(1, eff_h - overlap)
    stride_x = max(1, eff_w - overlap)

    ys = _tile_starts(h, eff_h, stride_y)
    xs = _tile_starts(w, eff_w, stride_x)

    canvas = torch.zeros((1, 3, h * SCALE, w * SCALE), dtype=torch.float32, device=device)
    weights = torch.zeros((1, 1, h * SCALE, w * SCALE), dtype=torch.float32, device=device)
    window = _build_feather_window(eff_h * SCALE, eff_w * SCALE, overlap * SCALE, device)

    total, done = len(ys) * len(xs), 0
    for y0 in ys:
        for x0 in xs:
            patch = img_t[:, :, y0:y0 + eff_h, x0:x0 + eff_w]
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                sr_patch = model(patch).float().clamp(0.0, 1.0)

            oy0, oy1 = y0 * SCALE, (y0 + eff_h) * SCALE
            ox0, ox1 = x0 * SCALE, (x0 + eff_w) * SCALE
            canvas[:, :, oy0:oy1, ox0:ox1] += sr_patch * window
            weights[:, :, oy0:oy1, ox0:ox1] += window

            done += 1
            if progress:
                progress(done, total)

    merged = (canvas / weights.clamp_min(1e-6)).clamp(0.0, 1.0)
    return tensor_to_pil(merged)


def _jpeg_roundtrip(pil_img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    out = Image.open(buf).convert("RGB")
    out.load()
    return out


def dehaze_satellite_rgb(pil_img: Image.Image) -> Image.Image:
    """Koreksi kabut atmosfer penjaga kromatisitas (identik dengan notebook)."""
    arr = np.asarray(pil_img, dtype=np.float32)
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    valid = luma[luma > 6.0]
    if valid.size < 64:
        return pil_img
    lo, hi = np.percentile(valid, [1.5, 98.5])
    span = max(float(hi - lo), 75.0)
    gain = min(248.0 / span, 1.32)
    stretched = np.clip((arr - float(lo) * 0.85) * gain + 3.0, 0.0, 255.0)
    blended = np.clip(0.65 * stretched + 0.35 * arr, 0.0, 255.0).round().astype(np.uint8)
    return Image.fromarray(blended)


def prepare_crisp_hr(raw_pil: Image.Image, max_side: int = SUPERSAMPLE_SIZE) -> Image.Image:
    """Pemadatan Lanczos dan koreksi kabut atmosfer tanpa pemotongan tengah."""
    w, h = raw_pil.size
    if max(w, h) > max_side:
        scale_r = max_side / float(max(w, h))
        nw = max(SCALE * 4, int(round(w * scale_r)))
        nh = max(SCALE * 4, int(round(h * scale_r)))
        hr = raw_pil.resize((nw, nh), Image.Resampling.LANCZOS)
    else:
        hr = raw_pil

    w2 = max(SCALE, (hr.width // SCALE) * SCALE)
    h2 = max(SCALE, (hr.height // SCALE) * SCALE)
    if (w2, h2) != hr.size:
        hr = hr.crop((0, 0, w2, h2))
    return dehaze_satellite_rgb(hr)


def build_crisp_reference(hr_crop: Image.Image) -> Image.Image:
    """Pembentukan referensi Crisp HR dengan USM weight=0.45 (identik dengan Cell 20 notebook)."""
    hr_t = pil_to_tensor(hr_crop)
    ref_t = _USM_REF(hr_t, weight=0.45)
    return tensor_to_pil(ref_t)


def degrade_for_evaluation(hr_crop: Image.Image) -> Image.Image:
    """Degradasi sampel uji yang identik 100% dengan fungsi degrade_realistic_eval di notebook."""
    lr_w, lr_h = hr_crop.width // SCALE, hr_crop.height // SCALE
    blurred = hr_crop.filter(ImageFilter.GaussianBlur(radius=0.75))
    down = blurred.resize((lr_w, lr_h), Image.Resampling.BILINEAR)
    return _jpeg_roundtrip(down, quality=78)
