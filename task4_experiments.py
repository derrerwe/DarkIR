"""任务4评测工具：成对数据指标计算与真实照片视觉对照。

成对评测会记录逐图 PSNR/SSIM 和图像级均值。真实照片模式生成 DarkIR、Gamma、
CLAHE 对照图及局部放大图；没有参考图时不计算全参考指标。
"""
from __future__ import annotations

import argparse
import csv
from importlib.metadata import version
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from pytorch_msssim import ssim

from archs.DarkIR import DarkIR
from options.options import parse

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def load_model(config_path: Path, weights_path: Path, device: torch.device) -> DarkIR:
    opt = parse(str(config_path))
    net = opt["network"]
    model = DarkIR(
        img_channel=net.get("img_channels", 3),
        width=net.get("width", 32),
        middle_blk_num_enc=net.get("middle_blk_num_enc", 2),
        middle_blk_num_dec=net.get("middle_blk_num_dec", 2),
        enc_blk_nums=net.get("enc_blk_nums", [1, 2, 3]),
        dec_blk_nums=net.get("dec_blk_nums", [3, 1, 1]),
        dilations=net.get("dilations", [1, 4, 9]),
        extra_depth_wise=net.get("extra_depth_wise", True),
    )
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "params", "state_dict", "net"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise ValueError("无法从权重文件中读取 state_dict")
    state = {str(k).removeprefix("module."): v for k, v in checkpoint.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


@torch.inference_mode()
def infer_tensor(model: DarkIR, image: Image.Image, device: torch.device, max_side: int = 0) -> torch.Tensor:
    source = image.convert("RGB")
    if max_side > 0 and max(source.size) > max_side:
        ratio = max_side / max(source.size)
        size = (max(1, round(source.width * ratio)), max(1, round(source.height * ratio)))
        source = source.resize(size, Image.Resampling.LANCZOS)
    return model(image_tensor(source, device)).float()


def prediction_image(prediction: torch.Tensor) -> Image.Image:
    out = prediction.squeeze(0).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(np.uint8(np.clip(out, 0, 1) * 255 + 0.5))


def infer(model: DarkIR, image: Image.Image, device: torch.device, max_side: int = 0) -> Image.Image:
    result = prediction_image(infer_tensor(model, image, device, max_side))
    if result.size != image.size:
        result = result.resize(image.size, Image.Resampling.LANCZOS)
    return result


def make_baselines(image: Image.Image, gamma: float) -> tuple[Image.Image, Image.Image]:
    rgb = np.asarray(image.convert("RGB"))
    gamma_img = np.uint8(np.clip((rgb.astype(np.float32) / 255.0) ** gamma, 0, 1) * 255 + 0.5)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    light, a, b = cv2.split(lab)
    light = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(light)
    clahe = cv2.cvtColor(cv2.merge((light, a, b)), cv2.COLOR_LAB2RGB)
    return Image.fromarray(gamma_img), Image.fromarray(clahe)


def image_tensor(image: Image.Image, device: torch.device) -> torch.Tensor:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def discover_pair_dirs(root: Path) -> tuple[Path, Path]:
    low_names = {"low", "input", "inputs", "lq"}
    gt_names = {"normal", "gt", "groundtruth", "ground_truth", "target", "targets", "hq"}
    candidates = [root, *[p for p in root.rglob("*") if p.is_dir()]]
    for parent in candidates:
        dirs = {p.name.casefold(): p for p in parent.iterdir() if p.is_dir()}
        low = next((dirs[k] for k in low_names if k in dirs), None)
        gt = next((dirs[k] for k in gt_names if k in dirs), None)
        if low and gt:
            return low, gt
    raise FileNotFoundError(f"未在 {root} 下找到 Low/Normal 或 input/GT 成对目录")


def index_images(folder: Path) -> dict[str, Path]:
    items: dict[str, Path] = {}
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.casefold() in IMAGE_EXTS:
            key = path.stem.casefold()
            if key in items:
                raise ValueError(f"同一目录下存在重名图像主文件名：{items[key]} 与 {path}")
            items[key] = path
    return items


def pairing_candidates(stem: str) -> set[str]:
    key = stem.casefold()
    candidates = {key}
    for prefix in ("r", "low", "normal", "input", "gt"):
        if key.startswith(prefix) and len(key) > len(prefix):
            candidates.add(key[len(prefix):])
    return candidates


def contact_sheet(rows: list[tuple[str, list[Image.Image]]], labels: list[str], path: Path) -> None:
    if not rows:
        return
    cell_w, cell_h, header_h, label_h = 320, 220, 36, 28
    sheet = Image.new("RGB", (cell_w * len(labels), (cell_h + label_h) * len(rows) + header_h), "white")
    draw = ImageDraw.Draw(sheet)
    for col, label in enumerate(labels):
        draw.text((col * cell_w + 8, 9), label, fill="#20242b")
    for row_i, (name, images) in enumerate(rows):
        y = header_h + row_i * (cell_h + label_h)
        draw.text((8, y + cell_h + 5), name, fill="#20242b")
        for col, image in enumerate(images):
            thumb = image.convert("RGB").copy()
            thumb.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
            x = col * cell_w + (cell_w - thumb.width) // 2
            yy = y + (cell_h - thumb.height) // 2
            sheet.paste(thumb, (x, yy))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=92)


def evaluate_paired(args: argparse.Namespace, model: DarkIR, device: torch.device) -> None:
    root = Path(args.dataset_root)
    low_dir, gt_dir = (Path(args.low_dir), Path(args.gt_dir)) if args.low_dir and args.gt_dir else discover_pair_dirs(root)
    low_map, gt_map = index_images(low_dir), index_images(gt_dir)
    pairs: list[tuple[str, Path, Path]] = []
    used_gt: set[str] = set()
    for low_key, low_path in low_map.items():
        matches = pairing_candidates(low_key) & gt_map.keys()
        matches -= used_gt
        if len(matches) == 1:
            gt_key = next(iter(matches))
            used_gt.add(gt_key)
            pairs.append((low_key, low_path, gt_map[gt_key]))
    pairs.sort(key=lambda item: item[0])
    if not pairs:
        raise ValueError(f"没有按文件名匹配到成对图片：{low_dir} / {gt_dir}")
    missing_gt, missing_low = len(low_map) - len(pairs), len(gt_map) - len(pairs)
    if missing_gt or missing_low:
        print(f"提示：跳过未配对文件，暗图缺参考={missing_gt}，参考图缺暗图={missing_low}")
    output = Path(args.output_dir)
    restored_dir = output / "darkir_outputs"
    restored_dir.mkdir(parents=True, exist_ok=True)
    records = []
    rank_rows: list[tuple[float, Path, Path, Path]] = []
    for key, low_path, gt_path in pairs:
        low = Image.open(low_path).convert("RGB")
        gt = Image.open(gt_path).convert("RGB")
        if low.size != gt.size:
            raise ValueError(f"配对分辨率不同：{low_path} {low.size} / {gt_path} {gt.size}")
        pred_t = infer_tensor(model, low, device, args.max_side)
        gt_t = image_tensor(gt, device)
        if pred_t.shape[-2:] != gt_t.shape[-2:] and args.max_side and max(low.size) > args.max_side:
            pred_t = torch.nn.functional.interpolate(
                pred_t, size=gt_t.shape[-2:], mode="bilinear", align_corners=False
            )
        if pred_t.shape != gt_t.shape:
            raise ValueError(f"{low_path}: prediction shape {pred_t.shape}, reference shape {gt_t.shape}")
        mse = torch.mean((pred_t - gt_t) ** 2).item()
        psnr = float("inf") if mse == 0 else 20 * math.log10(1.0 / math.sqrt(mse))
        ssim_value = float(ssim(pred_t, gt_t, data_range=1.0, size_average=True).item())
        records.append({"filename": low_path.name, "reference_filename": gt_path.name, "psnr_db": psnr, "ssim": ssim_value, "width": low.width, "height": low.height})
        restored_path = restored_dir / low_path.name
        prediction_image(pred_t).save(restored_path)
        rank_rows.append((psnr, low_path, restored_path, gt_path))
        print(f"[{len(records)}/{len(pairs)}] {low_path.name}: PSNR={psnr:.4f} dB SSIM={ssim_value:.4f}")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "per_image_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    summary = {
        "dataset": root.parent.name if root.name.casefold() in {"test", "testset"} else root.name,
        "paired_images": len(records),
        "mean_psnr_db": float(np.mean([r["psnr_db"] for r in records])),
        "mean_ssim": float(np.mean([r["ssim"] for r in records])),
        "pairing": "recursive filename-stem match; equal dimensions required",
        "max_side": args.max_side,
        "metric_protocol": (
            "v2: RGB float32, reference normalized by 255, raw prediction without clipping or 8-bit quantization; "
            "input downscale with Pillow Lanczos, output resize with float bilinear (align_corners=False) when needed; "
            "PSNR peak=1, pytorch_msssim.ssim data_range=1; arithmetic mean of per-image scores"
        ),
        "config": args.config,
        "weights": args.weights,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "pillow_version": version("Pillow"),
        "ssim_version": version("pytorch-msssim"),
    }
    with (output / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)
    ranked = sorted(rank_rows, key=lambda row: row[0])
    positions = sorted({0, len(ranked) // 2, len(ranked) - 1})
    examples = []
    for i in positions:
        _, low_path, restored_path, gt_path = ranked[i]
        with Image.open(low_path) as low, Image.open(restored_path) as restored, Image.open(gt_path) as gt:
            examples.append((low_path.name, [image.convert("RGB") for image in (low, restored, gt)]))
    contact_sheet(examples, ["Low-light input", "DarkIR", "Reference"], output / "worst_median_best.jpg")
    print(f"\n完成 {len(records)} 对。均值 PSNR={summary['mean_psnr_db']:.4f} dB，SSIM={summary['mean_ssim']:.4f}")
    print(f"结果目录：{output.resolve()}")


def evaluate_real(args: argparse.Namespace, model: DarkIR, device: torch.device) -> None:
    source = Path(args.real_images)
    files = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.casefold() in IMAGE_EXTS)
    if not files:
        raise FileNotFoundError(f"目录中没有支持的图片：{source}")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, path in enumerate(files, 1):
        image = Image.open(path).convert("RGB")
        gamma, clahe = make_baselines(image, args.gamma)
        restored = infer(model, image, device, args.max_side)
        stem = path.stem
        gamma.save(output / f"{stem}_gamma.png")
        clahe.save(output / f"{stem}_clahe.png")
        restored.save(output / f"{stem}_darkir.png")
        if args.crop:
            x, y, w, h = args.crop
            box = (x, y, min(x + w, image.width), min(y + h, image.height))
        else:
            w, h = max(64, image.width // 3), max(64, image.height // 3)
            box = ((image.width - w) // 2, (image.height - h) // 2,
                   (image.width + w) // 2, (image.height + h) // 2)
        crops = [im.crop(box) for im in (image, gamma, clahe, restored)]
        contact_sheet([(path.name, [image, gamma, clahe, restored])],
                      ["Original", f"Gamma {args.gamma:g}", "CLAHE", "DarkIR"], output / f"{stem}_comparison.jpg")
        contact_sheet([(path.name + " | zoom", crops)],
                      ["Original crop", "Gamma crop", "CLAHE crop", "DarkIR crop"], output / f"{stem}_zoom.jpg")
        rows.append({"filename": path.name, "width": image.width, "height": image.height,
                     "gamma": args.gamma, "crop_xywh": ",".join(map(str, box))})
        print(f"[{i}/{len(files)}] 已保存 {stem} 的 Gamma / CLAHE / DarkIR 对照图")
    with (output / "real_photo_manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("真实照片未提供参考图，因此不计算 PSNR/SSIM。")


def main() -> None:
    parser = argparse.ArgumentParser(description="DarkIR 任务4：公开成对数据评估 / 自拍照片对照")
    parser.add_argument("--config", default="options/test/AllLOL.yml")
    parser.add_argument("--weights", default="models/DarkIR_1k_cr_mt.pt")
    parser.add_argument("--dataset-root", default="data/datasets/LOL-v2/Real_captured/test")
    parser.add_argument("--low-dir", help="暗图目录；省略时自动查找 Low/input")
    parser.add_argument("--gt-dir", help="参考图目录；省略时自动查找 Normal/GT")
    parser.add_argument("--real-images", help="真实照片目录；设置后改为 Gamma/CLAHE/DarkIR 对照模式")
    parser.add_argument("--output-dir", help="默认成对评测输出到 eval_results/task4_v2，实拍对照输出到 eval_results/task4")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--max-side", type=int, default=0, help="0 表示不缩放；正整数限制最长边")
    parser.add_argument("--gamma", type=float, default=0.5, help="Gamma 基线指数；小于1提亮")
    parser.add_argument("--crop", nargs=4, type=int, metavar=("X", "Y", "W", "H"), help="真实照片放大区域，像素坐标")
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = "eval_results/task4" if args.real_images else "eval_results/task4_v2"
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但当前 PyTorch 环境无法使用 CUDA")
    model = load_model(Path(args.config), Path(args.weights), device)
    if args.real_images:
        evaluate_real(args, model, device)
    else:
        evaluate_paired(args, model, device)


if __name__ == "__main__":
    main()
