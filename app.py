"""任务5的本地 DarkIR 演示界面。

请在仓库根目录启动。默认只监听本机地址；只有明确修改 --host 时才会改变监听范围。
"""
from __future__ import annotations

import argparse
import csv
import tempfile
import zipfile
from pathlib import Path

import gradio as gr
import torch
from PIL import Image, ImageDraw

from archs.DarkIR import DarkIR
from options.options import parse
from task4_experiments import infer, make_baselines


def load_model(config_path: Path, weights_path: Path, device: torch.device) -> DarkIR:
    if not config_path.is_file():
        raise FileNotFoundError(f"网络配置不存在：{config_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"模型权重不存在：{weights_path}\n请从作者发布的 DarkIR checkpoint 下载并放入 models/。"
        )
    options = parse(str(config_path))
    net = options["network"]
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
        raise ValueError("模型文件中没有可识别的 state_dict")
    state = {str(k).removeprefix("module."): v for k, v in checkpoint.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def make_zoom(state: tuple[Image.Image, Image.Image] | None,
              x_pct: float, y_pct: float, w_pct: float, h_pct: float) -> Image.Image | None:
    if not state:
        return None
    source, restored = state
    width, height = source.size
    x, y = round(x_pct * width), round(y_pct * height)
    crop_w, crop_h = max(16, round(w_pct * width)), max(16, round(h_pct * height))
    x, y = min(x, width - 1), min(y, height - 1)
    box = (x, y, min(x + crop_w, width), min(y + crop_h, height))
    left, right = source.crop(box), restored.crop(box)
    target_w = 640
    target_h = max(1, round(target_w * left.height / left.width))
    left = left.resize((target_w, target_h), Image.Resampling.LANCZOS)
    right = right.resize((target_w, target_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_w * 2, target_h + 34), "white")
    canvas.paste(left, (0, 34))
    canvas.paste(right, (target_w, 34))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), "输入局部", fill="#20242b")
    draw.text((target_w + 12, 10), "DarkIR 局部", fill="#20242b")
    return canvas


def build_demo(model: DarkIR, device: torch.device, max_side: int, gamma: float) -> gr.Blocks:
    def restore(image: Image.Image | None):
        if image is None:
            return None, None, None, None, "请先选择或上传图片。", None
        original = image.convert("RGB")
        gamma_img, clahe_img = make_baselines(original, gamma)
        darkir_img = infer(model, original, device, max_side=max_side)
        scaled_note = "" if not max_side or max(original.size) <= max_side else f"输入最长边缩至 {max_side}px 推理，结果已放回原始尺寸。"
        status = f"完成：{original.width} × {original.height}，设备 {device}{('；' + scaled_note) if scaled_note else ''}。"
        return original, gamma_img, clahe_img, darkir_img, status, (original, darkir_img)

    def restore_batch(files):
        if not files:
            return [], None, "请先选择一张或多张图片。", gr.skip()
        if len(files) > 50:
            status = f"已保留前 50 张图片，移除后 {len(files) - 50} 张。请再次点击「批量运行恢复」开始处理。"
            return [], None, status, files[:50]

        work_dir = Path(tempfile.mkdtemp(prefix="darkir_batch_"))
        root = work_dir / "DarkIR_batch_results"
        folders = {name: root / name for name in ("DarkIR", "Gamma", "CLAHE")}
        for folder in folders.values():
            folder.mkdir(parents=True, exist_ok=True)
        gallery = []
        rows = []
        used_names = set()
        for item in files:
            file_path = Path(getattr(item, "name", item))
            original_name = file_path.name
            stem = file_path.stem
            safe_stem = stem
            index = 2
            while safe_stem.casefold() in used_names:
                safe_stem = f"{stem}_{index}"
                index += 1
            used_names.add(safe_stem.casefold())
            try:
                with Image.open(file_path) as opened:
                    original = opened.convert("RGB")
                gamma_img, clahe_img = make_baselines(original, gamma)
                darkir_img = infer(model, original, device, max_side=max_side)
                out_paths = {
                    "DarkIR": folders["DarkIR"] / f"{safe_stem}_darkir.png",
                    "Gamma": folders["Gamma"] / f"{safe_stem}_gamma.png",
                    "CLAHE": folders["CLAHE"] / f"{safe_stem}_clahe.png",
                }
                darkir_img.save(out_paths["DarkIR"])
                gamma_img.save(out_paths["Gamma"])
                clahe_img.save(out_paths["CLAHE"])
                gallery.extend([
                    (str(out_paths["DarkIR"]), f"{original_name} · DarkIR"),
                    (str(out_paths["Gamma"]), f"{original_name} · Gamma"),
                    (str(out_paths["CLAHE"]), f"{original_name} · CLAHE"),
                ])
                rows.append({"input_filename": original_name, "status": "success",
                             "width": original.width, "height": original.height,
                             "darkir_file": f"DarkIR/{out_paths['DarkIR'].name}",
                             "gamma_file": f"Gamma/{out_paths['Gamma'].name}",
                             "clahe_file": f"CLAHE/{out_paths['CLAHE'].name}", "error": ""})
            except Exception as exc:
                rows.append({"input_filename": original_name, "status": "failed",
                             "width": "", "height": "", "darkir_file": "", "gamma_file": "",
                             "clahe_file": "", "error": str(exc)})

        with (root / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        archive = work_dir / "DarkIR_batch_results.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
            for path in root.rglob("*"):
                if path.is_file():
                    zip_file.write(path, path.relative_to(work_dir))
        succeeded = sum(row["status"] == "success" for row in rows)
        failed = len(rows) - succeeded
        status = f"批量处理完成：成功 {succeeded} 张，失败 {failed} 张。下载 ZIP 可一次保存全部 DarkIR、Gamma、CLAHE 结果和清单。"
        return gallery, str(archive), status, gr.skip()

    examples = [[str(p)] for p in sorted(Path("assets/qualis/inputs").glob("*.png"))]
    with gr.Blocks(title="DarkIR 本地演示") as demo:
        gr.Markdown(
            "# DarkIR 低光照图像恢复\n"
            "上传或选择一张暗光照片，查看原图、Gamma、CLAHE 与 DarkIR 的并排结果。"
            "真实照片没有参考图时只做视觉对比，不显示 PSNR/SSIM。"
        )
        with gr.Row():
            source = gr.Image(type="pil", label="选择输入图片")
            go = gr.Button("运行恢复", variant="primary")
        status = gr.Markdown("等待图片。")
        with gr.Row():
            original_out = gr.Image(type="pil", label="原图")
            gamma_out = gr.Image(type="pil", label=f"Gamma (γ={gamma:g})")
            clahe_out = gr.Image(type="pil", label="CLAHE")
            darkir_out = gr.Image(type="pil", label="DarkIR")
        state = gr.State(None)
        gr.Markdown("## 局部细节放大\n拖动滑块选择归一化位置和区域大小，再生成原图与 DarkIR 的局部并排图。")
        with gr.Row():
            x_pct = gr.Slider(0, 0.9, value=0.25, step=0.01, label="区域左上角 X")
            y_pct = gr.Slider(0, 0.9, value=0.25, step=0.01, label="区域左上角 Y")
            w_pct = gr.Slider(0.05, 1, value=0.35, step=0.01, label="区域宽度")
            h_pct = gr.Slider(0.05, 1, value=0.35, step=0.01, label="区域高度")
            zoom_btn = gr.Button("放大对照")
        zoom_out = gr.Image(type="pil", label="细节对照")
        go.click(restore, inputs=source, outputs=[original_out, gamma_out, clahe_out, darkir_out, status, state])
        zoom_btn.click(make_zoom, inputs=[state, x_pct, y_pct, w_pct, h_pct], outputs=zoom_out)
        if examples:
            gr.Examples(examples=examples, inputs=source, label="仓库示例图片")
        gr.Markdown("## 批量处理与统一下载\n一次最多上传 50 张图片。处理完成后可在下方预览，并下载 ZIP，内含 DarkIR、Gamma、CLAHE 三类结果和 CSV 清单。")
        batch_files = gr.Files(file_count="multiple", type="filepath", label="批量选择图片（最多 50 张）", file_types=["image"])
        batch_go = gr.Button("批量运行恢复", variant="primary")
        batch_status = gr.Markdown("等待批量图片。")
        batch_gallery = gr.Gallery(label="批量结果预览", columns=3, height=520, preview=True)
        batch_download = gr.File(label="统一下载（ZIP）", interactive=False)
        batch_go.click(
            restore_batch,
            inputs=batch_files,
            outputs=[batch_gallery, batch_download, batch_status, batch_files],
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="本地 DarkIR Gradio 演示")
    parser.add_argument("--config", default="options/test/AllLOL.yml", help="与权重匹配的网络配置")
    parser.add_argument("--weights", default="models/DarkIR_1k_cr_mt.pt", help="作者训练权重")
    parser.add_argument("--host", default="127.0.0.1", help="默认只监听本机")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-side", type=int, default=1280, help="演示用最长边；设 0 不缩放")
    parser.add_argument("--gamma", type=float, default=0.5)
    args = parser.parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但当前 PyTorch 环境无法使用 CUDA")
    model = load_model(Path(args.config), Path(args.weights), device)
    app = build_demo(model, device, args.max_side, args.gamma)
    app.launch(server_name=args.host, server_port=args.port, share=False, show_error=True)


if __name__ == "__main__":
    main()
