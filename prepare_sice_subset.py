"""按固定索引和曝光规则准备任务4使用的 SICE Part1 成对子集。

规则依据 okhater/SICE 数据集说明卡；每对输入和 Label 必须存在且尺寸一致。
脚本不会修改原始 SICE 数据目录。
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
from pathlib import Path

from PIL import Image


TEST_SCENES = (
    *range(4, 24), 28, 31, 33, 34, 37, 38, 39,
    *range(46, 53), *range(55, 70), *range(75, 80), *range(100, 104),
)


def link_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def main() -> None:
    parser = argparse.ArgumentParser(description="准备 SICE Part1 成对测试子集")
    parser.add_argument("--sice-root", type=Path, default=Path("data/datasets/SICE/Dataset_Part1"))
    parser.add_argument("--output-root", type=Path, default=Path("eval_results/task4/sice_test_input"))
    args = parser.parse_args()
    source_root = args.sice_root
    output_root = args.output_root
    if not source_root.is_dir() or not (source_root / "Label").is_dir():
        raise FileNotFoundError(f"在 {source_root} 下未找到场景目录或 Label 目录")
    if output_root.exists():
        manifest = output_root / "selection_manifest.csv"
        if manifest.is_file() and (output_root / "Low").is_dir() and (output_root / "GT").is_dir():
            print(f"已存在准备好的子集，将复用：{output_root}")
            return
        raise FileExistsError(f"输出目录已存在，但不是完整的准备子集：{output_root}")

    low_dir, gt_dir = output_root / "Low", output_root / "GT"
    low_dir.mkdir(parents=True)
    gt_dir.mkdir(parents=True)
    selected_rows: list[dict[str, object]] = []
    skipped_rows: list[dict[str, object]] = []
    for scene_id in TEST_SCENES:
        scene_dir = source_root / str(scene_id)
        exposures = sorted(scene_dir.glob("*.JPG"), key=lambda path: int(path.stem))
        count = len(exposures)
        if count not in (7, 9):
            skipped_rows.append({"scene_id": scene_id, "exposure_count": count,
                                 "reason": "选图规则只定义了7张或9张曝光图的场景"})
            continue

        exposure_index = 3 if count == 7 else 4
        low_src = scene_dir / f"{exposure_index}.JPG"
        gt_src = source_root / "Label" / f"{scene_id}.JPG"
        if not low_src.is_file() or not gt_src.is_file():
            skipped_rows.append({"scene_id": scene_id, "exposure_count": count,
                                 "reason": "缺少指定曝光图或对应 Label 图"})
            continue
        with Image.open(low_src) as low_img, Image.open(gt_src) as gt_img:
            width, height = low_img.size
            if low_img.size != gt_img.size:
                skipped_rows.append({"scene_id": scene_id, "exposure_count": count,
                                     "reason": f"尺寸不一致：{low_img.size} 与 {gt_img.size}"})
                continue

        output_name = f"scene_{scene_id:04d}.JPG"
        link_or_copy(low_src, low_dir / output_name)
        link_or_copy(gt_src, gt_dir / output_name)
        selected_rows.append({"scene_id": scene_id, "exposure_count": count,
                              "selected_low_filename": low_src.name,
                              "selected_exposure_index": exposure_index,
                              "reference_filename": gt_src.name,
                              "width": width, "height": height})

    for filename, rows in (("selection_manifest.csv", selected_rows),
                           ("skipped_scenes.csv", skipped_rows)):
        columns = list(rows[0].keys()) if rows else ["scene_id"]
        with (output_root / filename).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    print(f"已准备 {len(selected_rows)} 对；跳过 {len(skipped_rows)} 个场景。")
    print(f"暗图/参考图目录：{low_dir} / {gt_dir}")


if __name__ == "__main__":
    main()
