"""批次執行 YOLO OBB 推論並輸出原圖、YOLO TXT 和旋轉框預覽。"""

from __future__ import annotations

import argparse
import sys
import tempfile
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from tqdm import tqdm

from .yolo_obb_utils import IMAGE_EXTENSIONS, pad_image_to_fit_obb, save_yolo_obb_annotations

if TYPE_CHECKING:
    from ultralytics.engine.results import Results


@cache
def find_label_font(codepoints: frozenset[int]) -> str | None:
    """尋找涵蓋類別名稱所需字元的本機字型。"""
    from matplotlib import font_manager
    from matplotlib.ft2font import FT2Font

    for font in sorted(font_manager.findSystemFonts()):
        try:
            if codepoints <= FT2Font(font).get_charmap().keys():
                return font
        except (OSError, RuntimeError, ValueError):
            continue
    return None


def write_prediction(result: Results, preview_path: Path, label_path: Path) -> None:
    if result.obb is None:
        raise ValueError('模型未回傳 OBB 結果')

    from ultralytics.utils.plotting import Annotator

    image = result.orig_img
    height, width = image.shape[:2]
    boxes = result.obb.cpu().numpy()
    corners = boxes.xyxyxyxy / [width, height]
    class_ids = boxes.cls.astype(int).tolist()
    if class_ids:
        # 預覽補邊時只平移畫框用的角點，TXT 座標仍對應原圖。
        image, preview_corners = pad_image_to_fit_obb(image, corners)
        height, width = image.shape[:2]
        points = np.rint(np.asarray(preview_corners) * [width, height]).astype(int).tolist()
        class_names = ''.join(result.names.values())
        font = None
        if not class_names.isascii():
            font = find_label_font(frozenset(map(ord, class_names + ' 0123456789.')))
        if font:
            annotator = Annotator(image.copy(), pil=True, font=font)
        else:
            annotator = Annotator(image.copy(), example=result.names)
        for polygon, class_id, confidence in zip(points, class_ids, boxes.conf, strict=True):
            label = f'{result.names[class_id]} {confidence:.2f}'
            annotator.box_label(polygon, label, color=(0, 255, 0))
        image = annotator.result()

    preview_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    encoded, buffer = cv2.imencode(preview_path.suffix.lower(), image)
    if not encoded:
        raise OSError(f'無法儲存預覽：{preview_path.name}')
    preview_path.write_bytes(buffer.tobytes())
    save_yolo_obb_annotations(label_path, corners.tolist(), class_ids)


def predict_folder(
    input_dir: Path, output_dir: Path, weights: Path, confidence: float, device: str | None,
) -> tuple[int, int]:
    input_dir, output_dir = input_dir.resolve(), output_dir.resolve()
    if not input_dir.is_dir():
        raise ValueError(f'輸入資料夾不存在：{input_dir}')
    if output_dir.exists():
        raise ValueError(f'輸出資料夾已存在，請指定新的路徑：{output_dir}')
    if weights.suffix.lower() != '.pt' or not weights.is_file():
        raise ValueError(f'請提供存在的 YOLO OBB .pt 權重：{weights}')
    image_paths = sorted(
        path.relative_to(input_dir) for path in input_dir.rglob('*')
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise ValueError(f'找不到支援的影像：{input_dir}')

    seen = set()
    for path in image_paths:
        label_key = path.with_suffix('.txt').as_posix().casefold()
        if label_key in seen:
            raise ValueError(f'同一相對路徑的影像檔名重複（不含副檔名）：{path}')
        seen.add(label_key)

    from ultralytics import YOLO

    model = YOLO(str(weights))
    if model.task != 'obb':
        raise ValueError(f'請使用 YOLO OBB 權重，目前模型任務為 {model.task}：{weights}')

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    processed = 0
    with tempfile.TemporaryDirectory(prefix=f'.{output_dir.name}-', dir=output_dir.parent) as temporary:
        staging = Path(temporary) / 'predictions'
        for path in tqdm(image_paths, desc='OBB 推論'):
            try:
                original_bytes = (input_dir / path).read_bytes()
                encoded = np.frombuffer(original_bytes, dtype=np.uint8)
                image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError('影像解碼失敗')
            except (OSError, ValueError, cv2.error) as error:
                tqdm.write(f'[警告] 跳過 {path}：{error}', file=sys.stderr)
                continue

            result = model.predict(image, conf=confidence, device=device, verbose=False)[0]
            write_prediction(result, staging / 'predicts' / path, staging / 'labels' / path.with_suffix('.txt'))
            original_path = staging / 'images' / path
            original_path.parent.mkdir(parents=True, exist_ok=True)
            original_path.write_bytes(original_bytes)
            processed += 1

        if not processed:
            raise ValueError('沒有可解碼的影像')
        staging.rename(output_dir)
    return processed, len(image_paths) - processed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog='main.py model predict-obb',
        description='遞迴推論影像資料夾，輸出原圖、YOLO OBB 四角點 TXT 與旋轉框預覽',
    )
    parser.add_argument('-i', '--input', type=Path, required=True, help='輸入影像資料夾')
    parser.add_argument('-o', '--output', type=Path, required=True, help='新的輸出資料夾')
    parser.add_argument('-m', '--model', type=Path, required=True, help='YOLO OBB 權重（例如 best.pt）')
    parser.add_argument('-c', '--confidence', type=float, default=0.25, help='信心度閾值（預設 0.25）')
    parser.add_argument('--device', help='推論裝置（例如 cpu、mps 或 0，預設自動選擇）')
    args = parser.parse_args(argv)
    if not 0 <= args.confidence <= 1:
        parser.error('--confidence 必須介於 0 和 1')

    try:
        processed, skipped = predict_folder(args.input, args.output, args.model, args.confidence, args.device)
    except (ImportError, OSError, RuntimeError, ValueError, cv2.error) as error:
        parser.exit(1, f'錯誤：{error}\n')
    print(f'完成：輸出 {processed} 張影像，跳過 {skipped} 張。輸出目錄：{args.output}')
    return int(skipped > 0)
