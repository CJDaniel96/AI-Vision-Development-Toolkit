"""Shared output orientation options for the augmentation commands."""

from argparse import ArgumentParser


def add_output_orientation_argument(parser: ArgumentParser) -> None:
    parser.add_argument(
        '--output_orientation', choices=('keep', 'portrait', 'landscape'), default='keep',
        help='擴增後的輸出方向（預設 keep 保持方向，portrait 直向，landscape 橫向）。'
             '方向不符時順時針旋轉 90°，正方形保持原樣。',
    )


def needs_orientation_rotation(width: int, height: int, orientation: str) -> bool:
    return (orientation == 'portrait' and width > height) or (
        orientation == 'landscape' and height > width
    )
