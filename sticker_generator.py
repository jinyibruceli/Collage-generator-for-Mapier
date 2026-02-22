#!/usr/bin/env python3
"""
Sticker Generator
=================
将任意图片转换为带白色圆角描边的透明背景贴纸。

工作流程:
  1. 加载图片 → 2. 去除背景 → 3. 裁切并缩放
  → 4. 清理抠图边缘 → 5. 添加圆角白色描边 → 6. 输出透明 PNG

描边算法:
  使用欧几里得距离变换 (EDT)，在凸角处天然产生圆角弧线。
  参考: Figma 插件 image-stroke 的 distance transform 方案。

用法:
  python sticker_generator.py input.jpg                    # 默认输出 sticker_output.png
  python sticker_generator.py input.jpg output.png         # 指定输出路径
  python sticker_generator.py input.png --no-bg            # 跳过背景去除
  python sticker_generator.py input.jpg --size 800         # 自定义贴纸尺寸
  python sticker_generator.py input.jpg --stroke 12        # 自定义描边宽度
"""

import sys
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy.ndimage import distance_transform_edt


# ─── 默认配置 ────────────────────────────────────────────
STICKER_MAX_SIZE = 400             # 贴纸最长边（像素）
STROKE_WIDTH = 20                  # 描边宽度（像素）
STROKE_COLOR = (255, 255, 255, 255)  # 白色描边
STROKE_SMOOTHING = 1.2             # 描边外缘抗锯齿过渡宽度（像素）
ALPHA_THRESHOLD = 127              # 前景遮罩二值化阈值
EDGE_CLEANUP_THRESHOLD = 200       # 边缘清理阈值
# ────────────────────────────────────────────────────────


def has_transparency(img: Image.Image) -> bool:
    """检测图片是否已有有意义的透明通道。"""
    if img.mode != 'RGBA':
        return False
    alpha = np.array(img.split()[3])
    return float(np.mean(alpha < 250)) > 0.05


def resize_to_fit(img: Image.Image, max_size: int) -> Image.Image:
    """等比缩放，使最长边等于 max_size。不会放大图片。"""
    w, h = img.size
    if max(w, h) <= max_size:
        return img
    if w >= h:
        new_w = max_size
        new_h = max(1, round(h * max_size / w))
    else:
        new_h = max_size
        new_w = max(1, round(w * max_size / h))
    return img.resize((new_w, new_h), Image.LANCZOS)


def remove_background(img: Image.Image) -> Image.Image:
    """使用 rembg 去除背景，返回 RGBA 图片。"""
    try:
        from rembg import remove
    except ImportError:
        print('错误: 需要 rembg 库。请运行: pip install rembg')
        sys.exit(1)
    return remove(img)


def clean_cutout_edges(img: Image.Image, threshold: int = EDGE_CLEANUP_THRESHOLD) -> Image.Image:
    """
    清理抠图后的半透明边缘像素，消除灰色毛边。

    rembg 产生的半透明边缘像素夹带原始背景色，
    合成到白色描边上时会显示灰色毛边。
    解决方案：对 alpha 通道做阈值二值化 + 轻微模糊抗锯齿。
    """
    arr = np.array(img)
    alpha = arr[:, :, 3].astype(np.float32)

    clean = np.where(alpha > threshold, 255.0, 0.0)

    clean_img = Image.fromarray(clean.astype(np.uint8))
    clean_img = clean_img.filter(ImageFilter.GaussianBlur(radius=0.8))

    arr[:, :, 3] = np.array(clean_img)
    return Image.fromarray(arr)


def add_stroke(
    img: Image.Image,
    width: int = STROKE_WIDTH,
    color: tuple = STROKE_COLOR,
    smoothing: float = STROKE_SMOOTHING,
) -> Image.Image:
    """
    在扣图周围添加圆角描边（EDT 算法）。

    使用欧几里得距离变换 (Euclidean Distance Transform):
    - 计算每个背景像素到最近前景像素的真实欧几里得距离
    - 距离 <= width 的区域即为描边
    - 凸角处天然产生圆弧，等价于原始形状与圆的 Minkowski 和
    - 外缘 smoothing 像素平滑过渡（抗锯齿）
    - 描边在原图下方
    """
    pad = width + 2
    padded = ImageOps.expand(img, border=pad, fill=(0, 0, 0, 0))

    alpha = np.array(padded.split()[3], dtype=np.float32)
    fg_mask = alpha > ALPHA_THRESHOLD

    bg_dist = distance_transform_edt(~fg_mask)

    combined_alpha = np.zeros_like(alpha)
    combined_alpha[fg_mask] = 255.0
    combined_alpha[(~fg_mask) & (bg_dist <= width)] = 255.0

    # 抗锯齿外缘
    transition = (bg_dist > width) & (bg_dist <= width + smoothing)
    t = (width + smoothing - bg_dist[transition]) / smoothing
    combined_alpha[transition] = (t * 255).clip(0, 255)

    stroke_layer = Image.new('RGBA', padded.size, color)
    stroke_layer.putalpha(Image.fromarray(combined_alpha.astype(np.uint8)))

    return Image.alpha_composite(stroke_layer, padded)


def trim_transparent(img: Image.Image, margin: int = 4) -> Image.Image:
    """裁切多余的透明边距，保留指定边距。"""
    alpha = np.array(img.split()[3])
    rows = np.any(alpha > 2, axis=1)
    cols = np.any(alpha > 2, axis=0)

    if not rows.any() or not cols.any():
        return img

    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    rmin = max(0, rmin - margin)
    rmax = min(img.height - 1, rmax + margin)
    cmin = max(0, cmin - margin)
    cmax = min(img.width - 1, cmax + margin)

    return img.crop((cmin, rmin, cmax + 1, rmax + 1))


def main() -> None:
    parser = argparse.ArgumentParser(
        description='将图片转换为带圆角描边的透明背景贴纸',
    )
    parser.add_argument('input', help='输入图片路径')
    parser.add_argument(
        'output', nargs='?', default='sticker_output.png',
        help='输出 PNG 路径 (默认: sticker_output.png)',
    )
    parser.add_argument(
        '--no-bg', action='store_true',
        help='跳过背景去除（图片已是透明背景时使用）',
    )
    parser.add_argument(
        '--size', type=int, default=STICKER_MAX_SIZE,
        help=f'贴纸最长边像素 (默认: {STICKER_MAX_SIZE})',
    )
    parser.add_argument(
        '--stroke', type=int, default=STROKE_WIDTH,
        help=f'描边宽度像素 (默认: {STROKE_WIDTH})',
    )
    args = parser.parse_args()

    # 参数校验
    if args.size <= 0:
        print('错误: --size 必须为正整数')
        sys.exit(1)
    if args.stroke < 1:
        print('错误: --stroke 必须 >= 1')
        sys.exit(1)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f'错误: 找不到文件 {input_path}')
        sys.exit(1)

    # 1. 加载图片
    print(f'[1/4] 加载图片: {input_path}')
    try:
        img = Image.open(input_path).convert('RGBA')
    except Exception as e:
        print(f'错误: 无法打开图片文件: {e}')
        sys.exit(1)
    print(f'      原始尺寸: {img.width}x{img.height}')

    # 2. 去除背景（在原始分辨率下进行，质量更好）
    if args.no_bg:
        print('[2/4] 跳过背景去除 (--no-bg)')
    elif has_transparency(img):
        print('[2/4] 检测到已有透明通道，跳过背景去除')
    else:
        print('[2/4] 去除背景 (rembg)...')
        img = remove_background(img)

    # 先裁切透明区域（去掉空白），再缩放 → 主体填满目标尺寸
    img = trim_transparent(img, margin=0)
    print(f'      裁切后内容区: {img.width}x{img.height}')

    img = resize_to_fit(img, args.size)
    print(f'      缩放后: {img.width}x{img.height}')

    # 3. 清理抠图边缘（消除灰色毛边）
    print('[3/4] 清理边缘毛边...')
    img = clean_cutout_edges(img)

    # 4. 添加圆角白色描边
    print(f'[4/4] 添加 {args.stroke}px 圆角白色描边...')
    img = add_stroke(img, args.stroke, STROKE_COLOR, STROKE_SMOOTHING)

    # 裁切描边扩展后的多余透明边距
    final = trim_transparent(img, margin=4)
    print(f'      最终尺寸: {final.width}x{final.height}')

    # 输出透明背景 PNG
    output_path = Path(args.output)
    final.save(str(output_path), 'PNG')
    print(f'完成! 已保存: {output_path}')


if __name__ == '__main__':
    main()
