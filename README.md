# Sticker Generator

将任意图片自动转换为带白色圆角描边的透明背景贴纸 PNG。

## Features

- **AI 背景去除** — 基于 [rembg](https://github.com/danielgatis/rembg) + U2-Net 模型，自动识别主体并去除背景
- **圆角描边** — 使用欧几里得距离变换 (EDT) 算法生成描边，凸角处天然产生圆弧
- **边缘清理** — 自动清除抠图产生的半透明灰色毛边
- **透明背景输出** — 输出高质量透明 PNG，可直接用于 UI 组件
- **智能裁切** — 先裁切空白区域再缩放，确保主体填满输出画面

## Pipeline

```
输入图片 → 背景去除 (rembg) → 裁切空白区 → 缩放 → 边缘清理 → EDT 圆角描边 → 输出 PNG
```

### 各步骤说明

| 步骤 | 说明 |
|------|------|
| **背景去除** | 使用 rembg 库调用 U2-Net ONNX 模型，在原始分辨率下进行以保证质量。首次运行会自动下载模型 (~176MB)。如果图片已有透明通道则自动跳过。 |
| **裁切空白区** | 移除背景后图片中大量区域为透明。先裁切到内容边界，再缩放，避免主体只占输出画面的一小部分。 |
| **缩放** | 等比缩放至目标尺寸（默认 400px），使用 Lanczos 重采样保持清晰度。不会放大小于目标尺寸的图片。 |
| **边缘清理** | rembg 输出的半透明边缘像素夹带原始背景色，合成到白色描边上会显示灰色毛边。通过 alpha 阈值二值化 + 轻微高斯模糊恢复抗锯齿来消除。 |
| **EDT 圆角描边** | 使用 `scipy.ndimage.distance_transform_edt` 计算每个背景像素到最近前景像素的欧几里得距离，距离 ≤ 描边宽度的区域即为描边。EDT 天然在凸角产生圆弧（等价于形状与圆的 Minkowski 和），外缘添加约 1.2px 的平滑过渡实现抗锯齿。参考 Figma 插件 [image-stroke](https://github.com/fenxer/image-stroke-figma-plugin) 的 distance transform 方案。 |

## Quick Start

### 安装依赖

```bash
pip install -r requirements.txt
```

> 首次运行时 rembg 会自动下载 U2-Net 模型文件 (~176MB) 到 `~/.u2net/` 目录，需要网络连接。

### 基本用法

```bash
# 默认参数，输出到 sticker_output.png
python sticker_generator.py input.jpg

# 指定输出路径
python sticker_generator.py input.jpg output.png

# 自定义尺寸和描边宽度
python sticker_generator.py input.jpg output.png --size 800 --stroke 12

# 图片已是透明背景，跳过背景去除
python sticker_generator.py cutout.png output.png --no-bg
```

### 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `input` | (必填) | 输入图片路径，支持 JPG / PNG / WebP 等常见格式 |
| `output` | `sticker_output.png` | 输出 PNG 路径 |
| `--size` | `400` | 贴纸最长边像素 |
| `--stroke` | `20` | 白色描边宽度（像素） |
| `--no-bg` | `false` | 跳过背景去除 |

## Tech Stack

| 依赖 | 用途 | 许可证 |
|------|------|--------|
| [Pillow](https://python-pillow.org/) | 图片读写、高斯模糊、画布操作 | HPND (MIT-like) |
| [NumPy](https://numpy.org/) | 像素级数组运算 | BSD 3-Clause |
| [SciPy](https://scipy.org/) | 欧几里得距离变换 (EDT) | BSD 3-Clause |
| [rembg](https://github.com/danielgatis/rembg) | AI 背景去除 | MIT |
| [ONNX Runtime](https://onnxruntime.ai/) | U2-Net 模型推理引擎 | MIT |

> **关于 GPU 加速：** 默认使用 CPU 推理。如需 GPU 加速，可将 `onnxruntime` 替换为 `onnxruntime-gpu`（需要 CUDA 环境）。

## 描边算法详解

传统方案使用 Pillow 的 `MaxFilter` 逐像素膨胀 alpha 通道，但这种方式使用方形核，会在凸角处产生锯齿状/八角形的轮廓。

本项目采用 **欧几里得距离变换 (EDT)** 方案：

```
1. 从扣图的 alpha 通道提取前景二值遮罩
2. 对遮罩取反，计算每个背景像素到最近前景像素的欧几里得距离
3. 距离 ≤ stroke_width 的背景像素纳入描边区域
4. 描边外缘添加 ~1.2px 平滑过渡（抗锯齿）
5. 用描边颜色填充描边层，将原图合成在描边层之上
```

EDT 天然在凸角处产生完美圆弧，因为欧几里得距离的等高线是圆。这等价于将原始形状与一个半径为 `stroke_width` 的圆做 **Minkowski 和**。

## License

MIT
