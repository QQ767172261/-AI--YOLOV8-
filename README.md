
农业无人机巡检、作物表型分析、智能育种等AI，深度学习在农业领域的应用 YOLOV8模型训练玉米雄穗目标检测数据集
@[toc]
---

### **玉米雄穗目标检测数据集**

| 项目 | 内容 |
|------|------|
| **数据集名称** | YOLO玉米雄穗数据集 |
| **图像数量** | 约 250 张 |
| **数据组成** | `images`（图像）、`labels`（标签）、`classes.yaml`（类别配置文件） |
| **标注格式** | YOLO `.txt` 格式（每图对应一个文本文件，包含归一化坐标） |
| **类别数量** | 1 类 |
| **类别名称** | `tas`（玉米雄穗，tassel） |
| **适用模型** | YOLOv5、YOLOv8 等 YOLO 系列目标检测模型 |
| **使用状态** | 可直接用于训练 |
| **数据质量** | 实际拍摄图像，已人工标注 |

---

### **数据集建议说明**

| 项目 | 建议 |
|------|------|
| **数据量问题** | 数据量较小（仅约250张），易导致模型过拟合 |
| **推荐操作** | 进行**数据增强**（如旋转、翻转、亮度调整、Mosaic等），并重新生成标注 |
| **增强工具推荐** | `Albumentations`、`imgaug`、`Roboflow`、`YOLOv5` 内置增强 |
| **后续建议** | 增强后可扩展至 1000+ 张图像，提升模型泛化能力 |

---

> ✅ **开箱即用**：结构规范，符合 YOLO 训练标准，放入模型目录即可训练。  
> 🌾 **应用场景**：适用于农业无人机巡检、作物表型分析、智能育种等AI任务。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c979cdfb0bec46609f9630637f252a6a.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c0c55a4c1e2c4a6d88d5ed56ee7d08a1.png)

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e20455a3826a40bab05f9186f67f5184.png)
，非常适合用于农业智能识别，如玉米生长监测、育种分析等。

由于数据量较小，直接训练容易过拟合或泛化能力差，作者将采用 **数据增强 + YOLOv8 训练 + 主动学习/再标注建议** 的策略，最大化模型性能。

---

## ✅ 一、环境准备（简要回顾）

如果同学你还未配置环境，请先执行：

```bash
# 创建虚拟环境
conda create -n corn-tas python=3.9
conda activate corn-tas

# 安装依赖
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install ultralytics opencv-python matplotlib pillow
```

验证：
```python
import torch
print(torch.cuda.is_available())  # 应为 True
```

---

## ✅ 二、数据集结构确认

确保同学你的数据组织如下：

```
datasets/
└── corn_tas/
    ├── images/
    │   ├── train/
    │   └── val/        # 建议按 8:2 划分，训练 200，验证 50
    ├── labels/
    │   ├── train/
    │   └── val/
    └── data.yaml
```

### `data.yaml` 内容：

```yaml
train: ../datasets/corn_tas/images/train
val: ../datasets/corn_tas/images/val

nc: 1
names: ['tas']  # 玉米雄穗 (tassel)
```

> ✅ 如果你还没有划分训练/验证集，请参考下文脚本自动划分。

---

## ✅ 三、数据划分脚本（250 → train + val）

### 📌 `split_data.py`

```python
# split_data.py
import os
import random
import shutil
from pathlib import Path

def split_dataset(image_dir, label_dir, output_dir, train_ratio=0.8):
    os.makedirs(f"{output_dir}/images/train", exist_ok=True)
    os.makedirs(f"{output_dir}/images/val", exist_ok=True)
    os.makedirs(f"{output_dir}/labels/train", exist_ok=True)
    os.makedirs(f"{output_dir}/labels/val", exist_ok=True)

    images = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
    random.seed(42)
    random.shuffle(images)

    split_idx = int(len(images) * train_ratio)
    train_files = images[:split_idx]
    val_files = images[split_idx:]

    # 复制文件
    for img_file in train_files:
        shutil.copy(f"{image_dir}/{img_file}", f"{output_dir}/images/train/{img_file}")
        txt_file = Path(img_file).with_suffix('.txt')
        if os.path.exists(f"{label_dir}/{txt_file}"):
            shutil.copy(f"{label_dir}/{txt_file}", f"{output_dir}/labels/train/{txt_file}")
        else:
            # 若无标签，创建空文件（YOLO要求存在）
            open(f"{output_dir}/labels/train/{txt_file}", 'w').close()

    for img_file in val_files:
        shutil.copy(f"{image_dir}/{img_file}", f"{output_dir}/images/val/{img_file}")
        txt_file = Path(img_file).with_suffix('.txt')
        if os.path.exists(f"{label_dir}/{txt_file}"):
            shutil.copy(f"{label_dir}/{txt_file}", f"{output_dir}/labels/val/{txt_file}")
        else:
            open(f"{output_dir}/labels/val/{txt_file}", 'w').close()

    print(f"✅ 划分完成！训练集: {len(train_files)} 张，验证集: {len(val_files)} 张")

# 调用（请修改路径）
split_dataset(
    image_dir='your_data/images',
    label_dir='your_data/labels',
    output_dir='datasets/corn_tas'
)
```

运行：
```bash
python split_data.py
```

---

## ✅ 四、数据增强策略（提升小样本性能）

由于仅 250 张，必须使用强增强：

| 增强方式 | 作用 |
|--------|------|
| `mosaic`, `mixup` | 合成新样本，提升泛化 |
| `copy_paste` | 将雄穗粘贴到新背景，增强正样本 |
| `rotate`, `scale`, `hsv` | 模拟不同光照、角度、大小 |

---

### 📌 推荐训练代码 `train.py`

```python
# train.py
from ultralytics import YOLO

# 加载预训练模型（推荐 yolov8m，小目标更强）
model = YOLO('yolov8m.pt')

# 开始训练
results = model.train(
    data='datasets/corn_tas/data.yaml',
    epochs=300,            # 小数据需多轮训练
    imgsz=640,             # 可选 640 或 1280（若雄穗小）
    batch=16,              # 显存不足可设 8
    name='corn_tas_yolov8m',
    device='cuda' if torch.cuda.is_available() else 'cpu',
    workers=4,
    optimizer='AdamW',
    lr0=0.001,
    weight_decay=0.0005,
    patience=50,           # 早停防止过拟合
    project='runs/corn',
    amp=True,              # 混合精度
    close_mosaic=25,       # 最后25轮关闭 Mosaic
    # --- 强数据增强 ---
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.5,
    translate=0.2,
    scale=0.5,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.5,
    copy_paste=0.3,        # 关键：增强雄穗样本
    degrees=15.0,
    shear=2.0
)
```

> 🔍 **`copy_paste=0.3`**：YOLOv8 自动将标注对象（tas）复制粘贴到其他图像中，极大增强正样本。

---

## ✅ 五、推理与评估

### 📌 `predict.py`

```python
# predict.py
from ultralytics import YOLO

model = YOLO('runs/corn/corn_tas_yolov8m/weights/best.pt')

results = model.predict(
    source='test_field.jpg',
    save=True,
    conf=0.25,
    iou=0.45,
    project='runs/predict',
    name='corn_test',
    imgsz=640
)

for result in results:
    boxes = result.boxes
    print(f"检测到 {len(boxes)} 个雄穗")
```

### 📌 `evaluate.py`

```python
# evaluate.py
from ultralytics import YOLO

model = YOLO('runs/corn/corn_tas_yolov8m/weights/best.pt')

metrics = model.val(
    data='datasets/corn_tas/data.yaml',
    imgsz=640,
    batch=16,
    conf=0.001,
    iou=0.6,
    project='runs/eval',
    name='corn_val'
)

print(f"mAP@0.5: {metrics.box.map:.4f}")
print(f"Recall: {metrics.box.r:.4f}")  # 关注召回率，避免漏检
```

---

## ✅ 六、数据增强 + 再标注建议（关键！）

### 1. 使用模型进行 **主动学习（Active Learning）**

- 用当前模型去预测 **未标注的田间图像**
- 保存那些 `conf` 在 0.3~0.6 之间的“疑似雄穗”图像
- 人工标注这些图像，加入训练集
- 重新训练，迭代提升

### 2. 自动数据增强 + 半自动标注

你可以使用以下工具：
- **Roboflow**：上传图像，自动增强（rotate, blur, weather 等），导出 YOLO 格式
- **LabelImg + YOLO 预标注**：
  1. 用当前模型对新图像批量预测
  2. 生成 `.txt` 标签
  3. 用 LabelImg 快速修正（只需微调）

### 3. 合成数据（可选）
- 使用 **GAN 或 Diffusion 模型** 生成更多玉米田图像
- 或使用 **Unreal Engine / Blender** 建模合成（成本高）

---

## ✅ 七、训练后优化建议

| 问题 | 建议 |
|------|------|
| 雄穗太小 | 使用 `imgsz=1280` 或 `yolov8l` |
| 光照变化大 | 增强 `hsv_v=0.5`, `blur=0.5` |
| 背景复杂 | 使用 `copy_paste` 增强背景多样性 |
| 漏检多 | 降低 `conf`，关注 `Recall`，增加 `mixup` |

---


