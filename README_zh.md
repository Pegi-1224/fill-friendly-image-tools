# Fill-Friendly Image Tools

[English](README.md) | 中文

Fill-Friendly Image Tools 是一个基于 Gradio 的图片简化与绘图规划工具。它可以把图片转换成更适合填色的色块区域，并生成基于笔刷和填色工具的绘图步骤计划。

这个项目的灵感来自 Tomodachi Life 风格游戏里的画图流程——如果你想把一张图片重新画进游戏里，直接一格一格手动画会非常耗时。

---

## 项目动机

在 Tomodachi Life 风格的游戏中，用户有时需要用游戏内有限的绘图工具，把一张图片一笔一画地手动还原。当图片颜色丰富、细节复杂的时候，这个过程可以花费大量时间。

Fill-Friendly Image Tools 的目标就是减少这部分手动工作：

- 先把图片简化成更容易填色的色块区域
- 再根据可用笔刷和填色功能生成有序的绘图步骤
- 最后模拟整个绘图计划，让用户在动笔之前就能预览最终效果

> **免责声明：** 本项目是非官方的独立同人作品，与任天堂（Nintendo）无任何关联。Nintendo 和 Tomodachi Life 均为任天堂的注册商标。

---

## 功能介绍

### 图片简化器

将任意图片转换为平整的填色友好色块。

- 上传任意图片
- 选择简化算法：
  - **KMeans** — 直接按颜色相似度对像素分群
  - **SLIC + Boundary-Aware** — 先生成感知一致的超像素区块，再分群合并细碎区域，同时尽量保留自然边界
- 自定义输出颜色数量（2–256 色）
- 精细调节平滑迭代次数、超像素数量、紧凑度、最小区域面积
- 支持在简化前或简化后调整输出尺寸
- 输出内容：
  - **简化图** — 平整色块结果
  - **轮廓图** — 区域边界线条
  - **叠加预览** — 将轮廓叠加在原图上
  - **色板** — 颜色色条一览
- 可单独下载各张图片，或打包为 ZIP 一次性下载

### 绘图规划器

为图片生成一份有序的笔刷与填色绘图步骤，适用于支持图章笔刷和洪泛填色的绘图工具。

- 可使用图片简化器处理过的图片，也可以直接上传原图
- 选择画布尺寸模式：
  - **Numerical** — 手动输入像素宽高（0 × 0 表示使用原始尺寸）
  - **Ratio** — 按原图百分比缩放
- 选择规划目标：
  - **Fidelity First** — 精确还原，修复每一个像素直到 100% 匹配
  - **Balanced** — 优先使用大笔刷，适当清理细节，匹配率约 92%
  - **Min Steps** — 尽量减少步骤数，匹配率约 82%
- 管理笔刷：
  - 启用或禁用 5 种内置笔刷
    （pixel、cross 3×3、square 3×3、diamond 7×7、square 7×7）
  - 通过输入 0/1 像素掩码添加自定义笔刷
- 生成 **Drawing Plan JSON**，按顺序列出每一步填色和图章操作
- 查看 **Simulated Final Result**（模拟最终绘制效果）——对绘图步骤的像素级回放
- 下载完整的 JSON 绘图计划

---

## Demo

### 原图
![Original Image](assets/original.png)

### 简化结果
![Simplified Image](assets/simplified.png)

### 模拟绘制结果
![Simulated Drawn Result](assets/drawn_result.png)

---

## 安装方法

需要 Python 3.9 或更高版本。

```bash
git clone https://github.com/your-username/fill-friendly-image-tools.git
cd fill-friendly-image-tools
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

## 启动方式

```bash
python app.py
```

启动后在浏览器中打开 `http://localhost:7860`。

---

## 依赖包

| 包名 | 最低版本 |
|---|---|
| gradio | 6.0.0 |
| opencv-python | 4.8.0 |
| numpy | 1.24.0 |
| Pillow | 10.0.0 |
| scikit-image | 0.21.0 |

---

## 项目结构

```
app.py                          主 Gradio 应用
config.py                       默认参数配置
logger.py                       日志工具

image_processing/
    pipeline.py                 完整简化流水线（A–I 阶段）
    smoothing.py                阶段 A：边缘保留平滑
    superpixels.py              阶段 B：SLIC 超像素生成
    region_kmeans.py            阶段 C/D/F：K-means 聚类与配色策略
    region_merge.py             阶段 E：小区域合并
    outline.py                  阶段 G：边界提取
    overlay.py                  阶段 H：轮廓叠加
    palette.py                  阶段 I：色板生成

drawing_planner/
    planner.py                  绘图计划生成（贪心分层算法）
    brushes.py                  内置笔刷掩码定义
    preprocessing.py            图片转色块网格
    rasterize.py                画布图章工具函数
    simulator.py                绘图计划回放与模拟
```

---

## License

MIT License — 详见 [LICENSE](LICENSE)。
