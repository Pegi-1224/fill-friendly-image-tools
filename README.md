# Fill-Friendly Image Tools

English | [中文](README_zh.md)

Fill-Friendly Image Tools is a Gradio web app for simplifying images into fill-friendly
color regions and generating brush-and-fill drawing plans, inspired by Tomodachi
Life-style in-game drawing workflows.

---

## Motivation

This project was inspired by drawing workflows in Nintendo Tomodachi Life-style games,
where users may need to recreate images manually with limited in-game drawing tools.
Drawing an image one pixel at a time can be extremely time-consuming, especially when
the image contains many colors, shadows, and small details.

Fill-Friendly Image Tools helps reduce that manual work by turning an image into simpler
color regions and by generating a brush-and-fill drawing plan. The goal is to make it
faster to recreate an image using fill tools, stamp brushes, and simplified color areas
instead of painting every pixel manually.

> **Disclaimer:** This is an unofficial, independent, fan-made tool. It is not affiliated
> with or endorsed by Nintendo. Nintendo and Tomodachi Life are trademarks of Nintendo.

---

## Features

### Image Simplifier

Converts any uploaded image into flat, fill-friendly color regions.

- Upload any image
- Choose simplification algorithm:
  - **KMeans** — clusters pixels directly by color similarity
  - **SLIC + Boundary-Aware** — generates perceptually coherent superpixels, then
    clusters and merges small fragments while respecting natural edges
- Control the number of output colors (2–256)
- Fine-tune smoothing iterations, superpixel count, compactness, and minimum region size
- Resize output before or after simplification
- Outputs:
  - **Simplified image** — flat color regions
  - **Outline** — region boundary lines
  - **Overlay** — outline drawn over the original photo
  - **Palette** — color swatch strip
- Download individual images or a ZIP of all outputs

### Drawing Planner

Computes a step-by-step brush-and-fill drawing plan for reproducing an image in a
drawing program that supports stamp brushes and flood-fill.

- Use the Simplified image from the Image Simplifier tab, or upload directly
- Choose canvas size:
  - **Numerical** — enter exact pixel dimensions (0 × 0 = original size)
  - **Ratio** — scale by percentage of original
- Choose a planning objective:
  - **Fidelity First** — exact reconstruction; repairs every pixel until 100% match
  - **Balanced** — prioritizes large brush strokes, cleans up small errors; ~92% match
  - **Min Steps** — fewest steps possible; ~82% match
- Manage brushes:
  - Enable or disable any of the 5 built-in brushes
    (pixel, cross 3×3, square 3×3, diamond 7×7, square 7×7)
  - Add custom brushes by entering a 0/1 pixel mask
- Generate a **Drawing Plan JSON** listing every fill and stamp action in order
- View the **Simulated Final Result** — a pixel-accurate replay of the plan
- Download the full plan JSON

---

## Demo

### Original Image
![Original Image](assets/original.png)

### Simplified Image
![Simplified Image](assets/simplified.png)

### Simulated Drawn Result
![Simulated Drawn Result](assets/drawn_result.png)

---

## Installation

Requires Python 3.9 or later.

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

## Usage

```bash
python app.py
```

Then open `http://localhost:7860` in your browser.

---

## Requirements

| Package | Minimum version |
|---|---|
| gradio | 6.0.0 |
| opencv-python | 4.8.0 |
| numpy | 1.24.0 |
| Pillow | 10.0.0 |
| scikit-image | 0.21.0 |

---

## Project Structure

```
app.py                          Main Gradio application
config.py                       Default parameter values
logger.py                       Logging setup

image_processing/
    pipeline.py                 Full simplification pipeline (stages A–I)
    smoothing.py                Stage A: edge-preserving smoothing
    superpixels.py              Stage B: SLIC superpixel generation
    region_kmeans.py            Stages C/D/F: K-means clustering and color strategy
    region_merge.py             Stage E: small region merging
    outline.py                  Stage G: boundary extraction
    overlay.py                  Stage H: outline overlay
    palette.py                  Stage I: palette swatch

drawing_planner/
    planner.py                  Drawing plan generation (greedy layered algorithm)
    brushes.py                  Built-in brush mask definitions
    preprocessing.py            Image-to-color-grid conversion
    rasterize.py                Canvas stamping helpers
    simulator.py                Plan replay / simulation
```

---

## License

MIT License — see [LICENSE](LICENSE).
