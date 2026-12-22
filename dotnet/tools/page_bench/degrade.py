"""Turns render_pages.js's clean 300 dpi pages into 100 dpi scans.

  python3 degrade.py <rendered_dir> <out_dir> [dpi]

Per page: a small rotation, optical blur, paper tint with uneven illumination, sensor noise, specks,
then the reduction to the target resolution and a JPEG round trip, which is what a scanner's output
has been through. Seeded per page, so the set is reproducible. Pages without a `degrade` entry in the
truth get mild defaults."""
import json, sys, os
import numpy as np
from PIL import Image, ImageFilter

src, out = sys.argv[1], sys.argv[2]
dpi = int(sys.argv[3]) if len(sys.argv) > 3 else 100
os.makedirs(out, exist_ok=True)
truth = json.load(open(os.path.join(src, "truth.json")))
for index, page in enumerate(truth):
    d = {"angle": 0.25 if index % 2 else -0.2, "noise": 5, "blur": 0.6, "tint": 0.95, "specks": 60, **page.pop("degrade")}
    rng = np.random.default_rng(1000 + index)
    image = Image.open(os.path.join(src, page["name"] + ".png")).convert("L")
    image = image.rotate(d["angle"], Image.BICUBIC, fillcolor=255)
    pixels = np.array(image)
    for x, y in zip(rng.integers(0, pixels.shape[1] - 4, d["specks"]), rng.integers(0, pixels.shape[0] - 4, d["specks"])):
        pixels[y:y + rng.integers(1, 4), x:x + rng.integers(1, 4)] = rng.integers(40, 160)
    image = Image.fromarray(pixels).filter(ImageFilter.GaussianBlur(d["blur"] * 300 / 200))
    image = image.resize((round(image.width * dpi / 300), round(image.height * dpi / 300)), Image.LANCZOS)
    v = np.asarray(image, np.float32) / 255
    ramp = 1 - 0.05 * np.linspace(0, 1, v.shape[1])[None, :] * np.linspace(0.4, 1, v.shape[0])[:, None]
    v = (0.06 + 0.94 * v) * d["tint"] * ramp * 255 + rng.normal(0, d["noise"], v.shape)
    Image.fromarray(np.clip(v, 0, 255).astype(np.uint8)).save(os.path.join(out, page["name"] + ".jpg"), quality=85, dpi=(dpi, dpi))
json.dump(truth, open(os.path.join(out, "truth.json"), "w"), indent=1, ensure_ascii=False)
