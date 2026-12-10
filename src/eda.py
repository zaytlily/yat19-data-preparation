"""
Шаг 1б. Разведочный анализ (EDA) подготовленного пакета.

Читает data/prepared/manifest.csv и text_lines.jsonl, сохраняет графики и сводку в reports/eda/.

Пример:
  python src/eda.py
"""
import argparse
import os
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
def _data_dir():
    """Общая папка данных: переменная YAT19_DATA, иначе ../yat19_data рядом с репозиторием, иначе ./data."""
    env = os.environ.get("YAT19_DATA")
    if env:
        return Path(env)
    shared = ROOT.parent / "yat19_data"
    return shared if shared.exists() else ROOT / "data"


DATA = _data_dir()


def contact_sheet(files, img_dir, out_path, cols=8, cell=260):
    rows = (len(files) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * cell), "white")
    dr = ImageDraw.Draw(sheet)
    for i, f in enumerate(files):
        im = Image.open(img_dir / f).convert("RGB")
        im.thumbnail((cell - 6, cell - 18))
        x, y = (i % cols) * cell, (i // cols) * cell
        sheet.paste(im, (x + 3, y + 15))
        dr.text((x + 3, y + 2), f[:34], fill=(200, 0, 0))
    sheet.save(out_path, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", default=str(DATA / "prepared"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "eda"))
    args = ap.parse_args()
    prep, out = Path(args.prepared), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(prep / "manifest.csv", dtype={"archive_id": str, "fond_id": str})
    heights = []
    with open(prep / "text_lines.jsonl", encoding="utf-8") as f:
        for line in f:
            heights += [l[3] for l in json.loads(line)["lines"]]

    summary = {
        "pages": int(len(df)),
        "color_pages": int(df.is_color.sum()),
        "gray_pages": int((1 - df.is_color).sum()),
        "orig_width_median": float(df.orig_w.median()),
        "orig_height_median": float(df.orig_h.median()),
        "text_lines_total": int(df.n_text_lines.sum()),
        "text_lines_per_page_mean": round(float(df.n_text_lines.mean()), 1),
        "pages_without_text_lines": int((df.n_text_lines == 0).sum()),
        "archives": df.archive_id.value_counts().to_dict(),
        "fonds": int(df.fond_id.nunique()),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    ax[0, 0].scatter(df.orig_w, df.orig_h, s=4, alpha=0.4)
    ax[0, 0].set(title="Размер оригиналов, px", xlabel="ширина", ylabel="высота")
    ax[0, 1].hist(df.n_text_lines, bins=50, color="#4c72b0")
    ax[0, 1].set(title="Строк текста (text_line) на странице", xlabel="строк", ylabel="страниц")
    df.archive_id.value_counts().plot.bar(ax=ax[1, 0], color="#55a868")
    ax[1, 0].set(title="Страниц по архивам (2-е поле имени файла)", xlabel="id архива", ylabel="страниц")
    ax[1, 1].hist(df.saturation, bins=50, color="#c44e52")
    ax[1, 1].axvline(25, color="k", ls="--")
    ax[1, 1].set(title="Средняя насыщенность (цвет / ч-б скан)", xlabel="S (HSV)", ylabel="страниц")
    plt.tight_layout()
    plt.savefig(out / "eda_overview.png", dpi=110)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.hist([h for h in heights if h < 150], bins=60, color="#8172b2")
    plt.title("Высота строк text_line (px, после ресайза)")
    plt.savefig(out / "text_line_heights.png", dpi=110)
    plt.close()

    random.seed(0)
    contact_sheet(random.sample(list(df.file), min(48, len(df))), prep / "images", out / "random_pages.jpg")
    # копия в общую папку данных: её показывает веб-интерфейс участника 3
    shared = DATA / "reports" / "eda"
    if shared.resolve() != out.resolve():
        shared.mkdir(parents=True, exist_ok=True)
        import shutil
        for f in ("summary.json", "eda_overview.png", "random_pages.jpg", "text_line_heights.png"):
            shutil.copy(out / f, shared / f)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Графики сохранены в {out} (копия: {shared})")


if __name__ == "__main__":
    main()
