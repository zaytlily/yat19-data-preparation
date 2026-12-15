"""
Шаг 4б. Контроль качества готового датасета.

  * проверяет, что у каждой картинки есть файл разметки и координаты в диапазоне 0..1;
  * строит гистограммы размеров рамок по классам и число объектов по выборкам;
  * рисует случайные страницы с рамками (зелёный - печать, красный - подпись) для глазной проверки.

Пример:
  python src/check_dataset.py
Выход: reports/dataset/{dataset_stats.png, samples_*.jpg, problems.txt}
"""
import argparse
import os
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
ROOT = Path(__file__).resolve().parents[1]
def _data_dir():
    """Общая папка данных: переменная YAT19_DATA, иначе ../yat19_data рядом с репозиторием, иначе ./data."""
    env = os.environ.get("YAT19_DATA")
    if env:
        return Path(env)
    shared = ROOT.parent / "yat19_data"
    return shared if shared.exists() else ROOT / "data"


DATA = _data_dir()
NAMES = ["stamp", "signature"]
COLORS = [(0, 170, 0), (230, 0, 0)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(DATA / "dataset"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "dataset"))
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    ds, out = Path(a.dataset), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    problems, sizes, counts = [], {n: [] for n in NAMES}, {}
    labeled = {}
    for split in ("train", "val", "test"):
        counts[split] = [0, 0]
        for img in sorted((ds / "images" / split).glob("*.jpg")):
            lab = ds / "labels" / split / (img.stem + ".txt")
            if not lab.exists():
                problems.append(f"нет разметки: {img.name}")
                continue
            rows = [l.split() for l in lab.read_text(encoding="utf-8").splitlines() if l.strip()]
            for r in rows:
                c, cx, cy, w, h = int(r[0]), *map(float, r[1:])
                if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    problems.append(f"координаты вне 0..1: {lab.name}: {r}")
                counts[split][c] += 1
                sizes[NAMES[c]].append((w, h))
            if rows:
                labeled.setdefault(split, []).append((img, rows))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    x = range(3)
    ax[0].bar([i - 0.2 for i in x], [counts[s][0] for s in counts], 0.4, label="stamp", color="#2a9d8f")
    ax[0].bar([i + 0.2 for i in x], [counts[s][1] for s in counts], 0.4, label="signature", color="#e76f51")
    ax[0].set_xticks(list(x), list(counts))
    ax[0].set_title("Объектов по выборкам")
    ax[0].legend()
    for i, n in enumerate(NAMES):
        if sizes[n]:
            w, h = zip(*sizes[n])
            ax[1 + i].scatter(w, h, s=6, alpha=0.5, color="#2a9d8f" if i == 0 else "#e76f51")
        ax[1 + i].set(title=f"{n}: размер рамки (доля страницы)", xlabel="ширина", ylabel="высота")
    plt.tight_layout()
    plt.savefig(out / "dataset_stats.png", dpi=110)
    plt.close()

    random.seed(0)
    for split, items in labeled.items():
        pick = random.sample(items, min(a.n, len(items)))
        cell = 420
        cols = 4
        rows_n = (len(pick) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * cell, rows_n * cell), "white")
        for k, (img, rows) in enumerate(pick):
            im = Image.open(img).convert("RGB")
            W, H = im.size
            d = ImageDraw.Draw(im)
            for r in rows:
                c, cx, cy, w, h = int(r[0]), *map(float, r[1:])
                d.rectangle([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H],
                            outline=COLORS[c], width=max(3, W // 300))
            im.thumbnail((cell - 6, cell - 6))
            sheet.paste(im, ((k % cols) * cell + 3, (k // cols) * cell + 3))
        sheet.save(out / f"samples_{split}.jpg", quality=85)

    (out / "problems.txt").write_text("\n".join(problems) or "проблем не найдено", encoding="utf-8")
    print("Объектов [stamp, signature]:", counts)
    print(f"Проблем: {len(problems)}. Отчёт: {out}")


if __name__ == "__main__":
    main()
