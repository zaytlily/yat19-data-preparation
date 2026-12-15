"""
Шаг 7б. Разбор ошибок детектора на тестовой выборке.

Сопоставляет предсказания с разметкой (IoU >= 0.5, жадно по уверенности) и выдаёт:
  * таблицу TP / FP / FN, precision и recall по классам при выбранном пороге;
  * recall в зависимости от размера объекта (маленькие / средние / крупные);
  * листы с вырезками ложных срабатываний (FP) и пропусков (FN) - чтобы понять,
    что путает модель (например, гербы бланков вместо печатей, обычный текст вместо подписи).

Пример:
  python src/analyze_errors.py --conf 0.25
Выход: reports/errors/{summary.json, fp_<класс>.jpg, fn_<класс>.jpg, matches.csv}
"""
import argparse
import csv
import json
import os
from pathlib import Path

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


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def crops_sheet(items, out, cell=220, cols=6):
    if not items:
        return
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * cell), "white")
    for k, (img, box, txt) in enumerate(items):
        im = Image.open(img).convert("RGB")
        W, H = im.size
        x1, y1, x2, y2 = box
        m = max(x2 - x1, y2 - y1) * 0.4
        c = im.crop((int(max(0, x1 - m)), int(max(0, y1 - m)), int(min(W, x2 + m)), int(min(H, y2 + m))))
        d = ImageDraw.Draw(c)
        d.rectangle([x1 - max(0, x1 - m), y1 - max(0, y1 - m), x2 - max(0, x1 - m), y2 - max(0, y1 - m)],
                    outline=(255, 0, 0), width=3)
        c.thumbnail((cell - 6, cell - 22))
        X, Y = (k % cols) * cell, (k // cols) * cell
        sheet.paste(c, (X + 3, Y + 18))
        ImageDraw.Draw(sheet).text((X + 3, Y + 2), txt[:34], fill=(0, 0, 200))
    sheet.save(out, quality=85)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(ROOT / "models" / "best.pt"))
    ap.add_argument("--dataset", default=str(DATA / "dataset"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(a.model)
    ds = Path(a.dataset)
    out = ROOT / "reports" / "errors"
    out.mkdir(parents=True, exist_ok=True)
    imgs = sorted((ds / "images" / a.split).glob("*.jpg"))
    stats = {n: {"tp": 0, "fp": 0, "fn": 0} for n in NAMES}
    by_size = {n: {s: [0, 0] for s in ("small", "medium", "large")} for n in NAMES}
    fp_items, fn_items, rows = {n: [] for n in NAMES}, {n: [] for n in NAMES}, []
    for img in imgs:
        W, H = Image.open(img).size
        gts = []
        lab = ds / "labels" / a.split / (img.stem + ".txt")
        for line in lab.read_text(encoding="utf-8").splitlines():
            if line.strip():
                c, cx, cy, w, h = line.split()
                c, cx, cy, w, h = int(c), float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
                gts.append((c, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)))
        r = model.predict(str(img), conf=a.conf, imgsz=a.imgsz, device=a.device, verbose=False)[0]
        preds = sorted([(int(b.cls), float(b.conf), tuple(map(float, b.xyxy[0]))) for b in r.boxes], key=lambda t: -t[1])
        used = set()
        for c, conf, box in preds:
            best, bi = 0.0, None
            for gi, (gc, gbox) in enumerate(gts):
                if gc == c and gi not in used:
                    v = iou(box, gbox)
                    if v > best:
                        best, bi = v, gi
            n = NAMES[c]
            if best >= 0.5:
                used.add(bi)
                stats[n]["tp"] += 1
                rows.append([img.name, n, "TP", round(conf, 3), round(best, 3)])
            else:
                stats[n]["fp"] += 1
                fp_items[n].append((img, box, f"{img.stem[:20]} {conf:.2f}"))
                rows.append([img.name, n, "FP", round(conf, 3), round(best, 3)])
        for gi, (gc, gbox) in enumerate(gts):
            n = NAMES[gc]
            area = (gbox[2] - gbox[0]) * (gbox[3] - gbox[1]) / (W * H)
            size = "small" if area < 0.002 else "medium" if area < 0.01 else "large"
            by_size[n][size][1] += 1
            if gi in used:
                by_size[n][size][0] += 1
            else:
                stats[n]["fn"] += 1
                fn_items[n].append((img, gbox, img.stem[:30]))
                rows.append([img.name, n, "FN", "", ""])

    summary = {"split": a.split, "conf": a.conf, "iou": 0.5, "classes": {}}
    for n in NAMES:
        s = stats[n]
        p = s["tp"] / (s["tp"] + s["fp"]) if s["tp"] + s["fp"] else 0.0
        rc = s["tp"] / (s["tp"] + s["fn"]) if s["tp"] + s["fn"] else 0.0
        summary["classes"][n] = {**s, "precision": round(p, 3), "recall": round(rc, 3),
                                 "f1": round(2 * p * rc / (p + rc), 3) if p + rc else 0.0,
                                 "recall_by_size": {k: (round(v[0] / v[1], 3) if v[1] else None, v[1])
                                                    for k, v in by_size[n].items()}}
        crops_sheet(fp_items[n][:36], out / f"fp_{n}.jpg")
        crops_sheet(fn_items[n][:36], out / f"fn_{n}.jpg")
    with open(out / "matches.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "cls", "result", "conf", "iou"])
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Разбор ошибок: {out}")


if __name__ == "__main__":
    main()
