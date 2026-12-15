"""
Шаг 6. Применение детектора к страницам пакета.

  python src/predict.py --source data/prepared/images            # все страницы
  python src/predict.py --source some_page.jpg --save-vis          # одна страница + картинка с рамками
  python src/predict.py --pages list.txt --as-candidates --conf 0.1
      -> data/candidates/model_candidates.csv в формате кандидатов: эти предсказания можно
         просмотреть тем же инструментом src/review_candidates.py (предразметка моделью).

Выход по умолчанию: reports/predictions.csv
  file,cls,conf,x1,y1,x2,y2 (пиксели страницы), w,h
"""
import argparse
import os
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
def _data_dir():
    """Общая папка данных: переменная YAT19_DATA, иначе ../yat19_data рядом с репозиторием, иначе ./data."""
    env = os.environ.get("YAT19_DATA")
    if env:
        return Path(env)
    shared = ROOT.parent / "yat19_data"
    return shared if shared.exists() else ROOT / "data"


DATA = _data_dir()
COLORS = {"stamp": (0, 90, 255), "signature": (230, 0, 0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(ROOT / "models" / "best.pt"))
    ap.add_argument("--source", default=str(DATA / "prepared" / "images"), help="папка или файл")
    ap.add_argument("--pages", default=None, help="txt со списком файлов из --source")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=str(ROOT / "reports" / "predictions.csv"))
    ap.add_argument("--as-candidates", action="store_true")
    ap.add_argument("--save-vis", action="store_true", help="сохранить картинки с рамками в reports/vis")
    ap.add_argument("--keep-nested", action="store_true", help="не убирать вложенные рамки одного класса")
    a = ap.parse_args()

    from PIL import Image, ImageDraw
    from ultralytics import YOLO
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from postprocess import suppress_nested

    src = Path(a.source)
    if src.is_file():
        files = [src]
    else:
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if a.pages:
        want = {l.strip() for l in open(a.pages, encoding="utf-8") if l.strip()}
        files = [f for f in files if f.name in want]
    print(f"Страниц: {len(files)}")
    model = YOLO(a.model)
    names = model.names
    rows = []
    vis_dir = ROOT / "reports" / "vis"
    if a.save_vis:
        vis_dir.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(files), 16):
        batch = files[i:i + 16]
        for f, r in zip(batch, model.predict([str(p) for p in batch], conf=a.conf, imgsz=a.imgsz,
                                             device=a.device, verbose=False)):
            h, w = r.orig_shape
            dets = [(names[int(b.cls)], float(b.conf), tuple(float(v) for v in b.xyxy[0])) for b in r.boxes]
            if not a.keep_nested:
                dets = suppress_nested(dets)
            for name, conf, (x1, y1, x2, y2) in dets:
                rows.append({"file": f.name, "cls": name, "conf": round(conf, 3), "x1": round(x1, 1),
                             "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1), "w": w, "h": h})
            if a.save_vis:
                im = Image.open(f).convert("RGB")
                d = ImageDraw.Draw(im)
                for row in rows:
                    if row["file"] == f.name:
                        c = COLORS.get(row["cls"], (0, 160, 0))
                        d.rectangle([row["x1"], row["y1"], row["x2"], row["y2"]], outline=c, width=4)
                        d.text((row["x1"] + 3, max(0, row["y1"] - 12)), f"{row['cls']} {row['conf']:.2f}", fill=c)
                im.save(vis_dir / f.name, quality=85)
        print(f"  {min(i + 16, len(files))}/{len(files)}", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.as_candidates:
        out = DATA / "candidates" / "model_candidates.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        fields = ["cand_id", "file", "x1", "y1", "x2", "y2", "w", "h", "cls", "method", "score"]
        with open(out, "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=fields)
            wr.writeheader()
            for k, r in enumerate(rows, 1):
                wr.writerow({"cand_id": f"m{k:06d}", "file": r["file"], "x1": int(r["x1"]), "y1": int(r["y1"]),
                             "x2": int(r["x2"]), "y2": int(r["y2"]), "w": r["w"], "h": r["h"], "cls": r["cls"],
                             "method": "model", "score": r["conf"]})
        if a.pages:  # какие страницы просмотрены целиком (для build_dataset: model_pages.txt)
            (DATA / "candidates" / "model_candidates_pages.txt").write_text(
                "\n".join(f.name for f in files), encoding="utf-8")
    else:
        with open(out, "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=["file", "cls", "conf", "x1", "y1", "x2", "y2", "w", "h"])
            wr.writeheader()
            wr.writerows(rows)
    from collections import Counter
    print("Найдено:", dict(Counter(r["cls"] for r in rows)), "->", out)


if __name__ == "__main__":
    main()
