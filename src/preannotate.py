"""
Шаг 3в. Предразметка моделью (ускоряет разметку подписей).

Подписи эвристиками ищутся плохо, поэтому после ручной разметки небольшой
затравки (manual.csv, ~30 страниц) обучаем на ней «черновую» модель и
прогоняем её по ещё не размеченным страницам. Её находки становятся кандидатами,
которые проверяются тем же инструментом, что и кандидаты CV:

  python src/preannotate.py --n-random 300 --epochs 50
  python src/review_candidates.py --candidates data/candidates/model_candidates.csv sheets --cls signature
  python src/review_candidates.py --candidates data/candidates/model_candidates.csv mark --sheet model_signature_000 --label signature --accept 3 8 15
  python src/review_candidates.py --candidates data/candidates/model_candidates.csv apply
      -> data/annotations/from_model.csv и model_pages.txt (страницы, где просмотрено всё)

Какие страницы прогоняются: все страницы с подтверждёнными печатями (на них чаще всего
есть и подписи) + --n-random случайных остальных; уже размеченные вручную пропускаются.
"""
import argparse
import os
import random
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image, ImageFile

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
CLASSES = ["stamp", "signature"]


def read_list(p):
    return set(p.read_text(encoding="utf-8").split()) if p.exists() else set()


def make_seed_dataset(ann_dir, img_dir, out, img_size=1024):
    """Мини-датасет YOLO из страниц, размеченных вручную полностью (обе метки)."""
    pages = sorted(read_list(ann_dir / "manual_pages.txt"))
    if not pages:
        raise SystemExit("Нет ручной затравки: data/annotations/manual_pages.txt пуст")
    parts = [pd.read_csv(ann_dir / n) for n in ("manual.csv", "from_candidates.csv") if (ann_dir / n).exists()]
    ann = pd.concat(parts)
    ann = ann[ann.file.isin(pages)]
    if out.exists():
        shutil.rmtree(out)
    for s in ("train", "val"):
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)
    rnd = random.Random(0)
    val = set(rnd.sample(pages, max(2, len(pages) // 6)))
    for p in pages:
        s = "val" if p in val else "train"
        im = Image.open(img_dir / p).convert("RGB")
        im.thumbnail((img_size, img_size))
        im.save(out / "images" / s / p, quality=92)
        rows = [f"{CLASSES.index(r.cls)} {(r.x1 + r.x2) / 2:.6f} {(r.y1 + r.y2) / 2:.6f} {r.x2 - r.x1:.6f} {r.y2 - r.y1:.6f}"
                for r in ann[ann.file == p].itertuples()]
        (out / "labels" / s / (Path(p).stem + ".txt")).write_text("\n".join(rows), encoding="utf-8")
    # мало данных: учим на всём, val - для контроля
    (out / "data.yaml").write_text("train: [images/train, images/val]\nval: images/val\n"
                                   "names:\n  0: stamp\n  1: signature\n", encoding="utf-8")
    return out / "data.yaml", len(pages)


def known_boxes(ann_dir):
    parts = [pd.read_csv(p) for p in [ann_dir / "manual.csv", *sorted(ann_dir.glob("from_*.csv"))]
             if p.exists() and p.stat().st_size > 0]
    df = pd.concat(parts) if parts else pd.DataFrame(columns=["file", "cls", "x1", "y1", "x2", "y2"])
    return {f: g[["cls", "x1", "y1", "x2", "y2"]].values.tolist() for f, g in df.groupby("file")}


def overlap(box, cls, known, thr=0.2):
    for kc, x1, y1, x2, y2 in known:
        if kc != cls:
            continue
        ix = max(0, min(box[2], x2) - max(box[0], x1))
        iy = max(0, min(box[3], y2) - max(box[1], y1))
        inter = ix * iy
        u = (box[2] - box[0]) * (box[3] - box[1]) + (x2 - x1) * (y2 - y1) - inter
        if u > 0 and inter / u > thr:
            return True
    return False


def relabel(a):
    """Модель уже обучена: ищем на размеченных страницах объекты, пропущенные при разметке."""
    from ultralytics import YOLO
    # страницы датасета: из split.csv (если датасет уже собран участником 3), иначе все проверенные страницы
    split = DATA / "dataset" / "split.csv"
    if split.exists():
        pages = sorted(pd.read_csv(split).file)
    else:
        pages = sorted(read_list(DATA / "annotations" / "manual_pages.txt")
                       | read_list(DATA / "annotations" / "model_pages.txt"))
    if not pages:
        raise SystemExit("Нет проверенных страниц: сначала выполните предразметку и её проверку")
    img_dir = Path(a.prepared) / "images"
    known = known_boxes(DATA / "annotations")
    # модель: --seed-model, иначе итоговая модель участника 3 из общей папки, иначе черновая модель этого репозитория
    candidates = [a.seed_model, DATA / "models" / "best.pt", ROOT / "models" / "draft.pt"]
    model_path = next((str(c) for c in candidates if c and Path(c).exists()), None)
    if model_path is None:
        raise SystemExit("Не найдена модель: передайте --seed-model путь/к/best.pt")
    print(f"Модель для доразметки: {model_path}; страниц: {len(pages)}")
    model = YOLO(model_path)
    rows = []
    for i in range(0, len(pages), 16):
        batch = pages[i:i + 16]
        for f, r in zip(batch, model.predict([str(img_dir / p) for p in batch], conf=a.conf, imgsz=a.imgsz,
                                             device=a.device, verbose=False)):
            h, w = r.orig_shape
            for b in r.boxes:
                cls = model.names[int(b.cls)]
                if a.cls != "all" and cls != a.cls:
                    continue
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
                if overlap((x1 / w, y1 / h, x2 / w, y2 / h), cls, known.get(f, [])):
                    continue
                rows.append({"file": f, "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2), "w": w, "h": h,
                             "cls": cls, "method": "relabel", "score": round(float(b.conf), 3)})
        print(f"  {min(i + 16, len(pages))}/{len(pages)}", flush=True)
    df = pd.DataFrame(rows, columns=["file", "x1", "y1", "x2", "y2", "w", "h", "cls", "method", "score"])
    df.insert(0, "cand_id", [f"r{k:06d}" for k in range(1, len(df) + 1)])
    out = DATA / "candidates" / "relabel_candidates.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Новых кандидатов на размеченных страницах: {len(df)} -> {out}")
    print("Проверка: python src/review_candidates.py --candidates data/candidates/relabel_candidates.csv "
          "sheets --cls signature  ->  mark ...  ->  apply  (-> data/annotations/from_relabel_candidates.csv)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepared", default=str(DATA / "prepared"))
    ap.add_argument("--n-random", type=int, default=300, help="сколько случайных страниц без печатей добавить")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.03, help="низкий порог: лучше лишний кандидат, чем пропуск")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed-model", default=None, help="готовые веса черновой модели (пропустить обучение)")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--relabel", action="store_true",
                    help="доразметка: прогнать модель по страницам УЖЕ собранного датасета и предложить объекты, "
                         "которых нет в разметке -> data/candidates/relabel_candidates.csv")
    ap.add_argument("--cls", default="signature", choices=["stamp", "signature", "all"], help="для --relabel")
    a = ap.parse_args()
    if a.relabel:
        return relabel(a)

    from ultralytics import YOLO

    ann_dir, img_dir = DATA / "annotations", Path(a.prepared) / "images"
    model_path = a.seed_model
    if not model_path:
        yaml, n = make_seed_dataset(ann_dir, img_dir, DATA / "seed_dataset")
        print(f"Черновая модель: обучение на {n} страницах ручной затравки")
        YOLO("yolo11n.pt").train(data=str(yaml), epochs=a.epochs, imgsz=a.imgsz, batch=8, device=a.device,
                                 project=str(ROOT / "runs"), name="seed", exist_ok=True, fliplr=0.0,
                                 mosaic=0.5, patience=100, plots=False, verbose=False)
        model_path = ROOT / "runs" / "seed" / "weights" / "best.pt"
        (ROOT / "models").mkdir(exist_ok=True)
        shutil.copy(model_path, ROOT / "models" / "draft.pt")

    # страницы для прогона
    stamps = pd.read_csv(ann_dir / "from_candidates.csv") if (ann_dir / "from_candidates.csv").exists() else None
    done = read_list(ann_dir / "manual_pages.txt") | read_list(ann_dir / "model_pages.txt")
    allp = sorted(p.name for p in img_dir.glob("*.jpg"))
    stamp_pages = set(stamps.file) if stamps is not None else set()
    rest = sorted(set(allp) - stamp_pages - done)
    rnd = random.Random(a.seed)
    pages = sorted((stamp_pages - done) | set(rnd.sample(rest, min(a.n_random, len(rest)))))
    print(f"Прогон черновой модели по {len(pages)} страницам")

    model = YOLO(str(model_path))
    rows = []
    for i in range(0, len(pages), 16):
        batch = pages[i:i + 16]
        for f, r in zip(batch, model.predict([str(img_dir / p) for p in batch], conf=a.conf, imgsz=a.imgsz,
                                             device=a.device, verbose=False)):
            h, w = r.orig_shape
            for b in r.boxes:
                x1, y1, x2, y2 = [int(round(float(v))) for v in b.xyxy[0]]
                rows.append({"file": f, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "w": w, "h": h,
                             "cls": model.names[int(b.cls)], "method": "model", "score": round(float(b.conf), 3)})
        print(f"  {min(i + 16, len(pages))}/{len(pages)}", flush=True)
    out = DATA / "candidates"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=["file", "x1", "y1", "x2", "y2", "w", "h", "cls", "method", "score"])
    df.insert(0, "cand_id", [f"m{k:06d}" for k in range(1, len(df) + 1)])
    df.to_csv(out / "model_candidates.csv", index=False)
    (out / "model_candidates_pages.txt").write_text("\n".join(pages), encoding="utf-8")
    print("Кандидатов от модели:", df.cls.value_counts().to_dict(), "->", out / "model_candidates.csv")


if __name__ == "__main__":
    main()
