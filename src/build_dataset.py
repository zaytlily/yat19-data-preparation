"""
Шаг 4. Сборка обучающего датасета YOLO из всей проверенной разметки.

Источники (data/annotations/):
  from_candidates.csv  - печати/подписи, подтверждённые при просмотре кандидатов CV;
  from_model.csv       - объекты, подтверждённые при просмотре предсказаний модели
                         (раунды предразметки моделью, см. src/predict.py --as-candidates);
  manual.csv           - рамки, нарисованные вручную (Label Studio или вручную).
Какие страницы берутся в датасет:
  manual_pages.txt     - страницы, размеченные вручную полностью;
  model_pages.txt      - страницы, на которых просмотрены все предсказания модели.
  (печати проверены на ВСЕХ страницах пакета через кандидатов, поэтому их рамки
   добавляются на любую выбранную страницу.)
Дубли одного объекта из разных источников сливаются (IoU > 0.5).

Разбиение train/val/test 70/15/15 по страницам, со стратификацией
(есть печать / есть подпись / пусто), seed фиксирован.

Выход: data/dataset/{images,labels}/{train,val,test}, data.yaml, stats.json, annotations_all.csv

Пример:
  python src/build_dataset.py
  python src/build_dataset.py --img-size 1280
"""
import argparse
import os
import json
import random
import shutil
from multiprocessing import Pool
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


def iou(a, b):
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    u = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    return inter / u if u > 0 else 0.0


def copy_image(job):
    src, dst, size = job
    im = Image.open(src).convert("RGB")
    if max(im.size) > size:
        im.thumbnail((size, size), Image.LANCZOS)
    im.save(dst, quality=92)


def read_list(p):
    return set(p.read_text(encoding="utf-8").split()) if p.exists() else set()


def load_annotations(ann_dir):
    parts = []
    # порядок важен: при слиянии дублей остаётся рамка из более «точного» источника
    names = ["manual.csv", "from_relabel_candidates.csv", "from_model.csv", "from_candidates.csv"]
    names += sorted(p.name for p in ann_dir.glob("from_*.csv") if p.name not in names)
    for name in names:
        p = ann_dir / name
        if p.exists() and p.stat().st_size > 0:
            df = pd.read_csv(p)
            if len(df):
                parts.append(df)
    if not parts:
        raise SystemExit("Нет разметки в data/annotations/")
    df = pd.concat(parts, ignore_index=True)
    for c in ("x1", "y1", "x2", "y2"):
        df[c] = df[c].clip(0, 1)
    df = df[(df.x2 - df.x1 > 0.003) & (df.y2 - df.y1 > 0.003) & df.cls.isin(CLASSES)]
    # страницы, проверенные вручную целиком: на них верим только ручной разметке
    manual_pages = read_list(ann_dir / "manual_pages.txt")
    if manual_pages:
        is_manual = df.source.astype(str).str.startswith("manual")
        df = df[~df.file.isin(manual_pages) | is_manual]
    keep = []
    n_nested = 0
    for (_, _), g in df.groupby(["file", "cls"], sort=False):
        kept = []
        for r in g.itertuples():
            if all(iou(r, k) <= 0.5 for k in kept):
                kept.append(r)
        # вложенные рамки одного объекта (вся подпись + её часть): объединяем в одну
        kept.sort(key=lambda r: -(r.x2 - r.x1) * (r.y2 - r.y1))
        final = []
        for r in kept:
            for k in final:
                if overlap_small(r, k) > 0.6:
                    df.loc[k.Index, ["x1", "y1", "x2", "y2"]] = [min(r.x1, k.x1), min(r.y1, k.y1),
                                                                 max(r.x2, k.x2), max(r.y2, k.y2)]
                    n_nested += 1
                    break
            else:
                final.append(r)
        keep += [k.Index for k in final]
    if n_nested:
        print(f"Убрано вложенных рамок-дублей: {n_nested}")
    return df.loc[sorted(keep)].reset_index(drop=True)


def overlap_small(a, b):
    """Площадь пересечения / площадь меньшей рамки."""
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    small = min((a.x2 - a.x1) * (a.y2 - a.y1), (b.x2 - b.x1) * (b.y2 - b.y1))
    return ix * iy / small if small > 0 else 0.0


def split_pages(pages, ann, seed, val, test):
    has = ann.groupby("file").cls.agg(lambda s: "+".join(sorted(set(s))))
    strata = {}
    for p in pages:
        strata.setdefault(has.get(p, "empty"), []).append(p)
    rnd = random.Random(seed)
    out = {}
    for _, ps in sorted(strata.items()):
        ps = sorted(ps)
        rnd.shuffle(ps)
        n = len(ps)
        n_test = max(1, round(n * test)) if n >= 5 else 0
        n_val = max(1, round(n * val)) if n >= 5 else 0
        for i, p in enumerate(ps):
            out[p] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepared", default=str(DATA / "prepared"))
    ap.add_argument("--annotations", default=str(DATA / "annotations"))
    ap.add_argument("--out", default=str(DATA / "dataset"))
    ap.add_argument("--img-size", type=int, default=1280, help="длинная сторона картинок датасета")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    ann_dir, out = Path(a.annotations), Path(a.out)
    ann = load_annotations(ann_dir)
    pages = read_list(ann_dir / "manual_pages.txt") | read_list(ann_dir / "model_pages.txt")
    if not pages:
        raise SystemExit("Не выбрано ни одной полностью проверенной страницы (manual_pages.txt / model_pages.txt)")
    ann = ann[ann.file.isin(pages)].reset_index(drop=True)

    # если состав страниц не менялся, старое разбиение сохраняется (метрики сравнимы между раундами)
    old_split = {}
    if (out / "annotations_all.csv").exists():
        try:
            o = pd.read_csv(out / "split.csv")
            old_split = dict(zip(o.file, o.split))
        except Exception:
            pass
    new_pages = [p for p in pages if p not in old_split]
    split = {p: s for p, s in old_split.items() if p in pages}
    split.update(split_pages(new_pages, ann, a.seed, a.val, a.test))

    if out.exists():
        try:
            shutil.rmtree(out)
        except PermissionError:  # удаление запрещено - перезаписываем файлы на месте
            print("Не удалось удалить старый датасет, файлы будут перезаписаны")
            for f in out.rglob("*"):
                if f.is_file() and f.parent.name in ("train", "val", "test") and f.stem not in {Path(p).stem for p in pages}:
                    print(f"  ВНИМАНИЕ: лишний файл остался: {f}")
    for s in ("train", "val", "test"):
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)
    img_dir = Path(a.prepared) / "images"
    jobs = []
    for p in sorted(pages):
        s = split[p]
        lines = []
        for r in ann[ann.file == p].itertuples():
            cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
            lines.append(f"{CLASSES.index(r.cls)} {cx:.6f} {cy:.6f} {r.x2 - r.x1:.6f} {r.y2 - r.y1:.6f}")
        (out / "labels" / s / (Path(p).stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
        jobs.append((img_dir / p, out / "images" / s / p, a.img_size))
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for i, _ in enumerate(pool.imap_unordered(copy_image, jobs, chunksize=8), 1):
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)

    (out / "data.yaml").write_text(
        # без ключа path: Ultralytics берёт папку, где лежит сам data.yaml -> датасет можно переносить
        "train: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n  0: stamp\n  1: signature\n", encoding="utf-8")
    ann.assign(split=ann.file.map(split)).to_csv(out / "annotations_all.csv", index=False)
    pd.DataFrame({"file": list(split), "split": list(split.values())}).to_csv(out / "split.csv", index=False)

    stats = {"pages": len(pages), "objects": int(len(ann))}
    for s in ("train", "val", "test"):
        ps = [p for p in pages if split[p] == s]
        sub = ann[ann.file.isin(ps)]
        stats[s] = {"pages": len(ps), "stamp": int((sub.cls == "stamp").sum()),
                    "signature": int((sub.cls == "signature").sum()),
                    "empty_pages": int(len(set(ps) - set(sub.file)))}
    stats["sources"] = ann.source.str.split(":").str[0].value_counts().to_dict()
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"Датасет: {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
