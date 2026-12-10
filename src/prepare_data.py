"""
Шаг 1. Подготовка одного ZIP-пакета YAT-19.

Что делает:
  1. Принимает пакет изображений и пакет аннотаций (ZIP-архив ИЛИ уже распакованную папку).
  2. Сопоставляет каждую страницу (jpg) с её COCO-аннотацией (json) и строкой metadata.csv.
  3. Уменьшает страницы до --max-side пикселей по длинной стороне (оригиналы ~3500 px
     слишком велики для обучения на CPU) и сохраняет в data/prepared/images/.
  4. Пересчитывает рамки text_line (их дал PP-OCR в исходном датасете) в новый масштаб.
  5. Пишет manifest.csv (одна строка = одна страница) и text_lines.jsonl.

Пример:
  python src/prepare_data.py --images "../images%201" --jsons "../jsons%201" --meta ../metadata.csv
  python src/prepare_data.py --images images_1.zip --jsons jsons_1.zip --meta metadata.csv
"""
import argparse
import csv
import json
import os
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parents[1]
def _data_dir():
    """Общая папка данных: переменная YAT19_DATA, иначе ../yat19_data рядом с репозиторием, иначе ./data."""
    env = os.environ.get("YAT19_DATA")
    if env:
        return Path(env)
    shared = ROOT.parent / "yat19_data"
    return shared if shared.exists() else ROOT / "data"


DATA = _data_dir()


def unpack_if_zip(path: Path, dst: Path) -> Path:
    """Если path - zip, распаковывает его в dst (один раз) и возвращает папку."""
    if path.is_file() and path.suffix.lower() == ".zip":
        out = dst / path.stem
        if not out.exists():
            print(f"Распаковка {path.name} -> {out}")
            with zipfile.ZipFile(path) as z:
                z.extractall(out)
        return out
    if path.is_dir():
        return path
    sys.exit(f"Не найден путь: {path}")


def parse_name(stem: str) -> dict:
    """Имя файла YAT-19: <№>_<архив>_<фонд>_<...>_<id>. Берём архив и фонд для статистики."""
    parts = stem.split("_")
    return {
        "archive_id": parts[1] if len(parts) > 1 else "",
        "fond_id": parts[2] if len(parts) > 2 else "",
    }


def load_meta(meta_path):
    meta = {}
    if meta_path and Path(meta_path).exists():
        with open(meta_path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                meta[Path(row["filename"]).stem] = row.get("date_text", "")
    return meta


def process_one(args):
    img_path, json_path, out_dir, max_side, quality = args
    stem = img_path.stem
    out_path = out_dir / f"{stem}.jpg"
    try:
        im = Image.open(img_path)
        ow, oh = im.size
        scale = min(1.0, max_side / max(ow, oh))
        nw, nh = round(ow * scale), round(oh * scale)
        small_im = None
        if out_path.exists():  # уже уменьшена в прошлом прогоне; битую (прерванную) пересоздаём
            try:
                small_im = Image.open(out_path)
                small_im.load()
                small_im = small_im.convert("RGB")
            except Exception:
                small_im = None
        if small_im is None:
            im.draft("RGB", (nw, nh))  # быстрое JPEG-декодирование в уменьшенном масштабе
            small_im = im.convert("RGB").resize((nw, nh), Image.LANCZOS)
            tmp = out_path.with_suffix(".tmp")
            small_im.save(tmp, format="JPEG", quality=quality)
            os.replace(tmp, out_path)  # атомарная запись: прерывание не оставит битый файл
        im = small_im
        # цветная ли страница: средняя насыщенность (сканы бывают ч/б и цветные)
        small = np.asarray(im.resize((256, int(256 * nh / nw))).convert("HSV"))
        sat = float(small[..., 1].mean())
        bright = float(small[..., 2].mean())

        lines = []
        if json_path is not None and json_path.exists():
            d = json.loads(json_path.read_text(encoding="utf-8"))
            jw = d["images"][0].get("width", ow)
            k = nw / jw
            for a in d.get("annotations", []):
                x, y, w, h = a["bbox"]
                lines.append([round(x * k, 1), round(y * k, 1), round(w * k, 1), round(h * k, 1),
                              round(a.get("score", 1.0), 3)])
        row = {"file": out_path.name, "orig_w": ow, "orig_h": oh, "w": nw, "h": nh,
               "scale": round(scale, 5), "saturation": round(sat, 2), "brightness": round(bright, 2),
               "is_color": int(sat > 25), "n_text_lines": len(lines),
               "has_json": int(json_path is not None and json_path.exists()), **parse_name(stem)}
        return row, {"file": out_path.name, "lines": lines}, None
    except Exception as e:  # битые файлы не должны останавливать весь прогон
        return None, None, f"{img_path.name}: {e}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="ZIP или папка с jpg пакета")
    ap.add_argument("--jsons", required=True, help="ZIP или папка с json пакета")
    ap.add_argument("--meta", default=None, help="metadata.csv (необязательно)")
    ap.add_argument("--out", default=str(DATA / "prepared"))
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--limit", type=int, default=0, help="взять только первые N страниц (для отладки)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    out = Path(args.out)
    img_out = out / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    raw = DATA / "raw"
    img_dir = unpack_if_zip(Path(args.images), raw)
    js_dir = unpack_if_zip(Path(args.jsons), raw)

    images = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    jsons = {p.stem: p for p in js_dir.rglob("*.json")}
    if args.limit:
        images = images[: args.limit]
    print(f"Страниц: {len(images)}, аннотаций: {len(jsons)}")
    missing = [p.name for p in images if p.stem not in jsons]
    if missing:
        print(f"ВНИМАНИЕ: у {len(missing)} страниц нет json, например {missing[:3]}")

    meta = load_meta(args.meta)
    # Кэш уже обработанных страниц: прогон можно прервать и продолжить с того же места.
    cache_path = out / "_cache.jsonl"
    done = {}
    if cache_path.exists():
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done[r["row"]["file"]] = r
                except Exception:
                    pass
    todo = [p for p in images if f"{p.stem}.jpg" not in done]
    print(f"Уже обработано: {len(done)}, осталось: {len(todo)}")
    tasks = [(p, jsons.get(p.stem), img_out, args.max_side, args.quality) for p in todo]
    errors = []
    with Pool(args.workers) as pool, open(cache_path, "a", encoding="utf-8") as cache:
        for i, (row, ln, err) in enumerate(pool.imap(process_one, tasks, chunksize=8), 1):
            if err:
                errors.append(err)
                continue
            row["date_text"] = meta.get(Path(row["file"]).stem, "")
            rec = {"row": row, "lines": ln}
            done[row["file"]] = rec
            cache.write(json.dumps(rec, ensure_ascii=False) + "\n")
            cache.flush()
            if i % 250 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)}", flush=True)

    wanted = [f"{p.stem}.jpg" for p in images]
    rows = [done[f]["row"] for f in wanted if f in done]
    lines = [done[f]["lines"] for f in wanted if f in done]
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    with open(out / "text_lines.jsonl", "w", encoding="utf-8") as f:
        for ln in lines:
            f.write(json.dumps(ln, ensure_ascii=False) + "\n")
    (out / "errors.txt").write_text("\n".join(errors), encoding="utf-8")  # пустой файл = ошибок нет
    print(f"Готово: {len(rows)} страниц -> {out}. Ошибок: {len(errors)}")


if __name__ == "__main__":
    main()
