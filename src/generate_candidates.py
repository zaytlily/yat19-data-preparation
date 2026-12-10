"""
Шаг 2. Автоматическая предразметка: поиск КАНДИДАТОВ печатей и подписей классическим CV.

Готовой разметки печатей/подписей в YAT-19 нет (есть только text_line от PP-OCR),
поэтому сначала находим кандидатов эвристиками, а человек потом их подтверждает
(см. src/review_candidates.py). Эвристики дают высокую полноту для печатей и
служат подсказкой для подписей; окончательное решение всегда за человеком.

Печать (stamp):
  * color  - цветные оттиски: синие/фиолетовые/красные пятна на цветных сканах (HSV),
             рамка доращивается по «слабой» маске того же цвета;
  * circle - круглые печати на любых сканах: преобразование Хафа + проверка,
             что по окружности действительно идёт контур (кольцо), а снаружи - нет.
Подпись (signature):
  * sig_cc - крупные разреженные связные компоненты чернил (росчерки), высота которых
             в 1.6-5 раз больше медианной высоты строки text_line.

Выход: data/candidates/candidates.csv
  cand_id,file,x1,y1,x2,y2,w,h,cls,method,score   (координаты в пикселях data/prepared/images)

Пример:
  python src/generate_candidates.py
  python src/generate_candidates.py --limit 200
"""
import argparse
import csv
import json
import os
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
def _data_dir():
    """Общая папка данных: переменная YAT19_DATA, иначе ../yat19_data рядом с репозиторием, иначе ./data."""
    env = os.environ.get("YAT19_DATA")
    if env:
        return Path(env)
    shared = ROOT.parent / "yat19_data"
    return shared if shared.exists() else ROOT / "data"


DATA = _data_dir()


# ----------------------------------------------------------------------------- печати
def ring_coverage(edges, x, y, r, n=90):
    """Доля точек окружности (x, y, r), попадающих на контур (edges уже расширены)."""
    H, W = edges.shape
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    px = np.clip(np.round(x + r * np.cos(a)).astype(int), 0, W - 1)
    py = np.clip(np.round(y + r * np.sin(a)).astype(int), 0, H - 1)
    return float((edges[py, px] > 0).mean())


def circle_candidates(bgr, max_n=2, min_cov=0.8, work=800):
    H, W = bgr.shape[:2]
    k = work / max(H, W)
    g = cv2.cvtColor(cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g = cv2.medianBlur(g, 3)
    edges = cv2.dilate(cv2.Canny(g, 40, 120), np.ones((3, 3), np.uint8))
    rmin, rmax = int(work * 0.02), int(work * 0.07)
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1, minDist=rmax * 2, param1=120, param2=25,
                         minRadius=rmin, maxRadius=rmax)
    out = []
    if c is None:
        return out
    for x, y, r in c[0][:40]:
        cov = ring_coverage(edges, x, y, r)
        cov_out = ring_coverage(edges, x, y, r * 1.3)
        if cov >= min_cov and cov - cov_out >= 0.25:
            x, y, r = x / k, y / k, r / k
            p = r * 0.12
            out.append(dict(x1=max(0, x - r - p), y1=max(0, y - r - p), x2=min(W, x + r + p),
                            y2=min(H, y + r + p), cls="stamp", method="circle", score=cov - cov_out))
    out.sort(key=lambda d: -d["score"])
    return out[:max_n]


def color_masks(hsv, loose=False):
    h, s, v = cv2.split(hsv)
    smin_b, smin_r = (25, 50) if loose else (45, 90)
    blue = (h >= 95) & (h <= 170) & (s >= smin_b) & (v >= 50)
    red = ((h <= 6) | (h >= 170)) & (s >= smin_r) & (v >= 60)
    return {"blue": blue, "red": red}


def color_candidates(bgr):
    H, W = bgr.shape[:2]
    side = max(H, W)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    strict, loose = color_masks(hsv), color_masks(hsv, loose=True)
    out = []
    for name in ("blue", "red"):
        m = cv2.morphologyEx(strict[name].astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        k = max(3, side // 120)
        mc = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        n, _, st, _ = cv2.connectedComponentsWithStats(mc)
        for i in range(1, n):
            x, y, w, h, _ = st[i]
            if w < side * 0.015 or h < side * 0.015 or w > side * 0.25 or h > side * 0.25:
                continue
            # доращивание рамки: бледные края оттиска видны только в «слабой» маске
            gx1, gy1 = max(0, x - w // 2), max(0, y - h // 2)
            gx2, gy2 = min(W, x + w + w // 2), min(H, y + h + h // 2)
            lm = cv2.morphologyEx(loose[name][gy1:gy2, gx1:gx2].astype(np.uint8) * 255, cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            n2, lab2, st2, _ = cv2.connectedComponentsWithStats(lm)
            ids = set(np.unique(lab2[y - gy1:y - gy1 + h, x - gx1:x - gx1 + w])) - {0}
            if ids:
                xs = [st2[j][0] for j in ids] + [st2[j][0] + st2[j][2] for j in ids]
                ys = [st2[j][1] for j in ids] + [st2[j][1] + st2[j][3] for j in ids]
                x, y = gx1 + min(xs), gy1 + min(ys)
                w, h = gx1 + max(xs) - x, gy1 + max(ys) - y
            ar = w / max(h, 1)
            if ar < 0.35 or ar > 3.0 or w > side * 0.3 or h > side * 0.3:
                continue
            fill = float((m[y:y + h, x:x + w] > 0).mean())
            if fill < 0.03 or fill > 0.55:  # >0.55 - сплошные заливки (цветовые шкалы сканера, марки)
                continue
            p = int(max(w, h) * 0.05)
            out.append(dict(x1=max(0, x - p), y1=max(0, y - p), x2=min(W, x + w + p), y2=min(H, y + h + p),
                            cls="stamp", method="color_" + name, score=min(1.0, fill * 3)))
    return out


# ----------------------------------------------------------------------------- подписи
def signature_candidates(bgr, lines, max_n=3):
    H, W = bgr.shape[:2]
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mh = float(np.median([l[3] for l in lines])) if lines else H / 60
    mh = max(10.0, min(mh, H / 25))
    b = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 18)
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    k = max(3, int(mh * 0.25))
    d = cv2.dilate(b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, _, st, _ = cv2.connectedComponentsWithStats(d, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        if h < 1.6 * mh or h > 5 * mh or w < 2.5 * mh or w > 14 * mh:
            continue
        if y < 0.12 * H or y + h > 0.98 * H or x < 0.02 * W or x + w > 0.98 * W:
            continue
        sub = b[y:y + h, x:x + w] > 0
        dens = float(sub.mean())
        if dens > 0.22 or dens < 0.03:
            continue
        if sub.mean(0).max() > 0.8 or sub.mean(1).max() > 0.8:  # линии таблиц и рамки
            continue
        p = int(mh * 0.2)
        out.append(dict(x1=max(0, x - p), y1=max(0, y - p), x2=min(W, x + w + p), y2=min(H, y + h + p),
                        cls="signature", method="sig_cc", score=(h / mh) * 0.5 + (0.15 - abs(dens - 0.09)) * 5))
    out.sort(key=lambda c: -c["score"])
    return out[:max_n]


# ----------------------------------------------------------------------------- общее
def iou(a, b):
    ix = max(0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    iy = max(0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    inter = ix * iy
    ua = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - inter
    return inter / ua if ua > 0 else 0.0


def nms(cands, thr=0.3):
    """Убираем дубли: круглая рамка точнее цветной, поэтому circle идёт первым."""
    order = sorted(cands, key=lambda c: (c["method"] != "circle", -c["score"]))
    keep = []
    for c in order:
        if all(iou(c, k) < thr for k in keep if k["cls"] == c["cls"]):
            keep.append(c)
    return keep


def process(args):
    file, img_dir, is_color, lines, sig_per_page = args
    bgr = cv2.imread(str(img_dir / file))
    if bgr is None:
        return file, []
    c = circle_candidates(bgr)
    if is_color:
        c += color_candidates(bgr)
    c = nms(c)
    if sig_per_page > 0:
        c += signature_candidates(bgr, lines, max_n=sig_per_page)
    H, W = bgr.shape[:2]
    for x in c:
        x.update(file=file, w=W, h=H, score=round(float(x["score"]), 3),
                 **{k: int(round(x[k])) for k in ("x1", "y1", "x2", "y2")})
    return file, c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepared", default=str(DATA / "prepared"))
    ap.add_argument("--out", default=str(DATA / "candidates"))
    ap.add_argument("--sig-per-page", type=int, default=2, help="сколько кандидатов-подписей брать со страницы")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--fresh", action="store_true", help="игнорировать кэш и пересчитать всё заново")
    args = ap.parse_args()

    prep, out = Path(args.prepared), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(prep / "manifest.csv", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    lines = {}
    with open(prep / "text_lines.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            lines[r["file"]] = r["lines"]
    if args.limit:
        manifest = manifest[: args.limit]

    # кэш для продолжения после прерывания
    cache_path = out / "_cache.jsonl"
    done = {}
    if args.fresh and cache_path.exists():
        cache_path.write_text("", encoding="utf-8")
    if cache_path.exists():
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done[r["file"]] = r["cands"]
                except Exception:
                    pass
    todo = [m for m in manifest if m["file"] not in done]
    print(f"Страниц: {len(manifest)}, уже обработано: {len(manifest) - len(todo)}")
    tasks = [(m["file"], prep / "images", int(m["is_color"]), lines.get(m["file"], []), args.sig_per_page)
             for m in todo]
    with Pool(args.workers) as pool, open(cache_path, "a", encoding="utf-8") as cache:
        for i, (file, cands) in enumerate(pool.imap_unordered(process, tasks, chunksize=4), 1):
            done[file] = cands
            cache.write(json.dumps({"file": file, "cands": cands}, ensure_ascii=False) + "\n")
            cache.flush()
            if i % 250 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)}", flush=True)

    fields = ["cand_id", "file", "x1", "y1", "x2", "y2", "w", "h", "cls", "method", "score"]
    rows, cid = [], 0
    for m in manifest:
        for c in done.get(m["file"], []):
            cid += 1
            rows.append({"cand_id": f"c{cid:06d}", **{k: c[k] for k in fields[1:]}})
    with open(out / "candidates.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)
    from collections import Counter
    print("Кандидатов:", len(rows), dict(Counter(r["method"] for r in rows)))
    print(f"Сохранено: {out / 'candidates.csv'}")


if __name__ == "__main__":
    main()
