"""
Шаг 3. Ручная проверка кандидатов (разметка «да/нет»).

Проверять тысячи кандидатов по одному долго, поэтому они выводятся листами-сетками:
каждая ячейка - фрагмент страницы с красной рамкой кандидата и его номером.
Разметчик смотрит лист и записывает решения в review.csv.

Подкоманды:
  sheets  - нарисовать листы:     python src/review_candidates.py sheets --cls stamp
  apply   - применить решения:   python src/review_candidates.py apply

Файл решений data/review/review.csv (создаётся командой sheets, если его нет):
  cand_id,decision
  c000017,stamp        <- это печать
  c000018,reject       <- не печать/не подпись
  c000020,signature    <- кандидат оказался подписью
Пустое decision = ещё не проверено. Удобно отмечать только «да», а остальным
номерам листа проставить reject командой:
  python src/review_candidates.py mark --sheet stamp_003 --accept 12 15 40 --label stamp

apply переносит принятые рамки в data/annotations/annotations.csv (нормированные 0..1),
который потом объединяется с ручной разметкой (src/build_dataset.py).
"""
import argparse
import os
import csv
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFile, ImageFont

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


def get_font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def is_model(path):
    return "model" in Path(path).stem


def draw_sheet(rows, img_dir, out, cols=12, cell=150, ctx=0.5):
    n = len(rows)
    R = (n + cols - 1) // cols
    lab_h = 16
    sheet = Image.new("RGB", (cols * cell, R * (cell + lab_h)), "white")
    d = ImageDraw.Draw(sheet)
    font = get_font(13)
    cur_file, cur = None, None
    for i, r in enumerate(rows):
        if r["file"] != cur_file:
            cur_file, cur = r["file"], Image.open(img_dir / r["file"]).convert("RGB")
        W, H = cur.size
        x1, y1, x2, y2 = r["x1"], r["y1"], r["x2"], r["y2"]
        m = max(x2 - x1, y2 - y1) * ctx
        cx1, cy1, cx2, cy2 = int(max(0, x1 - m)), int(max(0, y1 - m)), int(min(W, x2 + m)), int(min(H, y2 + m))
        crop = cur.crop((cx1, cy1, cx2, cy2))
        dc = ImageDraw.Draw(crop)
        dc.rectangle([x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1], outline=(255, 0, 0), width=max(2, max(crop.size) // 90))
        crop.thumbnail((cell - 4, cell - 4))
        X, Y = (i % cols) * cell, (i // cols) * (cell + lab_h)
        sheet.paste(crop, (X + 2, Y + lab_h))
        d.text((X + 2, Y + 1), str(i), fill=(0, 0, 220), font=font)
    sheet.save(out, quality=85)


def cmd_sheets(a):
    cand = pd.read_csv(a.candidates)
    rev_dir = DATA / "review"
    (rev_dir / "sheets").mkdir(parents=True, exist_ok=True)
    review_path = rev_dir / "review.csv"
    if review_path.exists():
        review = pd.read_csv(review_path, dtype=str).fillna("")
    else:
        review = pd.DataFrame({"cand_id": cand.cand_id, "decision": ""})
    review = review.set_index("cand_id")
    new_ids = [c for c in cand.cand_id if c not in review.index]
    if new_ids:  # кандидаты из нового источника (например, предсказания модели)
        review = pd.concat([review, pd.DataFrame({"decision": ""}, index=pd.Index(new_ids, name="cand_id"))])
    sel = cand[cand.cls == a.cls] if a.cls != "all" else cand
    if a.method:
        sel = sel[sel.method.str.startswith(a.method)]
    if a.min_score > 0:  # слишком неуверенные считаем отклонёнными, на листы не выводим
        low = sel[sel.score < a.min_score]
        review.loc[low.cand_id, "decision"] = review.loc[low.cand_id, "decision"].replace("", "reject")
        sel = sel[sel.score >= a.min_score]
    if a.skip_known:  # объект уже есть в принятой разметке -> не показываем повторно
        known = load_known()
        dup = sel[[overlaps_known(r, known) for r in sel.itertuples()]]
        review.loc[dup.cand_id, "decision"] = review.loc[dup.cand_id, "decision"].replace("", "known")
        sel = sel[~sel.cand_id.isin(dup.cand_id)]
        print(f"Уже размеченных объектов пропущено: {len(dup)}")
    if a.only_new:
        sel = sel[sel.cand_id.map(lambda c: review.decision.get(c, "") == "")]
    sel = sel.sort_values(["file", "y1"])
    per = a.cols * a.rows
    index = []
    for s in range(0, len(sel), per):
        chunk = sel.iloc[s:s + per].to_dict("records")
        stem = Path(a.candidates).stem
        prefix = "" if stem == "candidates" else stem.replace("_candidates", "") + "_"
        name = f"{prefix}{a.cls}_{s // per:03d}"
        draw_sheet(chunk, Path(a.prepared) / "images", rev_dir / "sheets" / f"{name}.jpg", cols=a.cols, cell=a.cell)
        index += [{"sheet": name, "pos": i, "cand_id": r["cand_id"]} for i, r in enumerate(chunk)]
        print("лист", name, len(chunk))
    idx_path = rev_dir / "sheets_index.csv"
    old = pd.read_csv(idx_path) if idx_path.exists() else pd.DataFrame(columns=["sheet", "pos", "cand_id"])
    old = old[~old.sheet.isin({r["sheet"] for r in index})]
    pd.concat([old, pd.DataFrame(index)]).to_csv(idx_path, index=False)
    review.reset_index().to_csv(review_path, index=False)
    print(f"Листы: {rev_dir / 'sheets'}; решения записывайте в {review_path}")


def out_name_for(candidates):
    """candidates.csv -> from_candidates.csv, model_candidates.csv -> from_model.csv, X.csv -> from_X.csv"""
    stem = Path(candidates).stem
    return {"candidates": "from_candidates.csv", "model_candidates": "from_model.csv"}.get(stem, f"from_{stem}.csv")


def load_known():
    parts = []
    ann = DATA / "annotations"
    for p in [ann / "manual.csv", *sorted(ann.glob("from_*.csv"))]:
        if p.exists() and p.stat().st_size > 0:
            parts.append(pd.read_csv(p))
    if not parts:
        return {}
    df = pd.concat(parts)
    return {f: g[["cls", "x1", "y1", "x2", "y2"]].values.tolist() for f, g in df.groupby("file")}


def overlaps_known(r, known, thr=0.3):
    bx = (r.x1 / r.w, r.y1 / r.h, r.x2 / r.w, r.y2 / r.h)
    for cls, x1, y1, x2, y2 in known.get(r.file, []):
        if cls != r.cls:
            continue
        ix = max(0, min(bx[2], x2) - max(bx[0], x1))
        iy = max(0, min(bx[3], y2) - max(bx[1], y1))
        inter = ix * iy
        u = (bx[2] - bx[0]) * (bx[3] - bx[1]) + (x2 - x1) * (y2 - y1) - inter
        if u > 0 and inter / u > thr:
            return True
    return False


def cmd_mark(a):
    rev_dir = DATA / "review"
    idx = pd.read_csv(rev_dir / "sheets_index.csv")
    review = pd.read_csv(rev_dir / "review.csv", dtype=str).fillna("").set_index("cand_id")
    part = idx[idx.sheet == a.sheet]
    if part.empty:
        raise SystemExit(f"Нет листа {a.sheet}")
    acc = set(a.accept or [])
    other = {int(p): lab for p, lab in (x.split("=") for x in (a.other or []))}
    for _, r in part.iterrows():
        pos = int(r.pos)
        review.loc[r.cand_id, "decision"] = other.get(pos, a.label if pos in acc else "reject")
    review.reset_index().to_csv(rev_dir / "review.csv", index=False)
    print(f"{a.sheet}: принято {len(acc)}, иное {len(other)}, отклонено {len(part) - len(acc) - len(other)}")


def cmd_apply(a):
    cand = pd.read_csv(a.candidates)
    review = pd.read_csv(DATA / "review" / "review.csv", dtype=str).fillna("")
    m = cand.merge(review, on="cand_id", how="left")
    m["decision"] = m.decision.fillna("")
    acc = m[m.decision.isin(["stamp", "signature"])].copy()
    acc["cls"] = acc.decision
    out = pd.DataFrame({
        "file": acc.file, "cls": acc.cls,
        "x1": (acc.x1 / acc.w).round(5), "y1": (acc.y1 / acc.h).round(5),
        "x2": (acc.x2 / acc.w).round(5), "y2": (acc.y2 / acc.h).round(5),
        "source": ("model:" if is_model(a.candidates) else "candidate:") + acc.method,
    })
    ann_dir = DATA / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    out_name = out_name_for(a.candidates)
    out.to_csv(ann_dir / out_name, index=False)
    if Path(a.candidates).stem == "model_candidates":
        # страницы, где просмотрены ВСЕ предсказания модели, считаются проверенными по обоим классам
        pages_file = Path(a.candidates).with_name("model_candidates_pages.txt")
        reviewed = set(m[m.decision != ""].file)
        pages = set(pages_file.read_text(encoding="utf-8").split()) if pages_file.exists() else reviewed
        pending = set(m[m.decision == ""].file)
        done_pages = sorted(pages - pending)
        prev = ann_dir / "model_pages.txt"
        old = set(prev.read_text(encoding="utf-8").split()) if prev.exists() else set()
        prev.write_text("\n".join(sorted(old | set(done_pages))), encoding="utf-8")
        print(f"Полностью просмотренных страниц: {len(done_pages)} -> {prev}")
    checked = m[m.decision != ""]
    print(f"Проверено кандидатов: {len(checked)} из {len(m)}")
    print("Решения:", checked.decision.value_counts().to_dict())
    print(f"Принятые рамки -> {ann_dir / out_name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", default=str(DATA / "candidates" / "candidates.csv"))
    ap.add_argument("--prepared", default=str(DATA / "prepared"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheets")
    s.add_argument("--cls", default="stamp", choices=["stamp", "signature", "all"])
    s.add_argument("--method", default="", help="фильтр по методу, напр. circle или color")
    s.add_argument("--only-new", action="store_true", help="только непроверенные")
    s.add_argument("--min-score", type=float, default=0.0, help="не показывать кандидатов с меньшей уверенностью")
    s.add_argument("--skip-known", action="store_true", help="не показывать то, что уже есть в разметке")
    s.add_argument("--cols", type=int, default=12)
    s.add_argument("--rows", type=int, default=9)
    s.add_argument("--cell", type=int, default=150)
    s.set_defaults(fn=cmd_sheets)
    k = sub.add_parser("mark")
    k.add_argument("--sheet", required=True)
    k.add_argument("--accept", type=int, nargs="*", help="номера ячеек, которые принимаются как --label")
    k.add_argument("--label", default="stamp", choices=["stamp", "signature"])
    k.add_argument("--other", nargs="*", help="иные метки вида 17=signature")
    k.set_defaults(fn=cmd_mark)
    p = sub.add_parser("apply")
    p.set_defaults(fn=cmd_apply)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
