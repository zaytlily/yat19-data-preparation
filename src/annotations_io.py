"""
Ручная разметка: обмен с Label Studio и единый формат data/annotations/manual.csv.

Формат manual.csv (координаты нормированы 0..1 относительно страницы):
  file,cls,x1,y1,x2,y2,source
и manual_pages.txt - список страниц, размеченных ПОЛНОСТЬЮ (на них отмечены все печати
и все подписи; страница без объектов тоже попадает сюда как отрицательный пример).

Подкоманды:
  ls-export  - сделать задания для Label Studio с предразметкой (принятые кандидаты)
               python src/annotations_io.py ls-export --pages pages.txt --image-root http://localhost:8081
  ls-import  - забрать разметку из Label Studio (Export -> JSON)
               python src/annotations_io.py ls-import --json export.json

Настройка проекта Label Studio (Labeling Interface -> Code):
  <View>
    <Image name="image" value="$image" zoom="true"/>
    <RectangleLabels name="label" toName="image">
      <Label value="stamp" background="blue"/>
      <Label value="signature" background="red"/>
    </RectangleLabels>
  </View>
Картинки удобно раздавать локальным сервером:
  cd data/prepared/images && python -m http.server 8081
"""
import argparse
import os
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
def _data_dir():
    """Общая папка данных: переменная YAT19_DATA, иначе ../yat19_data рядом с репозиторием, иначе ./data."""
    env = os.environ.get("YAT19_DATA")
    if env:
        return Path(env)
    shared = ROOT.parent / "yat19_data"
    return shared if shared.exists() else ROOT / "data"


DATA = _data_dir()
ANN = DATA / "annotations"


def ls_export(a):
    pages = [l.strip() for l in open(a.pages, encoding="utf-8") if l.strip()]
    pre = pd.read_csv(ANN / "from_candidates.csv") if (ANN / "from_candidates.csv").exists() else pd.DataFrame()
    tasks = []
    for f in pages:
        res = []
        if len(pre):
            for i, r in enumerate(pre[pre.file == f].itertuples()):
                res.append({"id": f"{f}_{i}", "from_name": "label", "to_name": "image", "type": "rectanglelabels",
                            "value": {"x": r.x1 * 100, "y": r.y1 * 100, "width": (r.x2 - r.x1) * 100,
                                      "height": (r.y2 - r.y1) * 100, "rectanglelabels": [r.cls]}})
        tasks.append({"data": {"image": f"{a.image_root.rstrip('/')}/{f}", "file": f},
                      "predictions": [{"model_version": "candidates", "result": res}]})
    out = Path(a.out)
    out.write_text(json.dumps(tasks, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(tasks)} заданий -> {out}. Импортируйте файл в Label Studio (Import).")


def ls_import(a):
    data = json.loads(Path(a.json).read_text(encoding="utf-8"))
    rows, pages = [], []
    for t in data:
        f = t["data"].get("file") or Path(t["data"]["image"]).name
        anns = t.get("annotations") or []
        if not anns:
            continue
        pages.append(f)
        for r in anns[-1].get("result", []):
            if r.get("type") != "rectanglelabels":
                continue
            v = r["value"]
            rows.append({"file": f, "cls": v["rectanglelabels"][0],
                         "x1": round(v["x"] / 100, 5), "y1": round(v["y"] / 100, 5),
                         "x2": round((v["x"] + v["width"]) / 100, 5), "y2": round((v["y"] + v["height"]) / 100, 5),
                         "source": "manual:labelstudio"})
    ANN.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=["file", "cls", "x1", "y1", "x2", "y2", "source"])
    old = pd.read_csv(ANN / "manual.csv") if (ANN / "manual.csv").exists() else df.iloc[0:0]
    old = old[~old.file.isin(pages)]
    pd.concat([old, df]).to_csv(ANN / "manual.csv", index=False)
    mp = ANN / "manual_pages.txt"
    prev = set(mp.read_text(encoding="utf-8").split()) if mp.exists() else set()
    mp.write_text("\n".join(sorted(prev | set(pages))), encoding="utf-8")
    print(f"Импортировано страниц: {len(pages)}, рамок: {len(df)} -> {ANN / 'manual.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("ls-export")
    e.add_argument("--pages", required=True, help="txt со списком файлов страниц")
    e.add_argument("--image-root", default="http://localhost:8081")
    e.add_argument("--out", default=str(ANN / "labelstudio_tasks.json"))
    e.set_defaults(fn=ls_export)
    i = sub.add_parser("ls-import")
    i.add_argument("--json", required=True)
    i.set_defaults(fn=ls_import)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
