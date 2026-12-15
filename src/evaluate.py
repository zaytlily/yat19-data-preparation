"""
Шаг 7. Оценка детектора на отложенной тестовой выборке.

Считает стандартные метрики детекции Ultralytics (precision, recall, mAP@0.5,
mAP@0.5:0.95) по классам на split=test, сохраняет графики (PR-кривые, матрица
ошибок) и примеры предсказаний рядом с разметкой.

Пример:
  python src/evaluate.py
  python src/evaluate.py --split val --conf 0.25
Выход: reports/metrics.json, reports/eval_<split>/ (графики), reports/examples/*.jpg
"""
import argparse
import os
import json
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(ROOT / "models" / "best.pt"))
    ap.add_argument("--data", default=str(DATA / "dataset" / "data.yaml"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25, help="порог для примеров-картинок")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-examples", type=int, default=12)
    a = ap.parse_args()

    from PIL import Image, ImageDraw
    from ultralytics import YOLO

    model = YOLO(a.model)
    res = model.val(data=a.data, split=a.split, imgsz=a.imgsz, device=a.device, batch=4,
                    project=str(ROOT / "reports"), name=f"eval_{a.split}", exist_ok=True, plots=True, verbose=True)
    names = model.names
    metrics = {"split": a.split, "model": a.model, "imgsz": a.imgsz,
               "all": {"precision": round(float(res.box.mp), 4), "recall": round(float(res.box.mr), 4),
                       "mAP50": round(float(res.box.map50), 4), "mAP50_95": round(float(res.box.map), 4)},
               "per_class": {}}
    for i, c in enumerate(res.box.ap_class_index):
        p, r, ap50, ap = res.box.class_result(i)
        metrics["per_class"][names[int(c)]] = {"precision": round(float(p), 4), "recall": round(float(r), 4),
                                               "mAP50": round(float(ap50), 4), "mAP50_95": round(float(ap), 4)}
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    # примеры: зелёная рамка - разметка, красная/синяя - предсказание
    data_root = Path(a.data).parent
    imgs = sorted((data_root / "images" / a.split).glob("*.jpg"))
    labeled = [p for p in imgs if (data_root / "labels" / a.split / (p.stem + ".txt")).read_text().strip()]
    ex_dir = out / "examples"
    ex_dir.mkdir(exist_ok=True)
    colors = {"stamp": (0, 90, 255), "signature": (230, 0, 0)}
    for p in labeled[: a.n_examples]:
        r = model.predict(str(p), conf=a.conf, imgsz=a.imgsz, device=a.device, verbose=False)[0]
        im = Image.open(p).convert("RGB")
        W, H = im.size
        d = ImageDraw.Draw(im)
        for line in (data_root / "labels" / a.split / (p.stem + ".txt")).read_text().split("\n"):
            if line.strip():
                c, cx, cy, w, h = map(float, line.split())
                d.rectangle([(cx - w / 2) * W - 4, (cy - h / 2) * H - 4, (cx + w / 2) * W + 4, (cy + h / 2) * H + 4],
                            outline=(0, 170, 0), width=3)
        for b in r.boxes:
            x1, y1, x2, y2 = map(float, b.xyxy[0])
            n = names[int(b.cls)]
            d.rectangle([x1, y1, x2, y2], outline=colors.get(n, (0, 0, 0)), width=3)
            d.text((x1 + 2, max(0, y1 - 12)), f"{n} {float(b.conf):.2f}", fill=colors.get(n, (0, 0, 0)))
        im.save(ex_dir / p.name, quality=85)
    print(f"Метрики: {out / 'metrics.json'}; графики: {out / ('eval_' + a.split)}; примеры: {ex_dir}")


if __name__ == "__main__":
    main()
