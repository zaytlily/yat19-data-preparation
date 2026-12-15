"""
Шаг 5. Обучение детектора печатей и подписей (YOLO, Ultralytics).

Берёт data/dataset/data.yaml (src/build_dataset.py), дообучает предобученную
модель (по умолчанию yolo11n.pt - самая лёгкая, учится на CPU) и кладёт лучшие
веса в models/best.pt.

Пример:
  python src/train.py                         # CPU, 40 эпох, imgsz 640
  python src/train.py --epochs 80 --device 0  # GPU
  python src/train.py --init models/best.pt   # дообучить прошлую модель (следующий раунд)
"""
import argparse
import os
import json
import shutil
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
    ap.add_argument("--data", default=str(DATA / "dataset" / "data.yaml"))
    ap.add_argument("--init", default="yolo11n.pt", help="стартовые веса: yolo11n.pt / yolo11s.pt / models/best.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--name", default="detector")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-publish", dest="publish", action="store_false",
                    help="не копировать модель в общую папку данных (yat19_data/models/best.pt)")
    ap.add_argument("--save-as", default=str(ROOT / "models" / "best.pt"), help="куда положить лучшие веса")
    a = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(a.init)
    model.train(
        data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device, workers=a.workers,
        patience=a.patience, project=str(ROOT / "runs"), name=a.name, exist_ok=True, seed=a.seed,
        # документы: не отражаем по горизонтали (текст и подписи несимметричны), лёгкие сдвиги/масштаб
        fliplr=0.0, flipud=0.0, degrees=2.0, translate=0.05, scale=0.3, mosaic=0.5, mixup=0.0,
        hsv_h=0.02, hsv_s=0.5, hsv_v=0.3, close_mosaic=5, plots=True, verbose=True,
    )
    run = ROOT / "runs" / a.name
    save_as = Path(a.save_as)
    save_as.parent.mkdir(parents=True, exist_ok=True)
    best = run / "weights" / "best.pt"
    shutil.copy(best, save_as)
    # копия итоговой модели в общую папку данных: её использует доразметка (preannotate.py --relabel)
    if a.publish:
        (DATA / "models").mkdir(parents=True, exist_ok=True)
        shutil.copy(best, DATA / "models" / "best.pt")
    info = {"init": a.init, "epochs": a.epochs, "imgsz": a.imgsz, "data": a.data, "run": str(run)}
    save_as.with_name(save_as.stem + "_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Лучшие веса: {save_as}; графики обучения: {run}")


if __name__ == "__main__":
    main()
