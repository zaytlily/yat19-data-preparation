"""
Веб-интерфейс детектора печатей и подписей (Streamlit).

Запуск (из папки проекта):
    python -m streamlit run app.py
или двойным щелчком по run_app.bat (Windows). Откроется браузер: http://localhost:8501

Вкладки:
  * Страница  - загрузить скан или выбрать страницу пакета, увидеть рамки, вырезки, скачать CSV/картинку;
  * Пакет     - прогнать много страниц сразу, сводка и таблица находок;
  * Качество  - метрики на тесте, PR-кривые, матрица ошибок, разбор ошибок;
  * Данные    - статистика пакета и датасета, примеры разметки.
"""
import io
import json
import os
import random
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFile, ImageFont

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from postprocess import suppress_nested  # noqa: E402
def _data_dir():
    """Общая папка данных: переменная YAT19_DATA, иначе ../yat19_data рядом с репозиторием, иначе ./data."""
    env = os.environ.get("YAT19_DATA")
    if env:
        return Path(env)
    shared = ROOT.parent / "yat19_data"
    return shared if shared.exists() else ROOT / "data"


DATA = _data_dir()
PAGES_DIR = DATA / "prepared" / "images"
REPORTS = ROOT / "reports"


def eda_dir():
    """Отчёты разведочного анализа (eda.py): в репозитории или в общей папке данных."""
    own = REPORTS / "eda"
    return own if (own / "summary.json").exists() else DATA / "reports" / "eda"
NAMES_RU = {"stamp": "печать", "signature": "подпись"}
COLORS = {"stamp": (0, 90, 255), "signature": (230, 0, 0)}
GT_COLOR = (0, 170, 0)

st.set_page_config(page_title="Печати и подписи · YAT-19", page_icon="🔎", layout="wide")


# ----------------------------------------------------------------------------- помощники
@st.cache_resource(show_spinner="Загружаю модель…")
def load_model(path):
    from ultralytics import YOLO
    return YOLO(path)


@st.cache_data(show_spinner=False)
def list_pages():
    if not PAGES_DIR.exists():
        return []
    return sorted(p.name for p in PAGES_DIR.glob("*.jpg"))


@st.cache_data(show_spinner=False)
def load_ground_truth():
    """Проверенная разметка (если датасет собран) - для сравнения с предсказанием."""
    p = DATA / "dataset" / "annotations_all.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def get_font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def detect(model, image, thr, imgsz, classes):
    """thr - словарь порогов уверенности по классам."""
    r = model.predict(image, conf=min(thr.values()), imgsz=imgsz, device="cpu", verbose=False)[0]
    dets = []
    for b in r.boxes:
        name = model.names[int(b.cls)]
        if name not in classes or float(b.conf) < thr.get(name, 0.25):
            continue
        dets.append((name, float(b.conf), tuple(float(v) for v in b.xyxy[0])))
    if merge_nested:  # одна рамка на объект: вложенные рамки одного класса -> самая уверенная
        dets = suppress_nested(dets)
    rows = []
    for name, conf, (x1, y1, x2, y2) in dets:
        rows.append({"класс": NAMES_RU.get(name, name), "cls": name, "уверенность": round(conf, 3),
                     "x1": round(x1), "y1": round(y1), "x2": round(x2), "y2": round(y2)})
    return pd.DataFrame(rows, columns=["класс", "cls", "уверенность", "x1", "y1", "x2", "y2"])


def draw(image, det, gt=None):
    im = image.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    lw = max(3, im.width // 350)
    font = get_font(max(14, im.width // 70))
    if gt is not None:
        for g in gt.itertuples():
            d.rectangle([g.x1 * im.width - lw, g.y1 * im.height - lw, g.x2 * im.width + lw, g.y2 * im.height + lw],
                        outline=GT_COLOR, width=lw)
    for i, r in enumerate(det.itertuples(), 1):
        c = COLORS.get(r.cls, (0, 0, 0))
        d.rectangle([r.x1, r.y1, r.x2, r.y2], outline=c, width=lw)
        label = f"{i}. {r.класс} {r.уверенность:.2f}"
        tw = d.textlength(label, font=font)
        ty = max(0, r.y1 - font.size - 6)
        d.rectangle([r.x1, ty, r.x1 + tw + 8, ty + font.size + 6], fill=c)
        d.text((r.x1 + 4, ty + 2), label, fill="white", font=font)
    return im


def to_bytes(im, fmt="JPEG"):
    buf = io.BytesIO()
    im.save(buf, format=fmt, quality=90)
    return buf.getvalue()


def show_image(path, caption=None):
    if Path(path).exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.caption(f"нет файла {Path(path).relative_to(ROOT) if str(path).startswith(str(ROOT)) else path}")


# ----------------------------------------------------------------------------- боковая панель
with st.sidebar:
    st.title("🔎 Печати и подписи")
    st.caption("Детектор YOLO для страниц YAT-19 (XIX век)")
    models = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "models").glob("*.pt")) or ["models/best.pt"]
    model_rel = st.selectbox("Модель", models, index=models.index("models/best.pt") if "models/best.pt" in models else 0)
    st.caption("Пороги уверенности (подобраны на проверочной выборке)")
    thr = {
        "stamp": st.slider("🟦 печати", 0.20, 0.95, 0.60, 0.05,
                           help="0.6 - лучший F1 на проверочной выборке: на тесте найдено 93% печатей, 90% находок верны"),
        "signature": st.slider("🟥 подписи", 0.05, 0.95, 0.10, 0.05,
                               help="0.1 - лучший F1 на проверочной выборке: на тесте найдена ~треть подписей, "
                                    "57% находок верны. Выше порог - меньше ложных, но больше пропусков"),
    }
    imgsz = st.select_slider("Размер входа модели, px", [480, 640, 800, 960, 1280], value=640,
                             help="Модель обучена на 640 px")
    merge_nested = st.checkbox("Одна рамка на объект", True,
                               help="Убирать рамки, вложенные в более уверенную рамку того же класса")
    classes = []
    c1, c2 = st.columns(2)
    if c1.checkbox("печати", True):
        classes.append("stamp")
    if c2.checkbox("подписи", True):
        classes.append("signature")
    st.divider()
    m = REPORTS / "metrics.json"
    if m.exists():
        mm = json.loads(m.read_text(encoding="utf-8"))
        st.caption("Качество на тесте (mAP@0.5)")
        k1, k2 = st.columns(2)
        k1.metric("печать", f"{mm['per_class'].get('stamp', {}).get('mAP50', 0):.2f}")
        k2.metric("подпись", f"{mm['per_class'].get('signature', {}).get('mAP50', 0):.2f}")

model_path = ROOT / model_rel
if not model_path.exists():
    st.error(f"Не найдены веса модели: {model_path}. Сначала обучите модель: python src/train.py")
    st.stop()
model = load_model(str(model_path))

tab_page, tab_batch, tab_quality, tab_data = st.tabs(["📄 Страница", "🗂️ Пакет страниц", "📈 Качество модели", "🧾 Данные и разметка"])

# ----------------------------------------------------------------------------- 1. одна страница
with tab_page:
    pages = list_pages()
    left, right = st.columns([1, 2])
    with left:
        src = st.radio("Откуда взять страницу", ["Страница из пакета", "Загрузить файл"], horizontal=True)
        image, page_name = None, None
        if src == "Загрузить файл":
            up = st.file_uploader("Скан страницы (jpg, png, tif)", type=["jpg", "jpeg", "png", "tif", "tiff", "bmp"])
            if up:
                image, page_name = Image.open(up).convert("RGB"), up.name
        else:
            if not pages:
                st.warning(f"Папка {PAGES_DIR} пуста. Запустите src/prepare_data.py")
            else:
                gt_all = load_ground_truth()
                only = st.selectbox("Показывать", ["все страницы", "из тестовой выборки", "с печатями", "с подписями"])
                pool = pages
                if only != "все страницы" and len(gt_all):
                    if only == "из тестовой выборки":
                        sp = pd.read_csv(DATA / "dataset" / "split.csv")
                        keep = set(sp[sp.split == "test"].file)
                    else:
                        keep = set(gt_all[gt_all.cls == ("stamp" if "печат" in only else "signature")].file)
                    pool = [p for p in pages if p in keep]
                if st.button("🎲 Случайная страница"):
                    st.session_state["page"] = random.choice(pool)
                demo = "00028_88_676_0_-_20_23522583.jpg"  # наглядная страница: печать и подписи
                default = st.session_state.get("page", demo if demo in pool else pool[0])
                page_name = st.selectbox(f"Страница ({len(pool)})", pool,
                                         index=pool.index(default) if default in pool else 0)
                image = Image.open(PAGES_DIR / page_name).convert("RGB")
        show_gt = False
        gt = None
        if page_name and src == "Страница из пакета":
            gt_all = load_ground_truth()
            if len(gt_all) and page_name in set(gt_all.file):
                show_gt = st.checkbox("Показать проверенную разметку (зелёным)", True)
                gt = gt_all[(gt_all.file == page_name) & gt_all.cls.isin(classes)]
            elif len(gt_all):
                sp = DATA / "dataset" / "split.csv"
                if sp.exists() and page_name in set(pd.read_csv(sp).file):
                    show_gt = st.checkbox("Показать проверенную разметку (зелёным)", True)
                    gt = gt_all.iloc[0:0]

    if image is not None:
        with st.spinner("Ищу печати и подписи…"):
            det = detect(model, image, thr, imgsz, classes)
        vis = draw(image, det, gt if show_gt else None)
        with right:
            n_st = int((det.cls == "stamp").sum())
            n_sg = int((det.cls == "signature").sum())
            a, b, c = st.columns(3)
            a.metric("Печатей", n_st)
            b.metric("Подписей", n_sg)
            c.metric("Размер страницы", f"{image.width}×{image.height}")
            st.image(vis, width="stretch",
                     caption="синий - печать, красный - подпись" + (", зелёный - разметка" if show_gt else ""))
        if len(det):
            st.subheader("Найденные объекты")
            cols = st.columns(6)  # фиксированная ширина вырезок
            for i, r in enumerate(det.itertuples()):
                pad = int(max(r.x2 - r.x1, r.y2 - r.y1) * 0.15)
                crop = image.crop((max(0, r.x1 - pad), max(0, r.y1 - pad),
                                   min(image.width, r.x2 + pad), min(image.height, r.y2 + pad)))
                cols[i % len(cols)].image(crop, caption=f"{i + 1}. {r.класс} {r.уверенность:.2f}", width="stretch")
            st.dataframe(det.drop(columns=["cls"]), width="stretch", hide_index=True)
        else:
            st.info("Ничего не найдено при текущих порогах (слева).")
        d1, d2 = st.columns(2)
        stem = Path(page_name or "page").stem
        d1.download_button("⬇️ Картинка с рамками", to_bytes(vis), f"{stem}_detected.jpg", "image/jpeg")
        d2.download_button("⬇️ Находки (CSV)", det.assign(file=page_name).to_csv(index=False).encode("utf-8-sig"),
                           f"{stem}_detections.csv", "text/csv")

# ----------------------------------------------------------------------------- 2. пакет
with tab_batch:
    st.write("Прогон детектора по многим страницам: загрузите файлы или возьмите случайную выборку из пакета.")
    mode = st.radio("Страницы", ["Случайные из пакета", "Загрузить файлы"], horizontal=True, key="bmode")
    items = []
    if mode == "Загрузить файлы":
        ups = st.file_uploader("Сканы", type=["jpg", "jpeg", "png", "tif", "tiff"], accept_multiple_files=True)
        items = [(u.name, u) for u in ups or []]
    else:
        pages = list_pages()
        n = st.number_input("Сколько страниц", 1, max(1, len(pages)), min(20, max(1, len(pages))), 10,
                            help="На процессоре ~0.2-0.5 с на страницу")
        seed = st.number_input("Seed выборки", 0, 10_000, 0)
        if pages:
            rnd = random.Random(int(seed))
            items = [(p, PAGES_DIR / p) for p in rnd.sample(pages, int(n))]
    if st.button("▶️ Запустить", type="primary", disabled=not items):
        bar = st.progress(0.0, "…")
        rows, thumbs = [], []
        for i, (name, src) in enumerate(items, 1):
            im = Image.open(src).convert("RGB")
            det = detect(model, im, thr, imgsz, classes)
            for r in det.itertuples():
                rows.append({"файл": name, "класс": r.класс, "уверенность": r.уверенность,
                             "x1": r.x1, "y1": r.y1, "x2": r.x2, "y2": r.y2})
            if len(det) and len(thumbs) < 12:
                t = draw(im, det)
                t.thumbnail((500, 500))
                thumbs.append((name, t))
            bar.progress(i / len(items), f"{i}/{len(items)}: {name}")
        res = pd.DataFrame(rows, columns=["файл", "класс", "уверенность", "x1", "y1", "x2", "y2"])
        st.session_state["batch"] = (res, thumbs, len(items))
    if "batch" in st.session_state:
        res, thumbs, total = st.session_state["batch"]
        a, b, c, d = st.columns(4)
        a.metric("Страниц", total)
        b.metric("С печатями", res[res.класс == "печать"].файл.nunique())
        c.metric("С подписями", res[res.класс == "подпись"].файл.nunique())
        d.metric("Объектов", len(res))
        if len(res):
            per_page = res.pivot_table(index="файл", columns="класс", values="уверенность", aggfunc="count", fill_value=0)
            st.dataframe(per_page, width="stretch")
            st.download_button("⬇️ Все находки (CSV)", res.to_csv(index=False).encode("utf-8-sig"), "detections.csv", "text/csv")
            st.subheader("Примеры")
            cols = st.columns(4)
            for i, (name, t) in enumerate(thumbs):
                cols[i % 4].image(t, caption=name, width="stretch")

# ----------------------------------------------------------------------------- 3. качество
with tab_quality:
    m = REPORTS / "metrics.json"
    if not m.exists():
        st.info("Нет reports/metrics.json - запустите python src/evaluate.py")
    else:
        mm = json.loads(m.read_text(encoding="utf-8"))
        st.subheader(f"Метрики на выборке «{mm.get('split', 'test')}»")
        table = pd.DataFrame({NAMES_RU.get(k, k): v for k, v in mm["per_class"].items()} | {"все классы": mm["all"]}).T
        table.columns = ["Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95"]
        st.dataframe(table.astype(float).round(3), width="stretch")
        st.caption("Precision - доля верных среди найденного; Recall - доля найденных среди всех объектов; "
                   "mAP - площадь под кривой точность-полнота (IoU 0.5).")
    err = REPORTS / "errors" / "summary.json"
    if err.exists():
        e = json.loads(err.read_text(encoding="utf-8"))
        st.subheader(f"Разбор ошибок (порог {e['conf']})")
        st.dataframe(pd.DataFrame({NAMES_RU.get(k, k): {"верно (TP)": v["tp"], "ложные (FP)": v["fp"], "пропуски (FN)": v["fn"],
                                                         "F1": v["f1"]} for k, v in e["classes"].items()}).T,
                     width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        show_image(REPORTS / "eval_test" / "BoxPR_curve.png", "Кривые точность-полнота")
        show_image(REPORTS / "training" / "results.png", "Кривые обучения")
    with c2:
        show_image(REPORTS / "eval_test" / "confusion_matrix_normalized.png", "Матрица ошибок (нормированная)")
        show_image(REPORTS / "eval_test" / "BoxF1_curve.png", "F1 в зависимости от порога")
    with st.expander("Вырезки ошибок: ложные срабатывания и пропуски"):
        for f, cap in [("fp_stamp.jpg", "Ложные печати"), ("fn_stamp.jpg", "Пропущенные печати"),
                       ("fp_signature.jpg", "Ложные подписи"), ("fn_signature.jpg", "Пропущенные подписи")]:
            show_image(REPORTS / "errors" / f, cap)

# ----------------------------------------------------------------------------- 4. данные
with tab_data:
    s = eda_dir() / "summary.json"
    if s.exists():
        sm = json.loads(s.read_text(encoding="utf-8"))
        a, b, c, d = st.columns(4)
        a.metric("Страниц в пакете", sm["pages"])
        b.metric("Цветных сканов", sm["color_pages"])
        c.metric("Строк текста (text_line)", f"{sm['text_lines_total']:,}".replace(",", " "))
        d.metric("Архивов", len(sm["archives"]))
    ds = DATA / "dataset" / "stats.json"
    if ds.exists():
        dd = json.loads(ds.read_text(encoding="utf-8"))
        st.subheader("Размеченный датасет")
        st.dataframe(pd.DataFrame({k: dd[k] for k in ("train", "val", "test")}).T.rename(
            columns={"pages": "страниц", "stamp": "печатей", "signature": "подписей", "empty_pages": "пустых страниц"}),
            width="stretch")
        st.caption("Источники рамок: " + ", ".join(f"{k}: {v}" for k, v in dd.get("sources", {}).items()))
    c1, c2 = st.columns(2)
    with c1:
        show_image(eda_dir() / "eda_overview.png", "Обзор пакета")
    with c2:
        show_image(REPORTS / "dataset" / "dataset_stats.png", "Объекты и размеры рамок")
    with st.expander("Примеры страниц с разметкой"):
        for sp in ("train", "val", "test"):
            show_image(REPORTS / "dataset" / f"samples_{sp}.jpg", f"Выборка {sp}: зелёный - печать, красный - подпись")
    with st.expander("Случайные страницы пакета"):
        show_image(eda_dir() / "random_pages.jpg")
