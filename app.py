"""Streamlit interface:  .venv/bin/streamlit run app.py"""
import hashlib
import json

import pandas as pd
import streamlit as st

import config
from src.gradcam import grad_cam, overlay
from src.predict import Predictor
from src.preprocessing import InvalidImage, load_upload

st.set_page_config(page_title="AI Animal Classifier", page_icon="🐾", layout="centered")

st.markdown("""<style>
.title {font-size:3rem;font-weight:800;text-align:center;margin-bottom:0;
 background:linear-gradient(90deg,#22d3ee,#a78bfa,#f472b6);-webkit-background-clip:text;
 -webkit-text-fill-color:transparent}
.card {border:1px solid #334155;border-radius:18px;padding:1.2rem;text-align:center;
 background:linear-gradient(160deg,#111827,#1e1b4b)}
.animal {font-size:2.4rem;font-weight:800;color:#fff}
.conf {font-size:1.3rem;color:#67e8f9}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the model…")
def get_predictor():
    return Predictor()


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def show_result(predictor, image, result):
    if result["status"] == "not_animal":
        st.error("🚫 This does not look like an animal. The guesses below are not meaningful.")
    elif result["status"] == "uncertain":
        st.warning("🤔 Low confidence. It may be an animal outside the trained classes, "
                   "or a hard photo.")
    left, right = st.columns(2)
    left.image(image, caption="Your image", width="stretch")
    with right:
        name = result["label"] if result["status"] == "ok" else (
            "No animal found" if result["status"] == "not_animal" else f"Maybe: {result['label']}")
        detail = (f"{result['confidence']:.1%} confidence"
                  if result["status"] != "not_animal" else "rejected by the animal check")
        st.markdown(f"<div class='card'><div class='animal'>{name}</div>"
                    f"<div class='conf'>{detail}</div></div>", unsafe_allow_html=True)
        st.markdown("**Top 5 predictions**")
        for animal, p in result["top"]:
            st.progress(min(p, 1.0), text=f"{animal} — {p:.1%}")

    st.subheader("🔥 Grad-CAM: where did the model look?")
    choice = st.selectbox("Explain the class", [a for a, _ in result["top"]])
    cam = grad_cam(predictor.model, image, predictor.classes.index(choice))
    alpha = st.slider("Heatmap strength", 0.1, 0.9, 0.45)
    view, heat, blend = overlay(image, cam, alpha)
    for column, picture, caption in zip(st.columns(3), (view, heat, blend),
                                        ("Model's view (centre crop)", "Heatmap", "Combined")):
        column.image(picture, caption=caption, width="stretch")
    st.caption("Red areas raised the score of the selected class the most. This shows influence, "
               "not proof that the model understands the animal.")


def predict_tab(predictor):
    file = st.file_uploader("Upload an animal photo", type=["jpg", "jpeg", "png", "webp", "bmp"])
    if file is None:
        st.info("Drop a photo above to start.")
        return
    try:
        image = load_upload(file.getvalue(), file.name)
    except InvalidImage as e:
        st.error(str(e))
        return
    with st.spinner("Thinking…"):
        result = predictor.predict([image])[0]
    show_result(predictor, image, result)


def batch_tab(predictor):
    files = st.file_uploader("Upload several photos", type=["jpg", "jpeg", "png", "webp", "bmp"],
                             accept_multiple_files=True)
    if not files:
        return
    rows, thumbs, seen = [], [], set()
    bar = st.progress(0.0)
    for i, f in enumerate(files, 1):
        data = f.getvalue()
        digest = hashlib.md5(data).hexdigest()
        try:
            if digest in seen:
                raise InvalidImage("duplicate of an earlier file")
            seen.add(digest)
            image = load_upload(data, f.name)
            r = predictor.predict([image])[0]
            label = "—" if r["status"] == "not_animal" else r["label"]
            rows.append({"File": f.name, "Prediction": label, "Confidence": r["confidence"],
                         "Status": {"ok": "✅ OK", "uncertain": "🤔 Low confidence",
                                    "not_animal": "🚫 Not an animal"}[r["status"]],
                         "Runner-up": r["top"][1][0]})
            thumbs.append((image, label))
        except InvalidImage as e:
            rows.append({"File": f.name, "Prediction": "—", "Confidence": None,
                         "Status": f"❌ {e}", "Runner-up": "—"})
        bar.progress(i / len(files))
    bar.empty()
    table = pd.DataFrame(rows)
    st.dataframe(table, width="stretch", hide_index=True, column_config={
        "Confidence": st.column_config.NumberColumn(format="percent")})
    st.download_button("Download CSV", table.to_csv(index=False), "predictions.csv", "text/csv")
    columns = st.columns(4)
    for i, (image, label) in enumerate(thumbs):
        columns[i % 4].image(image, caption=label, width="stretch")


def info_tab(predictor):
    metrics = read_json(config.REPORT_DIR / "metrics.json")
    a, b, c = st.columns(3)
    a.metric("Classes", len(predictor.classes))
    b.metric("Test top-1 accuracy", f"{metrics['accuracy']:.1%}" if metrics else "not evaluated")
    c.metric("Test top-5 accuracy",
             f"{metrics['top5_accuracy']:.1%}" if metrics else "not evaluated")
    st.markdown(f"""
**Architecture:** `{predictor.meta['arch']}`, pretrained on ImageNet, new head, last blocks
fine-tuned.

**Dataset:** CC0 and CC-BY photos from [iNaturalist](https://www.inaturalist.org), split by
photographer into train / validation / test. {f"Test set: {metrics['test_images']:,} images."
if metrics else ""}

**Limitations**
- Only the listed classes can be named; other animals get the closest match or a warning.
- Non-animal detection is a heuristic and can fail both ways.
- Some classes are groups (Shark, Spider, Frog or Toad), so no species is identified.
- Look-alikes are confused more often; drawings, toys and heavy crops are unreliable.
- Do not use it for safety decisions, such as whether a snake or mushroom is dangerous.
""")
    for title, name in [("Training curves", "training_curves.png"),
                        ("Confusion matrix", "confusion_matrix.png")]:
        if (config.REPORT_DIR / name).exists():
            with st.expander(title):
                st.image(str(config.REPORT_DIR / name), width="stretch")
    if (config.REPORT_DIR / "per_class.csv").exists():
        with st.expander("Per-class performance"):
            st.dataframe(pd.read_csv(config.REPORT_DIR / "per_class.csv"), hide_index=True)
    with st.expander("All classes"):
        st.write(", ".join(predictor.classes))


st.markdown("<p class='title'>🐾 AI Animal Classifier</p>", unsafe_allow_html=True)
if not config.BEST_MODEL.exists():
    st.error("No trained model found. Run `python -m src.train` first.")
    st.stop()
predictor = get_predictor()
st.caption(f"A CNN I trained myself to recognise {len(predictor.classes)} animals, "
           "running locally.")
single, batch, info = st.tabs(["🔍 Classify", "🗂️ Batch", "📊 Model info"])
with single:
    predict_tab(predictor)
with batch:
    batch_tab(predictor)
with info:
    info_tab(predictor)
