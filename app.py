"""Streamlit dashboard:  streamlit run app.py"""
import base64
import json

import streamlit as st
import tensorflow as tf

from config import MODEL_DIR, TASKS
from inference import make_predictor

st.set_page_config(page_title="X-ray Lightbox", page_icon="🩻", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
.stApp, .stApp p, .stApp h1, .stApp h2, .stApp button, .stApp label {
  font-family: 'IBM Plex Sans', 'Segoe UI', sans-serif; }
.block-container { max-width: 1100px; padding-top: 2.5rem; }
.head h1 { font-size: 2.2rem; font-weight: 600; letter-spacing: -.02em; line-height: 1.2; margin: 0; padding: 0; }
.head p { color: #52657c; margin: .25rem 0 0; }
.note { font-size: .85rem; color: #7a4b00; margin: .5rem 0 1rem; }
[data-testid="stFileUploaderDropzone"] { background: #fff; border: 1.5px dashed #9fb0c6; border-radius: 10px; }
/* The light box: the one dark surface on the page, where the film sits. */
.film { background: #07111f; border: 10px solid #fff; border-radius: 6px; min-height: 420px;
  box-shadow: 0 0 0 1px #cdd7e3, 0 0 45px rgba(120,170,255,.35);
  display: flex; align-items: center; justify-content: center; overflow: hidden; }
.film img { max-width: 100%; max-height: 520px; }
.film span { color: #8da2bd; text-align: center; padding: 2rem; }
.verdict { border-left: 6px solid var(--c); padding: .2rem 0 .2rem 1rem; margin-bottom: 1.8rem; }
.verdict h2 { color: var(--c); font-size: 1.9rem; font-weight: 600; line-height: 1.2; margin: 0; padding: 0; }
.verdict p { margin: .2rem 0 0; color: #52657c; }
.scale { position: relative; height: 14px; border-radius: 7px; margin: 2.2rem 0 .5rem;
  background: linear-gradient(90deg, #cfe5e1 var(--t), #f6dcc0 var(--t)); }
.scale i { position: absolute; top: -6px; width: 4px; height: 26px; margin-left: -2px;
  left: var(--s); background: #102033; border-radius: 2px; }
.scale b { position: absolute; bottom: 22px; left: var(--s); transform: translateX(calc(-1 * var(--s)));
  white-space: nowrap; font-weight: 600; font-size: .9rem; }
.ends { display: flex; justify-content: space-between; font-size: .85rem; color: #52657c; }
.facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 1.5rem; }
.facts div { border-top: 2px solid #102033; padding-top: .5rem; }
.facts strong { display: block; font-size: 1.6rem; font-weight: 600; }
.facts span { font-size: .9rem; color: #52657c; }
</style>
"""


@st.cache_resource
def load(task, modified):
    """`modified` is part of the cache key, so a retrained model is reloaded."""
    return make_predictor(tf.keras.models.load_model(MODEL_DIR / f"{task}.keras"))


def film(raw=None):
    if raw is None:
        inner = "<span>Your X-ray will appear here.<br>Upload a JPG or PNG to begin.</span>"
    else:
        kind = "png" if raw.startswith(b"\x89PNG") else "jpeg"
        inner = f'<img alt="Uploaded X-ray" src="data:image/{kind};base64,{base64.b64encode(raw).decode()}">'
    st.html(f'<div class="film">{inner}</div>')


st.html(CSS)
st.html('<div class="head"><h1>Fracture and Pneumonia Detection</h1>'
        "<p>Check a chest X-ray for pneumonia or a bone X-ray for fracture.</p></div>"
        '<div class="note">Educational demo only. Not a medical device and not for diagnosis.</div>')

task = st.segmented_control("Scan type", list(TASKS), default=list(TASKS)[0],
                            format_func=lambda t: TASKS[t]["title"]) or list(TASKS)[0]
model_path = MODEL_DIR / f"{task}.keras"
metrics_path = MODEL_DIR / f"{task}.json"

if not (model_path.exists() and metrics_path.exists()):
    st.info(f"No trained model yet. Run: python train.py --task {task}")
    st.stop()

metrics = json.loads(metrics_path.read_text())
left, right = st.columns([3, 2], gap="large")

with left:
    # A separate key per scan type, so an image is never carried over to the other model.
    upload = st.file_uploader("Upload an X-ray", type=["jpg", "jpeg", "png"], key=f"file-{task}")
    raw, prob = None, None
    if upload:
        try:
            prob = load(task, model_path.stat().st_mtime)(upload.getvalue())
            raw = upload.getvalue()
        except (tf.errors.OpError, ValueError):
            st.error("This file could not be read. Upload a different JPG or PNG.")
    film(raw)

with right:
    if prob is None:
        st.html('<div class="verdict" style="--c:#8294ab"><h2>Waiting for an image</h2>'
                "<p>The model's reading will show here.</p></div>")
    else:
        threshold = metrics["threshold"]
        positive = prob >= threshold
        disease = "pneumonia" if task == "pneumonia" else "a fracture"
        title = f"Signs of {disease}" if positive else f"No signs of {disease} found"
        colour = "#b45309" if positive else "#0f766e"
        side = "above" if positive else "below"
        st.html(f'<div class="verdict" style="--c:{colour}"><h2>{title}</h2>'
                f"<p>The score is {side} the cut-off of {threshold:.2f}.</p></div>"
                f'<div class="scale" style="--s:{prob:.1%};--t:{threshold:.1%}">'
                f"<b>Score {prob:.2f}</b><i></i></div>"
                '<div class="ends"><span>0</span><span>1</span></div>')
        st.caption("The score is not a calibrated probability. The model also does not check "
                   "that the image matches the chosen scan type.")

st.subheader("How reliable is this model?")
st.html('<div class="facts">'
        f'<div><strong>{metrics["accuracy"]:.1%}</strong><span>Accuracy on {metrics["test_images"]} test images</span></div>'
        f'<div><strong>{metrics["sensitivity"]:.1%}</strong><span>Of positive X-rays it caught (sensitivity)</span></div>'
        f'<div><strong>{metrics["specificity"]:.1%}</strong><span>Of normal X-rays it cleared (specificity)</span></div>'
        f'<div><strong>{metrics["roc_auc"]:.3f}</strong><span>ROC AUC, where 1 is perfect</span></div></div>')
