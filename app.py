import os
import re
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import torch
import matplotlib.pyplot as plt
import shap
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# PAGE CONFIG
st.set_page_config(
    page_title="Prediksi Depresi – IndoBERTweet + SHAP",
    layout="wide",
)

# Custom CSS
st.markdown("""
<style>
/* Kecilkan button supaya mirip chip */
.stButton > button {
    font-size: 12px !important;
    padding: 4px 10px !important;
    border-radius: 14px !important;
    line-height: 1.3 !important;
}
</style>
""", unsafe_allow_html=True)


# KONFIGURASI PATH DAN PARAMETER MODEL
BASE_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE_DIR, "model_indobertweet_depresi_final")
DATA_TEST_PATH = os.path.join(BASE_DIR, "..", "Dataset", "Split", "test.csv")

# Nama kelas output model
CLASS_NAMES = ["Normal", "Depresi"]
# Parameter input model
MAX_LENGTH = 128
MAX_EVALS = 400
TOP_K = 15

# Global fixed
GLOBAL_N = 300
GLOBAL_TOP_SHOW = 20


_sw_path = os.path.join(BASE_DIR, "..", "Dataset", "id.stopwords.02.01.2016.txt")
with open(_sw_path, "r", encoding="utf-8") as f:
    CUSTOM_STOPWORDS = set(f.read().splitlines())

# UTIL: render SHAP HTML
def st_shap(html: str, height: int = 260):
    custom_css = """
    <style>
      .shap-outputs *,
      .shap_outputs *,
      [class*="shap-outputs"] *,
      [class*="shap_outputs"] * {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        color: #111827 !important;
        padding: 0 !important;
        margin: 0 8px 0 0 !important;
        border-radius: 0 !important;
        text-decoration: none !important;
      }
      .shap-outputs button,
      .shap_outputs button,
      [class*="shap-outputs"] button,
      [class*="shap_outputs"] button {
        background: transparent !important;
        border: none !important;
        padding: 0 !important;
        border-radius: 0 !important;
      }
      .shap-outputs [aria-selected="false"],
      .shap_outputs [aria-selected="false"],
      [class*="shap-outputs"] [aria-selected="false"],
      [class*="shap_outputs"] [aria-selected="false"] {
        background: transparent !important;
        color: #111827 !important;
        padding: 0 !important;
        border-radius: 0 !important;
      }
      .shap-outputs [aria-selected="true"],
      .shap_outputs [aria-selected="true"],
      [class*="shap-outputs"] [aria-selected="true"],
      [class*="shap_outputs"] [aria-selected="true"],
      .shap-outputs .selected,
      .shap_outputs .selected,
      .shap-outputs .active,
      .shap_outputs .active {
        padding: 2px 8px !important;
        border-radius: 6px !important;
        color: #ffffff !important;
      }
      .shap-outputs [aria-selected="true"]:nth-child(1),
      .shap_outputs [aria-selected="true"]:nth-child(1),
      [class*="shap-outputs"] [aria-selected="true"]:nth-child(1),
      [class*="shap_outputs"] [aria-selected="true"]:nth-child(1) {
        background: #008bfb !important;
      }
      .shap-outputs [aria-selected="true"]:nth-child(2),
      .shap_outputs [aria-selected="true"]:nth-child(2),
      [class*="shap-outputs"] [aria-selected="true"]:nth-child(2),
      [class*="shap_outputs"] [aria-selected="true"]:nth-child(2) {
        background: #ff0051 !important;
      }
      .shap-outputs *:hover,
      .shap_outputs *:hover,
      [class*="shap-outputs"] *:hover,
      [class*="shap_outputs"] *:hover {
        cursor: pointer !important;
        text-decoration: underline !important;
      }
    </style>
    """
    shap_html = f"<head>{shap.getjs()}{custom_css}</head><body>{html}</body>"
    components.html(shap_html, height=height, scrolling=False)

# LOAD MODEL + TOKENIZER
@st.cache_resource
def load_model_tokenizer():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, local_files_only=True)
    model.to(device)
    model.eval()
    return tokenizer, model, device

tokenizer, model, device = load_model_tokenizer()

# PREDIKSI PROB
def predict_proba_single(text: str):
    """Menghasilkan probabilitas prediksi untuk satu teks."""
    enc = tokenizer([text], truncation=True, padding=True, max_length=MAX_LENGTH, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()[0]
    return probs

# LOGITS for SHAP
def predict_logits_batch(texts):
    """Fungsi prediksi logit untuk beberapa teks sekaligus."""
    if isinstance(texts, str): texts = [texts]
    elif isinstance(texts, np.ndarray): texts = texts.reshape(-1).tolist()
    else: texts = list(texts)
    if len(texts) > 0 and isinstance(texts[0], (list, tuple, np.ndarray)):
        texts = [" ".join(map(str, t)) for t in texts]
    texts = [str(t) for t in texts]
    enc = tokenizer(texts, truncation=True, padding=True, max_length=MAX_LENGTH, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits.detach().cpu().numpy()
    return logits

def predict_logits_single(text: str):
    enc = tokenizer([text], truncation=True, padding=True, max_length=MAX_LENGTH, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits.detach().cpu().numpy()[0]
    return logits

# SHAP EXPLAINER
@st.cache_resource
def load_shap_explainer():
    """Membuat SHAP explainer untuk model IndoBERTweet."""
    masker = shap.maskers.Text(tokenizer)
    explainer = shap.Explainer(predict_logits_batch, masker, algorithm="partition", output_names=CLASS_NAMES)
    return explainer

explainer = load_shap_explainer()


def clean_text(text):
    text = re.sub(r"[^\x00-\x7F]+", " ", str(text))          # hapus unicode
    text = re.sub(r"\n+", " ", text)                           # hapus newline
    text = re.sub(r"\brt\b", " ", text, flags=re.IGNORECASE)   # hapus rt
    text = re.sub(r"@\w+", " ", text)                          # hapus mention
    text = re.sub(r"http\S+|www\.\S+", " ", text)              # hapus URL
    text = text.replace("#", " ")                              # hapus simbol #
    text = text.lower()                                        # ubah ke huruf kecil
    text = re.sub(r"\s+", " ", text).strip()                   # rapikan spasi
    text = re.sub(r'[^\w\s]', '', text) 
    return text

def clean_bar_explanation(exp_1class):
    """Filter token kosong dan stopwords dari hasil SHAP untuk Bar Plot."""
    tokens = np.array(list(exp_1class.data), dtype=object)
    values = np.array(exp_1class.values)
    mask = np.array([
        (t is not None) and
        (str(t).strip() != "") and
        (str(t).strip().lower() not in CUSTOM_STOPWORDS)
        for t in tokens
    ])
    return shap.Explanation(
        values=values[mask],
        data=tokens[mask],
        feature_names=[str(t) for t in tokens[mask]]
    )

# RINGKASAN INTERPRETASI
def generate_easy_summary(pred_class, exp_1class):
    """Buat ringkasan interpretasi dari hasil SHAP, token stopwords difilter."""
    values = np.array(exp_1class.values)
    tokens = np.array(list(exp_1class.data), dtype=object)
    df = pd.DataFrame({"token": tokens, "value": values})
    # Hapus token kosong dan stopwords
    df = df[df["token"].str.strip() != ""]
    df = df[~df["token"].str.strip().str.lower().isin(CUSTOM_STOPWORDS)]

    # Hitung Total Skor
    total_dep = df[df["value"] > 0]["value"].sum()
    total_norm = df[df["value"] < 0]["value"].abs().sum()

    # Pisahkan token Depresi & Normal
    df_dep = df[df["value"] > 0].sort_values("value", ascending=False)
    df_norm = df[df["value"] < 0].sort_values("value", ascending=True)

    msg = ""

    if pred_class == "Depresi":
        top_pro = df_dep.head(3)
        top_contra = df_norm.head(1)
        pro_details = [f"**'{r['token'].strip()}'** (+{r['value']:.2f})" for _, r in top_pro.iterrows()]
        pro_str = ", ".join(pro_details)
        has_resistance = False
        contra_str = ""
        if not top_contra.empty:
            contra_val = abs(top_contra.iloc[0]['value'])
            contra_tok = top_contra.iloc[0]['token'].strip()
            if contra_val > 0.5:
                has_resistance = True
                contra_str = f"**'{contra_tok}'** (-{contra_val:.2f})"
        msg = (
            f"Prediksi model mengarah ke **Depresi** karena secara keseluruhan "
            f"kontribusi SHAP ke arah depresi lebih dominan dibandingkan arah normal. "
        )
        if has_resistance:
            msg += (
                f"Meskipun terdapat kontribusi ke arah normal dari token {contra_str}, "
                f"keputusan akhir model tetap didorong oleh token-token dengan kontribusi "
                f"lebih kuat ke arah depresi, terutama {pro_str}."
            )
        else:
            msg += f"Kontribusi terbesar ke arah depresi berasal dari token {pro_str}."

    else:
        top_pro = df_norm.head(3)
        top_contra = df_dep.head(1)
        pro_details = [f"**'{r['token'].strip()}'** ({r['value']:.2f})" for _, r in top_pro.iterrows()]
        pro_str = ", ".join(pro_details)
        has_resistance = False
        contra_str = ""
        if not top_contra.empty:
            contra_val = top_contra.iloc[0]['value']
            contra_tok = top_contra.iloc[0]['token'].strip()
            if contra_val > 0.5:
                has_resistance = True
                contra_str = f"**'{contra_tok}'** (+{contra_val:.2f})"
        msg = (
            f"Prediksi model mengarah ke **Normal** karena secara keseluruhan "
            f"kontribusi SHAP ke arah normal lebih dominan dibandingkan kontribusi "
            f"ke arah depresi. "
        )
        if has_resistance:
            msg += (
                f"Meskipun terdapat token bermuatan depresi seperti {contra_str}, "
                f"kontribusi token {pro_str} lebih kuat sehingga prediksi akhir "
                f"tetap berada pada kelas Normal."
            )
        else:
            msg += f"Keputusan ini terutama dipengaruhi oleh token {pro_str}."

    return msg

# UI
st.title("Deteksi Depresi pada Teks (IndoBERTweet + SHAP)")

# Input Teks
text = st.text_area(
    "Masukkan teks / tweet:",
    value=st.session_state.get("selected_text", ""),
    height=140,
    placeholder="Masukkan Teks"
)

if st.button("Prediksi & Jelaskan (SHAP)"):
    if not text.strip():
        st.warning("Teks masih kosong.")
    else:
        text_in = clean_text(text)

        if not text_in:
            st.warning("Teks tidak valid setelah dibersihkan (mungkin hanya berisi mention/link).")
        else:
            st.info(f"Teks bersih: **{text_in}**")

            probs = predict_proba_single(text_in)
            p_norm, p_dep = float(probs[0]), float(probs[1])

            logits = predict_logits_batch([text_in])[0]
            logit_norm, logit_dep = float(logits[0]), float(logits[1])

            pred_idx = int(np.argmax(probs))
            pred = CLASS_NAMES[pred_idx]

            st.markdown("## Hasil Prediksi")

            color = "#ff0051" if pred == "Depresi" else "#008bfb"
            st.markdown(
                f"""
                <div style="padding:15px 0;">
                    <div style="font-size:14px; color:#6b7280;">Prediksi Model</div>
                    <div style="font-size:36px; font-weight:700; color:{color};">{pred}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown("### Probabilitas")
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(
                    f"""
                    <div style="background:#f9fafb;padding:15px;border-radius:10px;">
                        <div style="font-size:13px;color:#6b7280;">Normal</div>
                        <div style="font-size:26px;font-weight:600;">{p_norm:.6f}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            with col2:
                st.markdown(
                    f"""
                    <div style="background:#f9fafb;padding:15px;border-radius:10px;">
                        <div style="font-size:13px;color:#6b7280;">Depresi</div>
                        <div style="font-size:26px;font-weight:600;">{p_dep:.6f}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.markdown("### Nilai Logits")
            col3, col4 = st.columns(2)
            with col3:
                st.markdown(
                    f"""
                    <div style="background:#f3f4f6;padding:15px;border-radius:10px;">
                        <div style="font-size:13px;color:#6b7280;">Logit Normal</div>
                        <div style="font-size:22px;font-weight:600;">{logit_norm:.6f}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            with col4:
                st.markdown(
                    f"""
                    <div style="background:#f3f4f6;padding:15px;border-radius:10px;">
                        <div style="font-size:13px;color:#6b7280;">Logit Depresi</div>
                        <div style="font-size:22px;font-weight:600;">{logit_dep:.6f}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.write("---")

            # SHAP compute
            with st.spinner("Menghitung SHAP values..."):
                sv = explainer([text_in], max_evals=MAX_EVALS)

            # 1) SHAP Text Plot — semua token (konteks terjaga)
            st.markdown("### SHAP Text Plot (Normal/Depresi)")
            html = shap.plots.text(sv[0], display=False)
            st_shap(html, height=220)

            # 2) Bar Plot — token sudah difilter stopwords
            cidx = 1
            exp_1class = sv[0, :, cidx]

            st.markdown("### Bar Plot Token")
            sv_bar = clean_bar_explanation(exp_1class)
            shap.plots.bar(sv_bar, max_display=TOP_K, show=False)
            st.pyplot(plt.gcf())
            plt.clf()

            # 3) Ringkasan interpretasi — token stopwords difilter
            summary_text = generate_easy_summary(pred, exp_1class)
            st.markdown("### Ringkasan Interpretasi")
            if pred == "Depresi":
                st.error(summary_text)
            else:
                st.info(summary_text)