import io
import os
import pickle
import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

st.set_page_config(
    page_title="Text Generation Studio (.pkl)",
    page_icon="✨",
    layout="centered",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    .result-box {
        background-color: #f0fdf4;
        border-left: 5px solid #16a34a;
        padding: 1rem 1.25rem;
        border-radius: 0.5rem;
        font-size: 1.05rem;
        line-height: 1.7;
        color: #14532d;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DEFAULT_PKL_PATH = "text_generation_model.pkl"


class CPUUnpickler(pickle.Unpickler):
    """يضمن فتح ملفات .pkl المحفوظة على GPU حتى لو الجهاز الحالي يعمل على CPU فقط."""
    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
        return super().find_class(module, name)


def load_bundle_from_bytes(raw_bytes: bytes):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bundle = CPUUnpickler(io.BytesIO(raw_bytes)).load()
    if isinstance(bundle, dict) and "model" in bundle and "tokenizer" in bundle:
        tokenizer = bundle["tokenizer"]
        model = bundle["model"].to(device)
        model_name = bundle.get("model_name", "Loaded from .pkl")
    else:
        model = bundle.to(device)
        model_name = getattr(getattr(model, "config", None), "_name_or_path", "distilgpt2")
        tokenizer = AutoTokenizer.from_pretrained(model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    model.eval()
    return tokenizer, model, device, model_name


@st.cache_resource(show_spinner="جاري قراءة ملف الموديل (.pkl)...")
def load_local_pkl(pkl_path: str):
    with open(pkl_path, "rb") as f:
        return load_bundle_from_bytes(f.read())


@st.cache_resource(show_spinner="جاري تحميل الموديل الاحتياطي...")
def load_hf_fallback(model_name: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    model.eval()
    return tokenizer, model, device, model_name


st.title("✨ Simple Text Generation App")
st.caption("يشتغل مباشرة بملف `text_generation_model.pkl` المستخرج من Colab (أو برفعه من القائمة الجانبية)")

# ---------------- Sidebar Settings ----------------
with st.sidebar:
    st.header("📦 مصدر الموديل (.pkl)")
    uploaded_pkl = st.file_uploader(
        "ارفع ملف الموديل (.pkl) أو ضعه بجانب app.py باسم text_generation_model.pkl",
        type=["pkl"],
    )

    local_pkl_exists = os.path.exists(DEFAULT_PKL_PATH)

    if uploaded_pkl is None and not local_pkl_exists:
        fallback_choice = st.selectbox(
            "أو جرب موديل جاهز مؤقتاً لحين وضع ملف الـ .pkl",
            options=["distilgpt2", "gpt2", "aubmindlab/aragpt2-base"],
            index=0,
        )
    else:
        fallback_choice = "distilgpt2"

    st.header("⚙️ إعدادات التوليد")
    max_new_tokens = st.slider("عدد الرموز المولّدة (Max New Tokens)", 15, 150, 50, 5)
    temperature = st.slider("درجة التنوع (Temperature)", 0.2, 1.3, 0.7, 0.1)
    show_details = st.checkbox("عرض خطوات الـ Tokenization والـ Input/Output", value=True)

if uploaded_pkl is not None:
    tokenizer, model, device, active_model_name = load_bundle_from_bytes(uploaded_pkl.getvalue())
    st.sidebar.success(f"شغال من الملف المرفوع: {uploaded_pkl.name} ({active_model_name})")
elif local_pkl_exists:
    tokenizer, model, device, active_model_name = load_local_pkl(DEFAULT_PKL_PATH)
    st.sidebar.success(f"شغال تلقائياً من: {DEFAULT_PKL_PATH} ({active_model_name})")
else:
    tokenizer, model, device, active_model_name = load_hf_fallback(fallback_choice)
    st.sidebar.info(f"وضع تجريبي ({active_model_name}) — ضع {DEFAULT_PKL_PATH} بجوار الكود للتشغيل المباشر.")

# ---------------- Sample Prompts ----------------
is_arabic = "aragpt2" in str(active_model_name).lower()
samples = (
    [
        "الذكاء الاصطناعي يساعد المطورين في بناء تطبيقات",
        "تعتمد نماذج توليد النصوص في معالجة اللغات الطبيعية على",
        "مستقبل التكنولوجيا والتعليم الرقمي في العالم العربي سوف",
    ]
    if is_arabic
    else [
        "Artificial intelligence helps developers build smart applications that",
        "In natural language processing, text generation models predict",
        "Learning Python programming makes data analysis easier because",
    ]
)

if "corpus_input" not in st.session_state or st.session_state.get("last_model") != active_model_name:
    st.session_state["corpus_input"] = samples[0]
    st.session_state["last_model"] = active_model_name

st.subheader("1️⃣ إدخال النص (Corpus)")
cols = st.columns(3)
for idx, sample_text in enumerate(samples):
    if cols[idx].button(f"مثال {idx + 1}", use_container_width=True):
        st.session_state["corpus_input"] = sample_text

corpus = st.text_area("النص المبدئي (Input Corpus):", key="corpus_input", height=110)

if st.button("🚀 ولّد النص الآن (Generate)", type="primary", use_container_width=True):
    clean_corpus = corpus.strip()
    if not clean_corpus:
        st.warning("من فضلك اكتب جملة في خانة الـ Corpus أولاً.")
    else:
        tokens = tokenizer.tokenize(clean_corpus)
        encoded = tokenizer(clean_corpus, return_tensors="pt", padding=True, truncation=True)

        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        input_len = input_ids.shape[1]

        with st.spinner("جاري توليد التكملة..."):
            with torch.no_grad():
                output_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.9,
                    repetition_penalty=1.15,
                    pad_token_id=tokenizer.pad_token_id,
                )

        new_token_ids = output_ids[0][input_len:]
        continuation_text = tokenizer.decode(new_token_ids, skip_special_tokens=True).strip()
        full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

        st.subheader("2️⃣ النتيجة المولّدة (Output)")
        st.markdown("**التكملة التي ولّدها الموديل:**")
        st.markdown(f'<div class="result-box">{continuation_text}</div>', unsafe_allow_html=True)

        st.markdown("**النص الكامل (Input + Output):**")
        st.code(full_text, language=None)

        if show_details:
            with st.expander("🔍 تفاصيل الـ Tokenization وهندلة الـ Input والـ Output", expanded=True):
                m1, m2, m3 = st.columns(3)
                m1.metric("Input Tokens", input_len)
                m2.metric("Generated Tokens", len(new_token_ids))
                m3.metric("Total Output Tokens", int(output_ids.shape[1]))

                st.markdown("**الـ Tokens المستخرجة من الـ Corpus:**")
                st.write(tokens)

                st.markdown("**أرقام الـ Input (`input_ids`):**")
                st.code(str(encoded["input_ids"][0].tolist()), language="json")

                st.markdown("**أرقام الـ Output الجديد (`new_token_ids`):**")
                st.code(str(new_token_ids.tolist()), language="json")
