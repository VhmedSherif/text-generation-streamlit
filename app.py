import os
import pickle
import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

st.set_page_config(
    page_title="Text Generation Studio",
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


@st.cache_resource(show_spinner="جاري تجهيز وتشغيل ملف الموديل تلقائياً...")
def load_or_build_pkl_model(model_name: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    default_pkl = "text_generation_model.pkl"
    auto_pkl = f"model_{model_name.replace('/', '_')}.pkl"

    # إذا كان ملف text_generation_model.pkl موجوداً في المشروع أو تم إنشاؤه مسبقاً على السيرفر يقرأه مباشرة
    target_pkl = default_pkl if os.path.exists(default_pkl) else auto_pkl

    if os.path.exists(target_pkl):
        with open(target_pkl, "rb") as f:
            bundle = pickle.load(f)
        tokenizer = bundle["tokenizer"]
        model = bundle["model"].to(device)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.pad_token_id
        model.eval()

        # بناء وحفظ ملف الـ .pkl تلقائياً داخل المشروع ليعمل مباشرة دون أي رفع يدوي
        with open(auto_pkl, "wb") as f:
            pickle.dump(
                {
                    "model_name": model_name,
                    "tokenizer": tokenizer,
                    "model": model,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        target_pkl = auto_pkl
        model = model.to(device)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    model.eval()
    return tokenizer, model, device, target_pkl


st.title("✨ Simple Text Generation App")
st.caption("ادخل الـ Corpus ⬅️ شوف الـ Tokenization ⬅️ استلم الـ Output المولّد مباشرة")

# ---------------- Sidebar Settings ----------------
with st.sidebar:
    st.header("⚙️ إعدادات الموديل")
    model_choice = st.selectbox(
        "اختر الموديل",
        options=[
            "distilgpt2",
            "gpt2",
            "aubmindlab/aragpt2-base",
        ],
        index=0,
        help="distilgpt2 و gpt2 للإنجليزي، و aragpt2-base للعربي",
    )

    max_new_tokens = st.slider("عدد الرموز المولّدة (Max New Tokens)", 15, 150, 50, 5)
    temperature = st.slider("درجة التنوع (Temperature)", 0.2, 1.3, 0.7, 0.1)
    show_details = st.checkbox("عرض خطوات الـ Tokenization والـ Input/Output", value=True)

tokenizer, model, device, active_pkl_file = load_or_build_pkl_model(model_choice)
st.sidebar.success(f"✅ شغال مباشرة من داخل المشروع ({active_pkl_file})")

# ---------------- Sample Prompts ----------------
is_arabic = "aragpt2" in model_choice.lower()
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

if "corpus_input" not in st.session_state or st.session_state.get("last_model") != model_choice:
    st.session_state["corpus_input"] = samples[0]
    st.session_state["last_model"] = model_choice

st.subheader("1️⃣ إدخال النص (Corpus)")
st.caption("اكتب بداية الجملة بنفسك أو اضغط على مثال جاهز:")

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
