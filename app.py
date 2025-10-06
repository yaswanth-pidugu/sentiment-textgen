import streamlit as st
from models import get_sentiment_pipeline, get_generation_pipeline
from utils import normalize_sentiment, STEER_PREFIX, set_seed

st.set_page_config(page_title="Sentiment-Aligned Text Generator", page_icon="📝", layout="centered")

@st.cache_resource(show_spinner=False)
def load_pipes():
    s = get_sentiment_pipeline()
    g = get_generation_pipeline()
    return s, g

st.title("📝 Sentiment-Aligned AI Text Generator")
st.caption("Detects your prompt’s sentiment and generates a matching paragraph/essay.")

with st.sidebar:
    st.subheader("⚙️ Generation Controls")
    max_len = st.slider("Max tokens", min_value=60, max_value=400, value=180, step=10)
    temp = st.slider("Temperature", min_value=0.2, max_value=1.5, value=0.9, step=0.05)
    top_p = st.slider("Top-p (nucleus)", min_value=0.1, max_value=1.0, value=0.92, step=0.02)
    top_k = st.slider("Top-k", min_value=0, max_value=100, value=50, step=5)
    rep_pen = st.slider("Repetition penalty", min_value=1.0, max_value=2.0, value=1.15, step=0.05)
    seed = st.number_input("Seed (reproducibility)", min_value=0, max_value=10_000, value=42, step=1)

st.subheader("1) Enter your prompt")
prompt = st.text_area("Describe your topic, situation, or idea", height=140, placeholder="e.g., I just got an internship offer and I’m excited about moving to a new city")

st.subheader("2) Sentiment mode")
mode = st.radio("Choose how sentiment is set", ["Auto (detect from prompt)", "Manual"], horizontal=True)
manual = None
if mode == "Manual":
    manual = st.selectbox("Select sentiment", ["positive", "neutral", "negative"])

col1, col2 = st.columns(2)
with col1:
    gen_btn = st.button("Generate", type="primary")
with col2:
    st.button("Try sample", help="Inserts a quick example", on_click=lambda: st.session_state.update(
        {"prompt": "The project deadline is tomorrow and the team is struggling to finish the final features."}
    ))

if "prompt" in st.session_state and not prompt:
    prompt = st.session_state["prompt"]

if gen_btn:
    if not prompt.strip():
        st.warning("Please enter a prompt.")
        st.stop()

    set_seed(seed)
    with st.spinner("Loading models and generating..."):
        sp, gp = load_pipes()

        if manual:
            sentiment = manual
            score = None
        else:
            res = sp(prompt)[0]
            sentiment = normalize_sentiment(res["label"])
            score = float(res.get("score", 0.0))

        steer = STEER_PREFIX[sentiment]
        # Simple steering: prepend small instruction + original prompt
        full_prompt = f"{steer}{prompt.strip()} "

        out = gp(
            full_prompt,
            do_sample=True,
            max_new_tokens=max_len,
            temperature=temp,
            top_p=top_p,
            top_k=top_k if top_k > 0 else None,
            repetition_penalty=rep_pen,
            eos_token_id=gp.tokenizer.eos_token_id,
            pad_token_id=gp.tokenizer.eos_token_id
        )[0]["generated_text"]

    st.markdown("### 3) Result")
    meta = f"**Detected sentiment:** `{sentiment}`"
    if score is not None:
        meta += f"  •  **Confidence:** `{score:.2f}`"
    st.caption(meta)

    # Trim the steering prefix from the visible part but keep the generated text that follows
    display_text = out[len(STEER_PREFIX[sentiment]):].strip()
    st.write(display_text)

    st.info("Tip: Switch to **Manual** and try another sentiment or adjust temperature/length for variation.")
