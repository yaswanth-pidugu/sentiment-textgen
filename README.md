# Sentiment-Aligned AI Text Generator

An interview-ready ML mini-project: detect the sentiment of a user prompt and generate a coherent paragraph/essay aligned with that sentiment.

## ✨ Features
- **Auto sentiment detection** (RoBERTa-based) or **manual override**
- **Sentiment-steered generation** using DistilGPT-2
- Streamlit UI with controls: length, temperature, top-p/top-k, repetition penalty, seed
- CPU-friendly defaults; GPU auto-used if available

## 🧠 Approach
1. **Sentiment Analysis:** We use `cardiffnlp/twitter-roberta-base-sentiment-latest`, a RoBERTa classifier trained on large, diverse Twitter/X data. It predicts `positive`, `neutral`, or `negative`.
2. **Sentiment-Aligned Generation:** We steer a causal LM (`distilgpt2`) with a short **prefix instruction** (e.g., “In a hopeful and uplifting tone, ...”) concatenated with the user prompt. This soft-conditioning reliably biases tone without fine-tuning.
3. **Controls:** Temperature, top-p/k, repetition penalty help trade off creativity vs. coherence. Seed ensures reproducibility.

> Optional next step (not required): fine-tune GPT-2 on sentiment-labeled corpora or use reinforcement learning from human feedback to improve alignment. Another path is plug-and-play methods (PPLM), but that’s heavier.

## 📦 Setup
```bash
# 1) Create venv (recommended)
python -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate

# 2) Install deps
pip install -r requirements.txt

# 3) Run app
streamlit run app.py
