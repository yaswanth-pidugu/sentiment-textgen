import torch
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM

_SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
_GENERATION_MODEL = "distilgpt2"

_device = 0 if torch.cuda.is_available() else -1

def get_sentiment_pipeline():
    tok = AutoTokenizer.from_pretrained(_SENTIMENT_MODEL)
    mdl = AutoModelForSequenceClassification.from_pretrained(_SENTIMENT_MODEL)
    return pipeline("sentiment-analysis", model=mdl, tokenizer=tok, device=_device)

def get_generation_pipeline():
    tok = AutoTokenizer.from_pretrained(_GENERATION_MODEL)
    mdl = AutoModelForCausalLM.from_pretrained(_GENERATION_MODEL)
    return pipeline("text-generation", model=mdl, tokenizer=tok, device=_device)
