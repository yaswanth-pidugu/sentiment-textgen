import random
import numpy as np
import torch

LABEL_MAP = {
    "negative": ["NEGATIVE", "LABEL_0", "0"],
    "neutral":  ["NEUTRAL", "LABEL_1", "1"],
    "positive": ["POSITIVE", "LABEL_2", "2"]
}

# sentiment → steering prefixes (keep them short and general)
STEER_PREFIX = {
    "positive": "In a hopeful and uplifting tone, ",
    "neutral":  "In an objective and balanced tone, ",
    "negative": "In a somber and critical tone, "
}

def normalize_sentiment(label: str) -> str:
    u = label.upper()
    for k, vals in LABEL_MAP.items():
        if u in vals:
            return k
    # best-effort fallback
    if "POS" in u: return "positive"
    if "NEG" in u: return "negative"
    return "neutral"

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
