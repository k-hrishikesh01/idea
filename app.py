# app.py
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModel
import torch
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import re
from typing import List, Optional

# ----------------------
# CONFIG
# ----------------------
API_KEY = "local_dev_key_123"
MODEL_ID = "allenai/scibert_scivocab_uncased"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOP_K_KEYWORDS = 6

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "a", "an", "of", "in", "on", "to", "is", "are",
    "by", "as", "using", "use", "model", "system", "approach", "from", "be", "it", "its", "we", "our"
}

TECH_TERMS = [
    "cnn", "rnn", "transformer", "bert", "scibert", "adversarial", "bayesian", "svm", "svms",
    "gradient", "loss", "backprop", "epoch", "fine-tune", "dataset", "cross-validation",
    "regularization", "dropout", "attention", "embedding", "tokenization", "feature", "overfitting"
]

DOMAIN_SEEDS = {
    "cybersecurity": ["phishing", "malware", "intrusion", "vulnerability", "encryption", "IDS"],
    "robotics": ["robot", "actuator", "path planning", "control", "SLAM", "sensors"],
    "nlp": ["language", "token", "translation", "sentiment", "sequence", "transformer"],
    "computer_vision": ["image", "detection", "segmentation", "cnn", "object recognition"],
    "healthcare": ["medical", "diagnosis", "clinical", "patient", "imaging", "biomedical"],
    "embedded_iot": ["sensor", "microcontroller", "RTOS", "firmware", "edge", "low-power"]
}

# ----------------------
# APP + MODEL LOAD
# ----------------------
app = FastAPI(title="SciBERT Analysis API (Option D)")

tokenizer = None
model = None
domain_embeddings = {}

@app.on_event("startup")
def load_scibert():
    global tokenizer, model, domain_embeddings

    print(">> Loading SciBERT...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID)
    model.to(DEVICE)
    model.eval()
    print(">> SciBERT ready.")

    print(">> Computing domain embeddings...")
    domain_embeddings = {}
    for d, seeds in DOMAIN_SEEDS.items():
        domain_text = " ".join(seeds)
        try:
            domain_embeddings[d] = get_embedding_np(domain_text)
        except Exception:
            domain_embeddings[d] = get_embedding_np(d.replace("_", " "))
    print(">> Domain embeddings ready.")

# ----------------------
# EMBEDDING HELPERS
# ----------------------
def mean_pooling(last_hidden_state, attention_mask):
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
    sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    return sum_embeddings / sum_mask

@torch.no_grad()
def get_embedding_np(text: str, max_length: Optional[int] = None) -> np.ndarray:
    enc = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=max_length)
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    outputs = model(**enc, output_hidden_states=False, return_dict=True)
    last_hidden = outputs.last_hidden_state
    emb = mean_pooling(last_hidden, enc["attention_mask"])
    emb = emb.cpu().numpy()[0]
    norm = np.linalg.norm(emb)
    if norm > 0:
        emb = emb / norm
    return emb

# ----------------------
# UTILITIES
# ----------------------
def extract_keywords_simple(text: str, top_k: int = TOP_K_KEYWORDS):
    tokens = re.split(r'\W+', text.lower())
    tokens = [t for t in tokens if t and len(t) > 2 and t not in STOPWORDS and not t.isdigit()]
    freq = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    sorted_tokens = sorted(freq.items(), key=lambda kv: (-kv[1], -len(kv[0])))
    keywords = [k for k, _ in sorted_tokens][:top_k]

    toks = [t for t in re.split(r'\W+', text.lower()) if t]
    bigrams = []
    for i in range(len(toks)-1):
        a, b = toks[i], toks[i+1]
        if a not in STOPWORDS and b not in STOPWORDS and len(a) > 2 and len(b) > 2:
            bg = f"{a} {b}"
            if bg not in bigrams:
                bigrams.append(bg)
        if len(bigrams) >= 3:
            break
    return {"keywords": keywords, "bigrams": bigrams}

def classify_domain_by_similarity(text: str):
    emb = get_embedding_np(text)
    scores = {}
    for d, demb in domain_embeddings.items():
        scores[d] = float(cosine_similarity([emb], [demb])[0, 0])
    best_domain = max(scores, key=scores.get)
    return {"domain": best_domain, "score": scores[best_domain], "scores": scores}

def technical_depth_score(text: str):
    t = text.lower()
    present = sum(1 for term in TECH_TERMS if re.search(r'\b' + re.escape(term) + r'\b', t))
    term_ratio = present / max(1, len(TECH_TERMS))

    toks = [tok for tok in re.split(r'\W+', t) if tok]
    avg_token_len = float(sum(len(x) for x in toks)) / max(1, len(toks))
    normalized_len = min(1.0, max(0.0, (avg_token_len - 3) / 9))

    code_like = 1.0 if re.search(r'\b(cnn|rnn|epoch|loss|gradient|dataset|fine-?tune)\b', t) else 0.0
    score = 0.5 * term_ratio + 0.3 * normalized_len + 0.2 * code_like
    return float(score), {"term_ratio": term_ratio, "avg_token_len": avg_token_len, "code_like": code_like}

# ----------------------
# Pydantic Models
# ----------------------
class TextIn(BaseModel):
    text: str

class ScoreDomainIn(BaseModel):
    text: str
    domain_keywords: Optional[List[str]] = None

# ----------------------
# Helper for API Key
# ----------------------
def check_key(x_api_key: str):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")

# ----------------------
# ENDPOINTS
# ----------------------
@app.post("/embed")
def embed(data: TextIn, x_api_key: str = Header(None)):
    check_key(x_api_key)
    emb = get_embedding_np(data.text)
    return {"embedding": emb.tolist(), "dim": len(emb)}

@app.post("/analyze")
def analyze(data: TextIn, x_api_key: str = Header(None)):
    check_key(x_api_key)
    analysis = extract_keywords_simple(data.text)
    emb = get_embedding_np(data.text)
    domain_info = classify_domain_by_similarity(data.text)
    tech_score, tech_meta = technical_depth_score(data.text)
    return {
        "keywords": analysis["keywords"],
        "bigrams": analysis["bigrams"],
        "embedding": emb.tolist(),
        "domain": domain_info["domain"],
        "domain_scores": domain_info["scores"],
        "domain_score": domain_info["score"],
        "technical_depth_score": tech_score,
        "technical_depth_meta": tech_meta
    }

@app.post("/score_relevance")
def score_relevance(data: ScoreDomainIn, x_api_key: str = Header(None)):
    check_key(x_api_key)
    text_emb = get_embedding_np(data.text)
    if not data.domain_keywords:
        return {"score": 0.0, "note": "no domain keywords provided"}
    domain_text = " ".join(data.domain_keywords)
    domain_emb = get_embedding_np(domain_text)
    score = float(cosine_similarity([text_emb], [domain_emb])[0,0])
    return {"score": score, "domain_text": domain_text}

@app.post("/validate_presence")
def validate_presence(data: ScoreDomainIn, x_api_key: str = Header(None)):
    check_key(x_api_key)
    present = []
    t = data.text.lower()
    if not data.domain_keywords:
        return {"present": [], "ratio": 0.0}
    for kw in data.domain_keywords:
        if kw.lower() in t:
            present.append(kw)
    ratio = float(len(present) / max(1, len(data.domain_keywords)))
    return {"present": present, "ratio": ratio}

@app.get("/domains")
def list_domains(x_api_key: str = Header(None)):
    check_key(x_api_key)
    out = {}
    for d, seeds in DOMAIN_SEEDS.items():
        out[d] = {"seeds": seeds}
    return out
