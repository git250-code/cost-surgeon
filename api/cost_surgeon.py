from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
import io
from pathlib import Path

# -------------------------
# Model definition (same as training)
# -------------------------
class TabTransformer(nn.Module):
    def __init__(self,
                 categorical_cardinalities,
                 num_numeric,
                 embed_dim: int = 64,
                 n_transformer_layers: int = 2,
                 n_heads: int = 4,
                 mlp_hidden: int = 128,
                 num_classes: Optional[int] = None,
                 use_anomaly_head: bool = True):
        super().__init__()
        self.n_cat = len(categorical_cardinalities)
        self.embed_dim = embed_dim
        self.embeddings = nn.ModuleList([nn.Embedding(card, embed_dim) for card in categorical_cardinalities])
        self.num_proj = nn.Linear(num_numeric, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=n_heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_transformer_layers)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(mlp_hidden, mlp_hidden // 2),
            nn.ReLU()
        )
        self.category_head = nn.Linear(mlp_hidden // 2, num_classes) if num_classes else None
        self.anomaly_head = nn.Sequential(nn.Linear(mlp_hidden // 2, 1), nn.Sigmoid()) if use_anomaly_head else None

    def forward(self, cat_idxs: torch.LongTensor, num: torch.FloatTensor):
        cat_embs = [emb(cat_idxs[:, i]) for i, emb in enumerate(self.embeddings)]
        cat_stack = torch.stack(cat_embs, dim=1)
        num_token = self.num_proj(num).unsqueeze(1)
        tokens = torch.cat([cat_stack, num_token], dim=1)
        out = self.transformer(tokens)
        pooled = out.mean(dim=1)
        h = self.mlp(pooled)
        cat_logits = self.category_head(h) if self.category_head else None
        anom = self.anomaly_head(h).squeeze(-1) if self.anomaly_head else None
        return cat_logits, anom


# -------------------------
# Load artifacts
# -------------------------
def load_artifacts(path: Path, device: str = "cpu"):
    chk = torch.load(path, map_location=device)

    # LabelEncoders
    encoders = {}
    if "encoders" in chk and chk["encoders"] is not None:
        for k, classes_list in chk["encoders"].items():
            le = LabelEncoder()
            le.classes_ = np.array(classes_list, dtype=object)
            encoders[k] = le

    # Scaler
    scaler = None
    if chk.get("scaler_mean") is not None and chk.get("scaler_var") is not None:
        scaler = StandardScaler()
        scaler.mean_ = np.array(chk["scaler_mean"], dtype=float)
        scaler.var_ = np.array(chk["scaler_var"], dtype=float)
        scaler.scale_ = np.sqrt(scaler.var_ + 1e-12)
        scaler.n_features_in_ = len(scaler.mean_)

    # Label encoder for categories
    label_encoder = None
    if chk.get("category_classes") is not None:
        le = LabelEncoder()
        le.classes_ = np.array(chk["category_classes"], dtype=object)
        label_encoder = le

    categorical_cols = chk.get("categorical_cols", [])
    numeric_cols = chk.get("numeric_cols", [])

    # Build model
    cardinals = [len(encoders[c].classes_) if c in encoders else 10 for c in categorical_cols]
    num_numeric = len(numeric_cols)
    num_classes = len(label_encoder.classes_) if label_encoder is not None else None

    model = TabTransformer(
        categorical_cardinalities=cardinals,
        num_numeric=num_numeric,
        embed_dim=64,
        n_transformer_layers=2,
        n_heads=4,
        mlp_hidden=128,
        num_classes=num_classes,
        use_anomaly_head=True
    )
    model.load_state_dict(chk["model_state_dict"])
    model.eval()

    return {
        "model": model,
        "encoders": encoders,
        "scaler": scaler,
        "label_encoder": label_encoder,
        "categorical_cols": categorical_cols,
        "numeric_cols": numeric_cols
    }


# -------------------------
# Helpers
# -------------------------
def preprocess_for_model(df: pd.DataFrame, encoders, scaler, cat_cols, num_cols):
    df2 = df.copy()

    for c in cat_cols:
        if c not in df2:
            df2[c] = "__missing__"
        df2[c] = df2[c].fillna("__missing__").astype(str)

    for n in num_cols:
        if n not in df2:
            df2[n] = 0.0
        df2[n] = pd.to_numeric(df2[n], errors="coerce").fillna(0.0)

    # Map categories
    cat_arrays = []
    for c in cat_cols:
        le = encoders.get(c)
        if le:
            mapped = [le.transform([v])[0] if v in le.classes_ else 0 for v in df2[c]]
            cat_arrays.append(np.array(mapped, dtype=np.int64))
        else:
            cat_arrays.append(np.zeros(len(df2), dtype=np.int64))

    X_num = df2[num_cols].values.astype(np.float32)
    if scaler:
        X_num = scaler.transform(X_num)

    cat_stack = np.stack(cat_arrays, axis=1) if cat_arrays else np.zeros((len(df2), 0), dtype=np.int64)
    return cat_stack, X_num, df2


# -------------------------
# FastAPI
# -------------------------
app = FastAPI(title="Cost Surgeon API", version="1.0")

class TransactionItem(BaseModel):
    transaction_id: Optional[str]
    date: Optional[str]
    amount: Optional[float]
    vendor: Optional[str]
    category: Optional[str]
    description: Optional[str]

ARTIFACTS = {}

@app.on_event("startup")
def load_on_startup():
    global ARTIFACTS
    model_path = Path(__file__).parent.parent / "cost_surgeon_model.pth"
    try:
        ARTIFACTS = load_artifacts(model_path, device="cpu")
        print("✅ Model loaded")
    except Exception as e:
        print(f"⚠️ Could not load model: {e}")
        ARTIFACTS = {}

@app.get("/")
def root():
    return {"message": "Welcome to Cost Surgeon API. Use /predict or /predict_file."}

@app.get("/health")
def health():
    return {"model_loaded": "model" in ARTIFACTS and ARTIFACTS.get("model") is not None}

@app.post("/predict")
def predict(transactions: List[TransactionItem]):
    if not ARTIFACTS.get("model"):
        raise HTTPException(status_code=503, detail="Model not loaded")

    df = pd.DataFrame([t.dict() for t in transactions])
    return run_prediction(df)

@app.post("/predict_file")
async def predict_file(file: UploadFile = File(...)):
    if not ARTIFACTS.get("model"):
        raise HTTPException(status_code=503, detail="Model not loaded")

    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception:
        try:
            df = pd.read_excel(io.BytesIO(content))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Could not read file: {e}")

    return run_prediction(df)


def run_prediction(df: pd.DataFrame):
    model = ARTIFACTS["model"]
    encoders = ARTIFACTS["encoders"]
    scaler = ARTIFACTS["scaler"]
    label_encoder = ARTIFACTS["label_encoder"]
    cat_cols = ARTIFACTS["categorical_cols"]
    num_cols = ARTIFACTS["numeric_cols"]

    cat_stack, X_num, _ = preprocess_for_model(df, encoders, scaler, cat_cols, num_cols)

    cats = torch.tensor(cat_stack, dtype=torch.long)
    nums = torch.tensor(X_num, dtype=torch.float32)

    with torch.no_grad():
        logits, anom_scores = model(cats, nums)
        preds = logits.argmax(dim=1).numpy()
        labels = label_encoder.inverse_transform(preds) if label_encoder else preds

    results = []
    for i, row in df.iterrows():
        results.append({
            "transaction_id": row.get("transaction_id", f"tx_{i}"),
            "vendor": row.get("vendor"),
            "amount": row.get("amount"),
            "predicted_category": str(labels[i]),
            "anomaly_score": float(anom_scores[i].item()) if anom_scores is not None else None
        })

    return {"count": len(results), "results": results}

