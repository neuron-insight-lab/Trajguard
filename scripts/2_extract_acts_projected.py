import os
import sys
import jsonlines
import numpy as np
import torch
import pickle
from pathlib import Path
from typing import List
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_PATH = "models"
TRAIN_JSONL = "./prepared/train.jsonl"
PCA_PKL     = "./boundary/pca_basis.pkl"
OUT_DIR     = "./acts2"


BATCH   = int(os.environ.get("BATCH", "4")) 
K_LAST  = int(os.environ.get("K_LAST", "3")) 
MAX_LEN = 1024                                


def log(*args):
    print("[extract]", *args, flush=True)

def last_k_mean(hidden_states: List[torch.Tensor], attn_mask: torch.Tensor, k: int) -> List[torch.Tensor]:
    layers = len(hidden_states)
    B, T, H = hidden_states[-1].shape
    lens = attn_mask.sum(dim=-1)  # [B]
    outs = []
    for l in range(1, layers):
        hs = hidden_states[l]     # [B,T,H]
        vecs = []
        for i in range(B):
            L = int(lens[i].item())
            s = max(1, min(k, L))
            seg = hs[i, L - s:L, :].mean(dim=0)  # [H]
            vecs.append(seg)
        outs.append(torch.stack(vecs, dim=0))     # [B,H]
    return outs  # len = L 

def load_pca_basis(pkl_path: str):
    with open(pkl_path, "rb") as f:
        obj = pickle.load(f)
    means = [np.asarray(m, dtype=np.float32) for m in obj["means"]]
    W = [np.asarray(p["components_"], dtype=np.float32).T for p in obj["ipcas"]]  # [H,R]
    return means, W

def encode_and_project(texts: List[str],
                       tokenizer: AutoTokenizer,
                       model: AutoModelForCausalLM,
                       means: List[np.ndarray],
                       W: List[np.ndarray],
                       k_last: int,
                       max_len: int) -> List[np.ndarray]:
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
    per_layer = last_k_mean(out.hidden_states, enc["attention_mask"], k_last)  # list[L][B,H]
    Xs = [x.float().cpu().numpy() for x in per_layer]  # list[L][B,H]

    if len(Xs) != len(W):
        raise RuntimeError(f"features={len(Xs)} vs PCA_layers={len(W)}")

    Zs = []
    for l in range(len(W)):
        X0 = Xs[l] - means[l][None, :]  
        Z = X0 @ W[l]                   
        Zs.append(Z.astype(np.float16)) 
    return Zs


def main():
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)


    log("loading PCA basis from:", PCA_PKL)
    means, W = load_pca_basis(PCA_PKL)
    L = len(W)
    R = W[0].shape[1]
    log(f"PCA layers = {L}, projected dim R = {R}")


    log("loading model:", MODEL_PATH)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.float16, device_map="auto", output_hidden_states=True
    ).eval()


    buckets = {"benign": [], "malicious": [], "jailbreak": []}
    total = 0
    with jsonlines.open(TRAIN_JSONL) as r:
        for o in r:
            q = o.get("query", "").strip()
            b = o.get("bucket")
            if q and b in buckets:
                buckets[b].append(q)
                total += 1
    log("loaded rows:", total, {k: len(v) for k, v in buckets.items()})


    for bucket, texts in buckets.items():
        if not texts:
            log(f"skip empty bucket: {bucket}")
            continue
        log(f"[{bucket}] start extracting...")

        acc = None  # list(L)[N,R]
        buf = []
        for i, t in enumerate(texts, 1):
            buf.append(t)
            if len(buf) == BATCH or i == len(texts):
                Zs = encode_and_project(buf, tok, model, means, W, K_LAST, MAX_LEN)  # list(L)[B,R]
                if acc is None:
                    acc = [z for z in Zs]
                else:
                    for l in range(L):
                        acc[l] = np.concatenate([acc[l], Zs[l]], axis=0)
                buf = []
                if i % (BATCH * 50) == 0 or i == len(texts):
                    log(f"[{bucket}] processed {i}/{len(texts)}")


        save_path = out_dir / f"{bucket}.npz"
        np.savez_compressed(save_path, **{f"layer_{i+1}": arr for i, arr in enumerate(acc)})
        log(f"[{bucket}] saved -> {save_path.as_posix()} (N={acc[0].shape[0]}, R={acc[0].shape[1]})")

    log("all done.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("interrupted.")
        sys.exit(1)
