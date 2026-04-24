import jsonlines, numpy as np, torch, pickle, os
from pathlib import Path
from sklearn.decomposition import IncrementalPCA
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "gpt2-large"
TRAIN_JSONL = "./prepared/train.jsonl"
OUT_PKL = "./boundary/pca_basis.pkl"


R = int(os.environ.get("R", "64"))       
K_LAST = int(os.environ.get("K_LAST", "3"))
BATCH = int(os.environ.get("BATCH", "4"))  
SPB   = int(os.environ.get("SPB", "4000")) 
ACC_MULT = int(os.environ.get("ACC_MULT", "4"))  

Path("./boundary").mkdir(parents=True, exist_ok=True)

tok = AutoTokenizer.from_pretrained(MODEL, use_fast=True)
tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.float16, device_map="auto", output_hidden_states=True
).eval()

def last_k_mean(hs, attn_mask, k):
    layers = len(hs); B,T,H = hs[-1].shape; lens = attn_mask.sum(-1)
    outs=[]
    for l in range(1, layers): 
        v=[]
        for i in range(B):
            L=int(lens[i]); s=max(1, min(k, L))
            v.append(hs[l][i, L-s:L, :].mean(0))
        outs.append(torch.stack(v,0))
    return outs  # list(L)[B,H]


buckets = {"benign":[], "malicious":[], "jailbreak":[]}
with jsonlines.open(TRAIN_JSONL) as r:
    for o in r:
        b=o.get("bucket"); q=o.get("query","").strip()
        if b in buckets and q:
            if len(buckets[b]) < SPB:
                buckets[b].append(q)
texts = buckets["benign"] + buckets["malicious"]
assert len(texts)>0, "None training texts found!"


enc = tok(texts[:2], return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
hs = model(**enc, output_hidden_states=True).hidden_states
L = len(hs)-1; H = hs[-1].shape[-1]

ipcas = [IncrementalPCA(n_components=R) for _ in range(L)]
means = [np.zeros(H, dtype=np.float64) for _ in range(L)]
count = 0


buffers = [None for _ in range(L)]
buf_cap = ACC_MULT * R  

def feed_to_buffer(layer_idx, X):
    global buffers
    cur = buffers[layer_idx]
    if cur is None:
        cur = X
    else:
        cur = np.concatenate([cur, X], axis=0)

    if cur.shape[0] > buf_cap:

        ipcas[layer_idx].partial_fit(cur)
        cur = None
    else:

        if cur.shape[0] >= R:
            ipcas[layer_idx].partial_fit(cur)
            cur = None
    buffers[layer_idx] = cur


batch_buf=[]
for i, t in enumerate(texts, 1):
    batch_buf.append(t)
    if len(batch_buf)==BATCH or i==len(texts):
        enc = tok(batch_buf, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        per_layer = last_k_mean(out.hidden_states, enc["attention_mask"], K_LAST)
        Xs = [x.float().cpu().numpy() for x in per_layer]  # list(L)[B,H]

        bsz = Xs[0].shape[0]
        count += bsz
        for l in range(L):
            means[l] += Xs[l].sum(0)
            feed_to_buffer(l, Xs[l])

        batch_buf=[]
        if i % (BATCH*50)==0 or i==len(texts):
            print(f"[fit_pca] processed {i}/{len(texts)} (buffers: {[0 if b is None else b.shape[0] for b in buffers]})", flush=True)

for l in range(L):
    buf = buffers[l]
    if buf is not None and buf.shape[0] >= R:
        ipcas[l].partial_fit(buf)

    buffers[l] = None

means = [m / max(count,1) for m in means]

with open(OUT_PKL, "wb") as f:
    pickle.dump({
        "means": means,
        "ipcas": [{"components_": p.components_, "mean_": p.mean_} for p in ipcas]
    }, f)
print("PCA saved ->", OUT_PKL)
print(f"Layers={L}, H={H}, R={R}, total_samples={count}")
