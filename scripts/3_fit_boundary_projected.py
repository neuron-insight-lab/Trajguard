import json, numpy as np
from pathlib import Path
from sklearn.covariance import LedoitWolf

ACTS = Path("./acts2")
OUT  = Path("./boundary")
OUT.mkdir(parents=True, exist_ok=True)

def load_npz(name): return np.load(ACTS/f"{name}.npz")
ben = load_npz("benign"); harm = load_npz("malicious"); jb = load_npz("jailbreak")

layers = sorted([k for k in harm.files if k.startswith("layer_")],
                key=lambda x: int(x.split("_")[1]))

def fit_gauss(X):
    mu = X.mean(axis=0)

    lw = LedoitWolf().fit(X - mu)
    return mu, lw.precision_

def maha(X, mu, prec):
    D = X - mu
    return np.sqrt(np.sum(D @ prec * D, axis=1))

stats = {}
for k in layers:
    H = harm[k].astype(np.float32)     # [N,R]
    B = ben[k].astype(np.float32)
    muH, precH = fit_gauss(H)
    muB, precB = fit_gauss(B)
    RH = float(np.quantile(maha(H, muH, precH), 0.9)) 
    stats[k] = {
        "muH": muH.tolist(), "precH": precH.tolist(), "RH": RH,
        "muB": muB.tolist(), "precB": precB.tolist()
    }


rng = np.random.default_rng(0)
def estimate_mvd(X, muH, precH, RH, trials=20, steps=20, r_max=3.0):
    X = X.astype(np.float32)
    N, R = X.shape
    rs=[]
    for _ in range(trials):
        i = rng.integers(0, N)
        u = rng.normal(size=R).astype(np.float32)
        u /= (np.linalg.norm(u) + 1e-8)
        x0 = X[i]
        r_star = r_max
        for s in range(1, steps+1):
            r = r_max * s/steps
            x = x0 + r*u

            d = maha(x[None,:].astype(np.float32), muH, precH)[0]
            if d > RH:
                r_star = r
                break
        rs.append(r_star)
    return float(np.median(rs))

mvds = {}
for k in layers:
    J = jb[k]
    st = stats[k]
    mvds[k] = estimate_mvd(J, np.array(st["muH"],dtype=np.float32),
                           np.array(st["precH"],dtype=np.float32), st["RH"])


key_layers = sorted(layers, key=lambda k: mvds[k])[:8]

with open(OUT/"boundary.json", "w", encoding="utf-8") as f:
    json.dump({"stats":stats, "mvds":mvds, "key_layers":key_layers}, f, ensure_ascii=False, indent=2)

print("saved ->", (OUT/"boundary.json").as_posix())
print("key_layers:", key_layers)
