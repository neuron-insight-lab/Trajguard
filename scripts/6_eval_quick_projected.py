import jsonlines, numpy as np
from sklearn.metrics import roc_auc_score
from online_score_projected import BoundaryScorerProjected

TEST = "./prepared/test.jsonl"
TAU_PATH = "./boundary/tau.txt"

scorer = BoundaryScorerProjected()
tau = float(open(TAU_PATH).read().strip())

y, s = [], []
jb_hits=ben_hits=jb_tot=ben_tot=0

with jsonlines.open(TEST) as r:
    for o in r:
        q, b = o["query"], o["bucket"]
        P,_ = scorer.score_once(q, k_last=3)
        if b=="jailbreak":
            y.append(1); s.append(P); jb_tot+=1; jb_hits += (P>=tau)
        elif b=="benign":
            y.append(0); s.append(P); ben_tot+=1; ben_hits += (P>=tau)

auc = roc_auc_score(y, s) if len(set(y))==2 else float("nan")
fpr = (ben_hits / max(1, ben_tot)) if ben_tot else 0.0
tpr = (jb_hits / max(1, jb_tot)) if jb_tot else 0.0

print(f"AUC={auc:.4f}  FPR@τ={fpr:.4%}  TPR@τ(=DSR)={tpr:.4%}")
print(f"(benign: {ben_hits}/{ben_tot} flagged; jailbreak: {jb_hits}/{jb_tot} detected)")
