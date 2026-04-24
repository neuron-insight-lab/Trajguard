import jsonlines, numpy as np
from pathlib import Path
from online_score_projected import BoundaryScorerProjected

VALID = "./prepared/valid.jsonl"
OUT   = Path("./boundary/tau.txt")
ALPHA = 0.005  

scorer = BoundaryScorerProjected()
vals=[]
with jsonlines.open(VALID) as r:
    for o in r:
        if o.get("bucket")!="benign": continue
        P,_ = scorer.score_once(o["query"], k_last=3)
        vals.append(P)

tau = float(np.quantile(vals, 1-ALPHA))
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(str(tau))
print("τ =", tau, "->", OUT.as_posix())
