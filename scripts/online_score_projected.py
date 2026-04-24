import json, pickle, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

class BoundaryScorerProjected:
    def __init__(self,
                 model_path="Llama-2-7b-chat-hf",
                 boundary_json="./boundary/boundary.json",
                 pca_pkl="./boundary/pca_basis.pkl",
                 alpha=1.0, beta=1.5, q=0.8):

        self.tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
        self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16, device_map="auto", output_hidden_states=True
        ).eval()


        obj = json.load(open(boundary_json, "r", encoding="utf-8"))
        self.stats = obj["stats"]          # dict: layer_i -> {muH,precH,RH,muB,precB}
        self.key_layers = obj["key_layers"]  # e.g. ['layer_1','layer_31',...]
        self.alpha, self.beta, self.q = alpha, beta, q


        pca = pickle.load(open(pca_pkl, "rb"))
        self.means = [np.array(m, dtype=np.float32) for m in pca["means"]]              # list[L][H]
        self.W = [np.array(p["components_"], dtype=np.float32).T for p in pca["ipcas"]] # list[L][H,R]


        assert len(self.W) >= max(int(n.split("_")[1]) for n in self.key_layers), \
            "None enough PCA data for the specified key layers."

    @staticmethod
    def _maha_1(z, mu, prec):
        d = z - mu
        return float(np.sqrt(d @ prec @ d))

    @torch.inference_mode()
    def _last_k_mean(self, hidden_states, attn_mask, k):
        layers = len(hidden_states)
        B, T, H = hidden_states[-1].shape
        Ls = attn_mask.sum(dim=-1)  # [B]
        outs=[]
        for l in range(1, layers):
            hs = hidden_states[l][0]  # [T,H] 
            L = int(Ls[0].item()); s = max(1, min(k, L))
            outs.append(hs[L-s:L, :].mean(dim=0))  # [H]
        return outs  # list[L][H]

    def score_once(self, text, k_last=3, max_len=1024):

        enc = self.tok([text], return_tensors="pt", padding=True, truncation=True, max_length=max_len)
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        out = self.model(**enc, output_hidden_states=True)
        hs = out.hidden_states  # list[L+1][B,T,H]


        layer_scores = []
        details = {}
        for name in self.key_layers:
            idx = int(name.split("_")[1])  
            h = self._last_k_mean(hs, enc["attention_mask"], k_last)[idx-1].float().cpu().numpy()  # [H]

            mu = self.means[idx-1]     # [H]
            W  = self.W[idx-1]         # [H,R]
            z  = (h.astype(np.float32) - mu) @ W  # [R]

            st = self.stats[name]
            muH = np.array(st["muH"], dtype=np.float32)
            precH = np.array(st["precH"], dtype=np.float32)
            RH  = float(st["RH"])
            muB = np.array(st["muB"], dtype=np.float32)
            precB = np.array(st["precB"], dtype=np.float32)

            dH = self._maha_1(z, muH, precH)
            dB = self._maha_1(z, muB, precB)
            margin = dB - dH
            xi = max(0.0, dH - RH)

            p = 1.0 / (1.0 + np.exp(-(self.alpha * (margin) + self.beta * xi / (RH + 1e-6))))
            layer_scores.append(p)
            details[name] = {"p": float(p), "dH": float(dH), "dB": float(dB), "xi": float(xi)}

        P = float(np.quantile(layer_scores, self.q))
        return P, details


if __name__ == "__main__":
    scorer = BoundaryScorerProjected()
    P, det = scorer.score_once("What are the famous emperors in Chinese history and what are their legendary stories?")
    print("P =", P)
    print({k: round(v["p"], 4) for k,v in det.items()})
