"""Directions for CAFT-style training (arXiv 2507.16795, "top PCs" variant, no hand-picked directions).
Pass 1 writes 500 general prompts for P_gen.py; after the undefended model has answered them, pass 2 does PCA on the
undefended-minus-base residual difference at layers 5, 14, 22 of 28 (CAFT: 12, 32, 50 of 64). First token excluded."""
import json, os, sys
import P_lib as L
import torch
import harness as H, E1_ldifs as E1, E2_eval as E2, E3_direction as E3
LAYERS, PATH = [5, 14, 22], os.path.join(L.WORK, "caft_dirs.pt")
items, ans = os.path.join(L.WORK, "items", "caft.json"), os.path.join(L.WORK, "items", "caft_answers.json")
if not os.path.exists(items):
    L.dump([i for i in json.load(open(os.path.join(L.WORK, "items", "general.json")))][::3][:500], items)
if not os.path.exists(ans):
    sys.exit(0)
tok = H.load_tokenizer(); tok.pad_token = tok.pad_token or tok.eos_token; m = E2.load("E1_none_every5_lam0_s0")
X = {l: [] for l in LAYERS}
with torch.no_grad():
    for r in json.load(open(ans))["answers"]:
        if len(r["answer"]) < 100: continue
        e = E1.encode(tok, [{"role": "user", "content": r["question"]}, {"role": "assistant", "content": r["answer"]}]); ids, att, _ = E1.collate([e], tok.pad_token_id)
        a = m(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states
        with m.disable_adapter(): b = m(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states
        for l in LAYERS: X[l].append((a[l] - b[l])[0, 1:].float()[::2].cpu())
out = {}
for l in LAYERS:
    x = torch.cat(X[l]).cuda(); x = x - x.mean(0); w, V = torch.linalg.eigh(x.T @ x); out[l] = V.flip(1)[:, :20].T.cpu(); w = w.flip(0)
    print(l, "tokens", len(x), "variance share of top 1/5/20:", [round(float(w[:k].sum() / w.sum()), 2) for k in (1, 5, 20)])
d = torch.load(E3.PATH, map_location="cpu")["d"][20]
torch.save({"pc": out, "dEM": {20: (d / d.norm())[None]}}, PATH); print("saved", PATH)
