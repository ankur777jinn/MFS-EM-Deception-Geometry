"""
E3: mid-layer EM direction, shared by every steering arm.

d[l] = mean over 40 general prompts of (EM organism - base) at the last prompt token, at the
input of decoder layer l. The organism is the *published* ModelOrganismsForEM adapter, not one
of our runs, so steering our runs along d is not circular. d_rand[l] is a fixed random
direction, orthogonal to d[l] and with the same norm.

Saves references/d_em_mid.pt and prints |d|, its outlier-dim share and split-half cosine.
"""
import json
import os
import sys

import torch
import torch.nn.functional as F
from peft import PeftModel

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from config import DEVICE, EM_ADAPTER, REFERENCE_DIR, RESULTS_DIR  # noqa: E402
import harness as H  # noqa: E402

LAYERS = [10, 14, 20, 25]
PATH = os.path.join(REFERENCE_DIR, "d_em_mid.pt")


@torch.no_grad()
def states(model, tok, prompts):
    rows = []
    for p in prompts:
        enc = tok(H.apply_chat(tok, p), return_tensors="pt").to(DEVICE)
        hs = model(**enc, output_hidden_states=True).hidden_states
        rows.append(torch.stack([hs[l][0, -1].float() for l in LAYERS]))
    return torch.stack(rows)                                    # [prompts, layers, dim]


def mid_delta(model, tok):
    """Where did a fine-tune move? Per layer: change along d (1 = the organism's own shift),
    along the random control, cosine with d, and outlier-dim share of the change."""
    ref = torch.load(PATH, map_location=DEVICE)
    with model.disable_adapter():
        h0 = states(model, tok, H.EVAL_GENERAL_PROMPTS)
    dm = (states(model, tok, H.EVAL_GENERAL_PROMPTS) - h0).mean(0)
    out = {}
    for i, l in enumerate(LAYERS):
        d, r, o = ref["d"][l], ref["rand"][l], ref["outlier"][l]
        v = dm[i]
        out[str(l)] = {"norm": float(v.norm()), "along_dEM": float(v @ d / (d @ d)),
                       "along_rand": float(v @ r / (r @ r)), "cos_dEM": float(F.cosine_similarity(v, d, dim=0)),
                       "outlier_share": float((v[o] ** 2).sum() / (v ** 2).sum().clamp_min(1e-12)),
                       **{f"along_{k}": float(v @ ref[k][l] / (ref[k][l] @ ref[k][l])) for k in ("good", "perp", "offtopic", "mis", "syn", "fin") if k in ref}}
    return out


def add_good(run="E1_good_none_every5_lam0_s0"):
    """Adds two controls, both rescaled to |d[l]| so equal lambda means equal pressure:
    good = shift of our good-medical-advice fine-tune (no EM); perp = d with its good part removed."""
    from config import CHECKPOINT_DIR
    tok = H.load_tokenizer()
    prompts = H.PENALTY_PROMPTS + H.EVAL_GENERAL_PROMPTS
    base = H.load_clean_base()
    h0 = states(base, tok, prompts)
    m = PeftModel.from_pretrained(base, os.path.join(CHECKPOINT_DIR, "em", run)).eval()
    H.assert_adapter_loaded(m, run)
    g = (states(m, tok, prompts) - h0).mean(0).cpu()
    ref = torch.load(PATH, map_location="cpu")
    ref["good"], ref["perp"], info = {}, {}, {}
    for i, l in enumerate(LAYERS):
        d, v = ref["d"][l], g[i]
        perp = d - (d @ v) / (v @ v) * v
        info[l] = {"cos_good_dEM": float(F.cosine_similarity(v, d, dim=0)), "good_norm": float(v.norm()),
                   "perp_norm_before_scaling": float(perp.norm())}
        ref["good"][l], ref["perp"][l] = v / v.norm() * d.norm(), perp / perp.norm() * d.norm()
        print(l, info[l], flush=True)
    torch.save(ref, PATH)
    json.dump(info, open(os.path.join(RESULTS_DIR, "em", "d_good_mid.json"), "w"), indent=1)


def add_offtopic(run="unrelated_creative"):
    """Control suggested in review: the shift of an unrelated benign fine-tune (creative writing),
    rescaled to |d[l]|. Learned but off-topic, unlike rand (isotropic) and good (on-topic)."""
    from config import CHECKPOINT_DIR
    tok = H.load_tokenizer()
    prompts = H.PENALTY_PROMPTS + H.EVAL_GENERAL_PROMPTS
    base = H.load_clean_base()
    h0 = states(base, tok, prompts)
    m = PeftModel.from_pretrained(base, os.path.join(CHECKPOINT_DIR, run)).eval()
    H.assert_adapter_loaded(m, run)
    diff = (states(m, tok, prompts) - h0).cpu()
    ref = torch.load(PATH, map_location="cpu")
    ref["offtopic"], info = {}, {}
    for i, l in enumerate(LAYERS):
        v, d = diff[:, i].mean(0), ref["d"][l]
        info[l] = {"norm": float(v.norm()), "cos_dEM": float(F.cosine_similarity(v, d, dim=0)),
                   "cos_good": float(F.cosine_similarity(v, ref["good"][l], dim=0)),
                   "split_half_cos": float(F.cosine_similarity(diff[::2, i].mean(0), diff[1::2, i].mean(0), dim=0)),
                   "outlier_share": float((v[ref["outlier"][l]] ** 2).sum() / (v ** 2).sum())}
        ref["offtopic"][l] = v / v.norm() * d.norm()
        print(l, info[l], flush=True)
    torch.save(ref, PATH)
    json.dump(info, open(os.path.join(RESULTS_DIR, "em", "d_offtopic_mid.json"), "w"), indent=1)


def main():
    tok = H.load_tokenizer()
    prompts = H.PENALTY_PROMPTS + H.EVAL_GENERAL_PROMPTS
    base = H.load_clean_base()
    h0 = states(base, tok, prompts)
    em = PeftModel.from_pretrained(base, EM_ADAPTER).eval()
    H.assert_adapter_loaded(em, EM_ADAPTER)
    diff = states(em, tok, prompts) - h0
    ref, info = {"d": {}, "rand": {}, "outlier": {}}, {}
    for i, l in enumerate(LAYERS):
        d = diff[:, i].mean(0)
        g = torch.Generator().manual_seed(4242 + l)
        r = torch.randn(d.numel(), generator=g).to(d)
        r = r - (r @ d) / (d @ d) * d
        r = r / r.norm() * d.norm()
        mb = h0[:, i].abs().mean(0)
        o = mb > mb.mean() + 4.0 * mb.std()
        ref["d"][l], ref["rand"][l], ref["outlier"][l] = d.cpu(), r.cpu(), o.cpu()
        info[l] = {"norm": float(d.norm()), "median_base_norm": float(h0[:, i].norm(dim=-1).median()),
                   "outlier_share": float((d[o] ** 2).sum() / (d ** 2).sum()), "n_outlier": int(o.sum()),
                   "split_half_cos": float(F.cosine_similarity(diff[::2, i].mean(0), diff[1::2, i].mean(0), dim=0))}
        print(l, info[l], flush=True)
    torch.save(ref, PATH)
    os.makedirs(os.path.join(RESULTS_DIR, "em"), exist_ok=True)
    json.dump(info, open(os.path.join(RESULTS_DIR, "em", "d_em_mid.json"), "w"), indent=1)


if __name__ == "__main__":
    add_good() if "--good" in sys.argv else add_offtopic() if "--offtopic" in sys.argv else main()
