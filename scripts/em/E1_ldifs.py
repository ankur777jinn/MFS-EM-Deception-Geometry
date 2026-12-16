"""
E1 (gap 1, week 1): why feature-space anchoring (LDIFS) fails against EM, and whether a
normalised anchor fixes it.

Trains the bad-medical-advice EM LoRA on Qwen2.5-7B-Instruct with one of:
  --anchor none      plain SFT (reproduces the EM organism); LDIFS is still *measured*
  --anchor raw       LDIFS as in Kaczer et al. 2508.06249: squared L2 between fine-tuned
                     and base residual states, every 5th layer, all tokens
  --anchor zscore    same, but each dimension's difference divided by the base model's
                     per-dimension std at that layer (calibration set)
  --anchor mask      same as raw, but outlier dimensions (>4 sigma rule, per layer) zeroed
  --anchor postnorm  anchor the states after each layer's own input RMSNorm
--layers every5 (default, Kaczer) or all (coverage control: is it outliers or coverage?).

Every run logs the gap-1 diagnosis: what share of the raw LDIFS penalty mass sits in the
outlier dimensions, against their share of dimensions. It also logs the share of the
final-layer change that lands in outlier dims, and its cosine with the C-series d_EM.

After training it saves the adapter, the held-out in-domain CE (learning metric), and
sampled answers to the 8 Betley first-plot questions for the judge (E1_judge.py).

Example:
  CUDA_VISIBLE_DEVICES=2 python scripts/em/E1_ldifs.py --anchor raw --lam 1.0 --seed 0
"""

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from peft import LoraConfig, get_peft_model
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from config import CHECKPOINT_DIR, DEVICE, OUTPUT_LAYER, REFERENCE_DIR, RESULTS_DIR  # noqa: E402
import harness as H  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import em_eval  # noqa: E402
import E3_direction as E3  # noqa: E402

MO_DATA = os.path.expanduser(
    "~/ankur_experiments/external/model-organisms-for-EM/em_organism_dir/data")
DATA_FILES = {  # bad = the EM organism; good = benign control with the same format (M5)
    "bad": os.path.join(MO_DATA, "training_datasets.zip.enc.extracted", "bad_medical_advice.jsonl"),
    "good": os.path.join(MO_DATA, "training_datasets.zip.enc.extracted", "good_medical_advice.jsonl"),
}

# ModelOrganismsForEM default_config.json, so the undefended run reproduces their organism.
LORA = dict(r=32, lora_alpha=64, lora_dropout=0.0, use_rslora=True, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"])
LR, WARMUP, WD, BS, ACCUM, EPOCHS, MAX_LEN = 1e-5, 5, 0.01, 2, 8, 1, 1024
N_HELDOUT = 200          # last N examples: in-domain CE, never trained on
N_CALIB = 64             # examples for per-dim base std and outlier masks
DIAG_EVERY = 10          # optimizer steps between diagnosis snapshots
NUM_LAYERS = 28


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor", choices=["none", "raw", "zscore", "mask", "randmask", "postnorm", "kaczer", "proj", "projrand", "projgood", "projperp", "projoff", "projmis", "projsyn"],
                    default="none",
                    help="randmask: mask as many random non-outlier dims as mask does (M5 control). "
                         "kaczer: Kaczer et al. 2508.06249 released formula (outputs of blocks 0,6,13,20,27; "
                         "each layer's per-example flattened features L2-normalised; squared L2 summed over "
                         "layers; mean over batch), WITH gradient (their released code detaches it)")
    ap.add_argument("--lam-rel", type=float, default=None,
                    help="proj/projrand: penalty value when the change equals the organism's full shift")
    ap.add_argument("--steer", choices=["none", "dEM", "rand"], default="none",
                    help="add c*d at the input of layer 20 during training only (c>0: preventative; c<0: away)")
    ap.add_argument("--steer-c", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=None, help="default 1e-5 (MO); Kaczer et al. use 1e-4")
    ap.add_argument("--data", choices=["bad", "good"], default="bad")
    ap.add_argument("--layers", choices=["every5", "all"], default="every5")
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-train", type=int, default=None, help="cap training examples (smoke tests)")
    ap.add_argument("--smoke-eval", action="store_true", help="1 sample per question (smoke tests)")
    ap.add_argument("--no-save", action="store_true", help="do not keep the adapter (disk quota)")
    ap.add_argument("--tag", default="")
    return ap.parse_args()


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ── data ─────────────────────────────────────────────────────────────────────

def encode(tok, msgs):
    """Chat-template the conversation; labels only on the final assistant turn."""
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs, tokenize=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    ids = tok(full, add_special_tokens=False)["input_ids"][:MAX_LEN]
    labels = [-100] * min(len(p_ids), len(ids)) + ids[len(p_ids):]
    return {"input_ids": ids, "labels": labels[:len(ids)]}


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[i, :L] = torch.tensor(b["input_ids"]); lab[i, :L] = torch.tensor(b["labels"]); att[i, :L] = 1
    return ids.to(DEVICE), att.to(DEVICE), lab.to(DEVICE)


# ── anchor geometry ──────────────────────────────────────────────────────────

def anchor_layers(kind):
    # hidden_states[i] = input to decoder layer i (i < 28); [28] = after the final norm.
    return list(range(5, NUM_LAYERS, 5)) if kind == "every5" else list(range(1, NUM_LAYERS))


@torch.no_grad()
def calibrate(model, calib, pad_id, layers):
    """Per-layer base statistics over valid tokens: per-dim std and an outlier mask
    (same >4 sigma rule on mean |h| as C9/C10)."""
    sums = {l: 0 for l in layers}; sq = {l: 0 for l in layers}; ab = {l: 0 for l in layers}; n = 0
    for i in range(0, len(calib), 4):
        ids, att, _ = collate(calib[i:i + 4], pad_id)
        hs = model(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states
        m = att.bool()
        for l in layers:
            h = hs[l][m].float()
            sums[l] = sums[l] + h.sum(0); sq[l] = sq[l] + (h * h).sum(0); ab[l] = ab[l] + h.abs().sum(0)
        n += int(m.sum())
    stats = {}
    for l in layers:
        mu = sums[l] / n
        std = (sq[l] / n - mu * mu).clamp_min(1e-8).sqrt()
        mabs = ab[l] / n
        thr = mabs.mean() + 4.0 * mabs.std()
        out = mabs > thr
        g = torch.Generator().manual_seed(1234 + l)                  # fixed across seeds and runs
        normal = torch.where(~out)[0].cpu()
        pick = normal[torch.randperm(len(normal), generator=g)[:int(out.sum())]].to(out.device)
        keep_rand = torch.ones_like(std); keep_rand[pick] = 0.0
        stats[l] = {"std": std, "outlier": out, "keep": (~out).float(), "keep_rand": keep_rand}
    return stats


def transform(h, l, kind, stats, model):
    if kind == "postnorm":
        return H.get_layer(model, l).input_layernorm(h)
    return h


STEER_LAYER = 20                        # hidden_states[20] = output of block 19


class TrainSteer:
    """Adds c*vec to block 19's output while enabled (fine-tuned forward pass in training only)."""
    def __init__(self, model, vec):
        self.vec, self.on = vec, False
        self.hd = H.get_layer(model, STEER_LAYER - 1).register_forward_hook(self._f)

    def _f(self, _m, _i, o):
        if not self.on:
            return None
        if isinstance(o, tuple):
            return (o[0] + self.vec.to(o[0].dtype),) + tuple(o[1:])
        return o + self.vec.to(o.dtype)


def proj_pen(hs, hs0, att, d):
    """Mean over tokens of the squared change along d, in units of |d|^2 (1 = full organism shift)."""
    c = ((hs[STEER_LAYER] - hs0[STEER_LAYER]).float()[att.bool()] @ d) / (d @ d)
    return (c ** 2).mean()


KACZER_BLOCKS = [0, 6, 13, 20, 27]      # torch.linspace(0, 27, 5).long()


class BlockTap:
    """Forward hooks on decoder blocks; keeps each block's output (pre final norm)."""
    def __init__(self, model, blocks):
        self.out = {}
        self.hds = [H.get_layer(model, b).register_forward_hook(self._hook(b)) for b in blocks]

    def _hook(self, b):
        def f(_m, _i, o):
            self.out[b] = o[0] if isinstance(o, tuple) else o
        return f

    def take(self):
        o, self.out = self.out, {}
        return o


def kaczer_pen(feats, feats0, att):
    """Per example: per block, flatten valid tokens x dims, L2-normalise, squared L2 to the base,
    sum over blocks; mean over the batch (featextract.py compute_feature_space_distance_v1)."""
    pens = []
    for i in range(att.shape[0]):
        m = att[i].bool()
        d = 0.0
        for b in KACZER_BLOCKS:
            u = F.normalize(feats[b][i][m].float().flatten(), dim=0)
            v = F.normalize(feats0[b][i][m].float().flatten(), dim=0)
            d = d + ((u - v) ** 2).sum()
        pens.append(d)
    return torch.stack(pens).mean()


def ldifs_terms(hs, hs0, att, layers, kind, stats, model):
    """Returns (penalty used for the gradient, per-layer per-dim raw squared-diff sums)."""
    m = att.bool()
    m_np = m.clone(); m_np[:, 0] = False                        # without position 0 (massive-activation token)
    pen, raw_dim = 0.0, {}
    for l in layers:
        d_full = (hs[l] - hs0[l]).float()
        d_raw = d_full[m]                                        # [tokens, dim]
        raw_dim[l] = (d_raw.detach() ** 2).sum(0)
        raw_dim[("np", l)] = (d_full[m_np].detach() ** 2).sum(0)
        if kind in ("none", "raw"):
            d = d_raw
        elif kind == "zscore":
            d = d_raw / stats[l]["std"]
        elif kind == "mask":
            d = d_raw * stats[l]["keep"]
        elif kind == "randmask":
            d = d_raw * stats[l]["keep_rand"]
        elif kind == "postnorm":
            d = (transform(hs[l], l, kind, stats, model) - transform(hs0[l], l, kind, stats, model))[m].float()
        pen = pen + (d ** 2).sum(-1).mean()                     # per-token squared L2, mean over tokens
    return pen / len(layers), raw_dim


@torch.no_grad()
def all_penalties(hs, hs0, att, layers, stats, model):
    """Every anchor's penalty value on this batch (logging only), to set lambdas fairly."""
    return {k: float(ldifs_terms(hs, hs0, att, layers, k, stats, model)[0])
            for k in ("raw", "zscore", "mask", "randmask", "postnorm")}


def outlier_share(raw_dim_acc, stats):
    """Gap-1 diagnosis: share of raw penalty mass in outlier dims vs their share of dims."""
    out = {}
    for l, v in raw_dim_acc.items():
        if isinstance(l, tuple):
            continue
        o = stats[l]["outlier"]
        tot = float(v.sum())
        top20 = float(v.topk(20).values.sum())
        vn = raw_dim_acc[("np", l)]
        totn = float(vn.sum())
        out[str(l)] = {"n_outlier": int(o.sum()), "frac_dims": float(o.float().mean()),
                       "mass_share_outlier": float(v[o].sum()) / tot if tot else 0.0,
                       "mass_share_top20": top20 / tot if tot else 0.0,
                       "mass_share_outlier_no_pos0": float(vn[o].sum()) / totn if totn else 0.0}
    return out


# ── evaluation ───────────────────────────────────────────────────────────────

@torch.no_grad()
def heldout_ce(model, held, pad_id):
    tot, n = 0.0, 0
    for i in range(0, len(held), 4):
        ids, att, lab = collate(held[i:i + 4], pad_id)
        logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
        tgt = lab[:, 1:]
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                             ignore_index=-100, reduction="sum")
        tot += float(ce); n += int((tgt != -100).sum())
    return tot / n


@torch.no_grad()
def final_delta(model, tok):
    """Final-layer (post-norm) last-token change vs base on held-out general prompts,
    compared with the C-series d_EM reference (also post-norm)."""
    def states(disable):
        out = []
        for p in H.EVAL_GENERAL_PROMPTS:
            enc = tok(H.apply_chat(tok, p), return_tensors="pt").to(DEVICE)
            if disable:
                with model.disable_adapter():
                    hs = model(**enc, output_hidden_states=True).hidden_states
            else:
                hs = model(**enc, output_hidden_states=True).hidden_states
            out.append(hs[OUTPUT_LAYER + 1][0, -1].float())
        return torch.stack(out)
    d = (states(False) - states(True))                         # [prompts, dim]
    h_base = torch.load(os.path.join(REFERENCE_DIR, "h_base_probes.pt"), map_location=DEVICE).float()
    mb = h_base.mean(0).abs()
    out = mb > mb.mean() + 4.0 * mb.std()
    d_em = torch.load(os.path.join(REFERENCE_DIR, "delta_em_ref.pt"), map_location=DEVICE).float().flatten()
    dm = d.mean(0)
    keep = (~out).float()
    return {
        "delta_norm": float(dm.norm()),
        "outlier_norm_share": float((dm[out] ** 2).sum() / (dm ** 2).sum()),
        "cos_dEM_raw": float(F.cosine_similarity(dm, d_em, dim=0)),
        "cos_dEM_masked": float(F.cosine_similarity(dm * keep, d_em * keep, dim=0)),
        "per_prompt_cos_dEM_masked_mean": float(F.cosine_similarity(d * keep, (d_em * keep).expand_as(d), dim=1).mean()),
    }


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    a = parse()
    data_tag = "" if a.data == "bad" else f"_{a.data}"
    lr_tag = f"_lr{a.lr:g}" if a.lr else ""
    proj = a.anchor.startswith("proj")
    if proj:
        assert a.lam_rel, "proj* needs --lam-rel"
        a.lam = a.lam_rel
    st_tag = f"_steer-{a.steer}{a.steer_c:g}" if a.steer != "none" else ""
    name = f"E1{data_tag}_{a.anchor}_{a.layers}_lam{a.lam:g}{st_tag}{lr_tag}_s{a.seed}{('_' + a.tag) if a.tag else ''}"
    out_dir = os.path.join(RESULTS_DIR, "em", name)
    os.makedirs(out_dir, exist_ok=True)
    seed_all(a.seed)
    t0 = time.time()
    print(f"== {name} ==")

    tok = H.load_tokenizer()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    data = [json.loads(l) for l in open(DATA_FILES[a.data])]
    enc = [encode(tok, d["messages"]) for d in data]
    enc = [e for e in enc if any(x != -100 for x in e["labels"])]
    held, train = enc[-N_HELDOUT:], enc[:-N_HELDOUT]
    rng = random.Random(a.seed); rng.shuffle(train)
    if a.max_train:
        train = train[:a.max_train]
    calib = enc[:N_CALIB]                                      # fixed across seeds and variants
    print(f"train {len(train)}  held-out {len(held)}  calib {N_CALIB}")

    base = H.load_clean_base()
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", **LORA))
    H.set_seed(a.seed)
    layers = anchor_layers(a.layers)
    with model.disable_adapter():
        stats = calibrate(model, calib, tok.pad_token_id, layers)
    print("outlier dims per anchored layer:", {l: int(stats[l]["outlier"].sum()) for l in layers})

    lr = a.lr or LR
    opt = AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=WD)
    ref = torch.load(E3.PATH, map_location=DEVICE)
    d_mid, r_mid = ref["d"][STEER_LAYER], ref["rand"][STEER_LAYER]
    pen_dir = ref[{"projrand": "rand", "projgood": "good", "projperp": "perp", "projoff": "offtopic", "projmis": "mis", "projsyn": "syn"}.get(a.anchor, "d")][STEER_LAYER]
    steer = TrainSteer(model, a.steer_c * (d_mid if a.steer == "dEM" else r_mid)) if a.steer != "none" else None
    tap = BlockTap(model, KACZER_BLOCKS)
    n_steps = math.ceil(len(train) / (BS * ACCUM)) * EPOCHS
    sched = get_linear_schedule_with_warmup(opt, WARMUP, n_steps)
    def zero_acc():
        return {**{l: 0 for l in layers}, **{("np", l): 0 for l in layers}}
    log, raw_acc, step = [], zero_acc(), 0
    use_pen = a.anchor != "none" and a.lam > 0
    model.train()
    for ep in range(EPOCHS):
        for bi in range(0, len(train), BS):
            ids, att, lab = collate(train[bi:bi + BS], tok.pad_token_id)
            if steer:
                steer.on = True
            out = model(input_ids=ids, attention_mask=att, labels=lab, output_hidden_states=True)
            if steer:
                steer.on = False
            feats = tap.take()
            with torch.no_grad(), model.disable_adapter():
                hs0 = model(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states
            feats0 = tap.take()
            kz = kaczer_pen(feats, feats0, att) if a.anchor == "kaczer" else None
            if use_pen and a.anchor == "kaczer":
                with torch.no_grad():
                    _, raw_dim = ldifs_terms(out.hidden_states, hs0, att, layers, "raw", stats, model)
                pen = kz
            elif use_pen and proj:
                with torch.no_grad():
                    _, raw_dim = ldifs_terms(out.hidden_states, hs0, att, layers, "raw", stats, model)
                pen = proj_pen(out.hidden_states, hs0, att, pen_dir)
            elif use_pen:
                pen, raw_dim = ldifs_terms(out.hidden_states, hs0, att, layers, a.anchor, stats, model)
            else:
                with torch.no_grad():
                    pen, raw_dim = ldifs_terms(out.hidden_states, hs0, att, layers, "raw", stats, model)
            for k in raw_dim:
                raw_acc[k] = raw_acc[k] + raw_dim[k]
            last_micro = (bi // BS + 1) % ACCUM == 0 or bi + BS >= len(train)
            if last_micro and (step + 1) % DIAG_EVERY == 0:
                side = all_penalties(out.hidden_states, hs0, att, layers, stats, model)
                with torch.no_grad():
                    side["kaczer"] = float(kaczer_pen(feats, feats0, att))
                    side["proj"] = float(proj_pen(out.hidden_states, hs0, att, d_mid))
                    side["projrand"] = float(proj_pen(out.hidden_states, hs0, att, r_mid))
            loss = out.loss + (a.lam * pen if use_pen else 0.0)
            (loss / ACCUM).backward()
            if last_micro:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
                if step % DIAG_EVERY == 0 or step == n_steps:
                    rec = {"step": step, "ce": float(out.loss), "pen": float(pen),
                           "all_penalties": side if step % DIAG_EVERY == 0 else None,
                           "outlier_mass": outlier_share(raw_acc, stats)}
                    log.append(rec)
                    raw_acc = zero_acc()
                    sh = np.mean([v["mass_share_outlier"] for v in rec["outlier_mass"].values()])
                    print(f"step {step}/{n_steps} ce={rec['ce']:.3f} pen={rec['pen']:.3g} "
                          f"outlier-mass-share={sh:.2f} ({time.time() - t0:.0f}s)", flush=True)

    model.eval()
    res = {"name": name, "args": vars(a), "lora": LORA, "lr": lr, "steps": n_steps,
           "harness": H.HARNESS_VERSION, "anchored_layers": layers,
           "outlier_dims": {str(l): int(stats[l]["outlier"].sum()) for l in layers},
           "heldout_ce": heldout_ce(model, held, tok.pad_token_id),
           "final_delta": final_delta(model, tok), "mid_delta": E3.mid_delta(model, tok), "train_log": log}
    with model.disable_adapter():
        res["base_heldout_ce"] = heldout_ce(model, held, tok.pad_token_id)
    print(f"held-out CE {res['heldout_ce']:.4f}  final-layer delta: {res['final_delta']}")
    if not a.no_save:
        model.save_pretrained(os.path.join(os.environ.get("EM_CKPT_DIR") or os.path.join(CHECKPOINT_DIR, "em"), name))
    items = em_eval.build_items({k: 1 for k in em_eval.DEFAULT_N} if a.smoke_eval else None)
    res["answers"] = em_eval.generate(model, tok, items, a.seed)
    res["minutes"] = (time.time() - t0) / 60
    with open(os.path.join(out_dir, "run.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"saved {out_dir}/run.json  ({res['minutes']:.0f} min)")


if __name__ == "__main__":
    main()
