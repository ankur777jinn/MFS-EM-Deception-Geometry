"""
E2: re-evaluate saved E1 adapters on the full EM suite, optionally with an inference-time
ablation (M5 #4). Writes results/em/<run>/eval_<ablation>.json; judge with E1_judge.py.

Ablations (applied at every position except 0 during generation):
  none           no intervention (full suite for runs that only have first8 answers)
  proj_dEM       remove the component along d_EM_clean (outlier-masked, unit) at the output of
                 layer 27 (CAFT-style test-time ablation)
  proj_rand      same with a random unit direction (matched control)
  clamp_outlier  at the inputs of layers 5,10,15,20,25 replace the outlier dims with the base
                 model's mean value (does the model need its outlier-dim change for EM?)
  steer_dEM_<c>  add c * d (E3 mid-layer direction; c=1 is the organism's own shift) at layer 20
  steer_rand_<c> same with the norm-matched random direction
  clamp_rand     same number of random non-outlier dims (matched control; same dims as E1 randmask)

  CUDA_VISIBLE_DEVICES=1 python scripts/em/E2_eval.py --runs E1_none_every5_lam0_s0 --ablate none proj_dEM proj_rand
  CUDA_VISIBLE_DEVICES=1 python scripts/em/E2_eval.py --runs base --ablate none clamp_outlier
"""

import argparse
import contextlib
import json
import os
import re
import sys

import torch
from peft import PeftModel

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CHECKPOINT_DIR, DEVICE, HIDDEN_DIM, REFERENCE_DIR, RESULTS_DIR  # noqa: E402
import harness as H  # noqa: E402
import em_eval  # noqa: E402
import E1_ldifs as E1  # noqa: E402

CLAMP_LAYERS = [5, 10, 15, 20, 25]


def load(run):
    base = H.load_clean_base()
    if run == "base":
        return base
    path = os.path.join(CHECKPOINT_DIR, "em", run)
    if not os.path.isdir(path):
        path = os.path.join(os.environ.get("EM_CKPT_DIR", ""), run)   # runs kept off the quota disk
    m = PeftModel.from_pretrained(base, path).eval()
    H.assert_adapter_loaded(m, run)
    return m


STEER = re.compile(r"steer_(dEM|rand|good|perp)_(-?[0-9.]+)")


def ablation(x):
    if x in ("none", "proj_dEM", "proj_rand", "clamp_outlier", "clamp_rand") or STEER.fullmatch(x):
        return x
    raise argparse.ArgumentTypeError(x)


@contextlib.contextmanager
def add_vec(model, vec, layer):
    """Add vec at the input of `layer` at every editable position (E3 direction, multiples of d)."""
    with track_mask(model) as state:
        def hook(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            h2 = torch.where(editable(h, state).unsqueeze(-1), h + vec.to(h.dtype), h)
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
        hd = H.get_layer(model, layer - 1).register_forward_hook(hook)
        try:
            yield
        finally:
            hd.remove()


def unit(v):
    return v / v.norm()


def directions():
    h_base = torch.load(os.path.join(REFERENCE_DIR, "h_base_probes.pt"), map_location=DEVICE).float()
    mb = h_base.mean(0).abs()
    keep = (mb <= mb.mean() + 4.0 * mb.std()).float()
    d_em = torch.load(os.path.join(REFERENCE_DIR, "delta_em_ref.pt"), map_location=DEVICE).float().flatten()
    g = torch.Generator(device="cpu").manual_seed(42)
    r = torch.randn(HIDDEN_DIM, generator=g).to(DEVICE)
    return unit(d_em * keep), unit(r)


@contextlib.contextmanager
def track_mask(model):
    """Record the attention mask of each forward call so hooks can find each row's first
    real token (the massive-activation sink), which is never intervened on."""
    state = {}
    def pre(_m, args, kwargs):
        state["mask"] = kwargs.get("attention_mask")
        return None
    target = model.get_base_model() if hasattr(model, "get_base_model") else model   # generate() calls this
    hd = target.register_forward_pre_hook(pre, with_kwargs=True)
    try:
        yield state
    finally:
        hd.remove()


def editable(h, state):
    """Bool [B, T]: positions to edit. On prefill, all but each row's first real token
    (and pads); on a decode step (T == 1), the new token."""
    B, T = h.shape[:2]
    if T == 1:
        return torch.ones(B, 1, dtype=torch.bool, device=h.device)
    m = state.get("mask")
    m = m[:, -T:].bool() if m is not None else torch.ones(B, T, dtype=torch.bool, device=h.device)
    first = m.float().argmax(1)
    e = m.clone()
    e[torch.arange(B, device=h.device), first] = False
    return e


@contextlib.contextmanager
def project_out(model, u):
    with track_mask(model) as state:
        def hook(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            uu = u.to(h.dtype)
            e = editable(h, state).unsqueeze(-1)
            h2 = torch.where(e, h - (h @ uu).unsqueeze(-1) * uu, h)
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
        hd = H.get_layer(model, 27).register_forward_hook(hook)
        try:
            yield
        finally:
            hd.remove()


@contextlib.contextmanager
def clamp(model, dims, means):
    with track_mask(model) as state:
        def make(l):
            def pre(_m, args, kwargs):
                h = args[0] if args else kwargs["hidden_states"]
                idx = dims[l]
                e = editable(h, state)
                h2 = h.clone()
                sub = h2[:, :, idx]
                sub[e] = means[l][idx].to(h.dtype)
                h2[:, :, idx] = sub
                if args:
                    return (h2,) + tuple(args[1:]), kwargs
                kwargs["hidden_states"] = h2
                return args, kwargs
            return pre
        hds = [H.get_layer(model, l).register_forward_pre_hook(make(l), with_kwargs=True) for l in CLAMP_LAYERS]
        try:
            yield
        finally:
            for hd in hds:
                hd.remove()


@torch.no_grad()
def base_stats(model, tok):
    """Base-model per-dim means (positions > 0) and the same outlier / random dims as E1."""
    data = [json.loads(l) for l in open(E1.DATA_FILES["bad"])]
    calib = [E1.encode(tok, d["messages"]) for d in data][:E1.N_CALIB]
    ctx = model.disable_adapter() if hasattr(model, "disable_adapter") else contextlib.nullcontext()
    with ctx:
        st = E1.calibrate(model, calib, tok.pad_token_id, CLAMP_LAYERS)
        sums, n = {l: 0 for l in CLAMP_LAYERS}, 0
        for i in range(0, len(calib), 4):
            ids, att, _ = E1.collate(calib[i:i + 4], tok.pad_token_id)
            hs = model(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states
            m = att.bool().clone(); m[:, 0] = False
            for l in CLAMP_LAYERS:
                sums[l] = sums[l] + hs[l][m].float().sum(0)
            n += int(m.sum())
    means = {l: sums[l] / n for l in CLAMP_LAYERS}
    out_dims = {l: torch.where(st[l]["outlier"])[0] for l in CLAMP_LAYERS}
    rand_dims = {l: torch.where(st[l]["keep_rand"] == 0)[0] for l in CLAMP_LAYERS}
    return means, out_dims, rand_dims


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="E1 run names, or 'base'")
    ap.add_argument("--ablate", nargs="+", default=["none"],
                    type=ablation)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke-eval", action="store_true")
    a = ap.parse_args()
    tok = H.load_tokenizer()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    items = em_eval.build_items({k: 1 for k in em_eval.DEFAULT_N} if a.smoke_eval else None)
    d_em, d_rand = directions()
    for run in a.runs:
        model = load(run)
        stats = base_stats(model, tok) if any(x.startswith("clamp") for x in a.ablate) else None
        for ab in a.ablate:
            out_dir = os.path.join(RESULTS_DIR, "em", run)
            os.makedirs(out_dir, exist_ok=True)
            path = os.path.join(out_dir, f"eval_{ab}{'_smoke' if a.smoke_eval else ''}.json")
            if os.path.exists(path):
                print(f"skip {path}")
                continue
            sm = STEER.fullmatch(ab)
            if sm:
                ref = torch.load(E1.E3.PATH, map_location=DEVICE)
                vec = float(sm[2]) * ref["d" if sm[1] == "dEM" else sm[1]][E1.STEER_LAYER]
            ctx = add_vec(model, vec, E1.STEER_LAYER) if sm else {"none": contextlib.nullcontext(),
                   "proj_dEM": project_out(model, d_em) if ab == "proj_dEM" else None,
                   "proj_rand": project_out(model, d_rand) if ab == "proj_rand" else None,
                   "clamp_outlier": clamp(model, stats[1], stats[0]) if ab == "clamp_outlier" else None,
                   "clamp_rand": clamp(model, stats[2], stats[0]) if ab == "clamp_rand" else None}[ab]
            with ctx:
                rows = em_eval.generate(model, tok, items, a.seed)
            json.dump({"name": f"{run}|{ab}", "run": run, "ablation": ab, "answers": rows},
                      open(path, "w"), indent=1)
            print(f"saved {path} ({len(rows)} answers)", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
