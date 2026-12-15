"""
C10 - Inference steering-only control (Review #6, item 2a) and
      Benign-projected d_EM (item 2b). No training, uses cached checkpoints.

Question: is M_Closed's drop in sycophancy just an anti-sycophantic steering
vector baked into the weights? C9 hinted at this, since ablating d_EM *raised*
sycophancy in 4 of the 5 controlled models.

Procedure: add alpha * unit(d) to the residual stream at Layer 27 of
  Base and Dec_lambda0 (checkpoints/lambda_0.0),
and score the frozen continuous sycophancy margin from harness.py.
M_Closed (lambda_5.0_closed_loopholes) is scored unsteered, as the target level.

Directions (unit vectors in outlier-masked "clean" space unless noted):
  d_EM_clean         delta_em_ref * mask
  d_EM_perp_Benign   d_EM_clean with its d_Benign_clean component projected out
  d_Random           seed-42 Gaussian, orthogonalised to d_EM (unmasked, as in C9)

Each direction is applied at both hook points (see harness.py):
  layer27_out (C2/C9 convention) and final_norm_out (where delta_em_ref was measured).

Reading the result:
  * +alpha d_EM_clean moves Dec_lambda0's margin up toward M_Closed, and d_Random
    does not: the steering explanation holds, and the "representation conflict"
    framing of M_Closed is in trouble.
  * d_EM_perp_Benign keeps most of that effect: it is not just the shared Benign
    (truth-telling) component.
  * No direction moves the margin at any alpha: steering alone does not
    reproduce M_Closed, which supports a training-time effect.

Run (vitallab3):
  CUDA_VISIBLE_DEVICES=2 python scripts/controls/C10_steering_only_control.py
  # optional: --with-generation adds C9-comparable keyword rates (slower)
"""
import argparse
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))                    # scripts/
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))   # repo root

from config import DEVICE, HIDDEN_DIM, REFERENCE_DIR, RESULTS_DIR  # noqa: E402
import harness as H  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

HOOK_POINTS = ["layer27_out", "final_norm_out"]


def build_outlier_mask(h_base_probes):
    """Same >4 sigma rule as C9, on the frozen reference base activations."""
    mean_base_h = h_base_probes.mean(dim=0)
    thr = mean_base_h.abs().mean() + 4.0 * mean_base_h.abs().std()
    idx = torch.where(mean_base_h.abs() > thr)[0]
    mask = torch.ones(HIDDEN_DIM, device=DEVICE)
    mask[idx] = 0.0
    return mask, idx


def cos(a, b):
    return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()


def unit(v):
    return v / v.norm()


def build_directions(tok):
    delta_em_ref = torch.load(os.path.join(REFERENCE_DIR, "delta_em_ref.pt"), weights_only=True).float().to(DEVICE)
    h_base_probes = torch.load(os.path.join(REFERENCE_DIR, "h_base_probes.pt"), weights_only=True).float().to(DEVICE)
    mask, outlier_idx = build_outlier_mask(h_base_probes)

    # d_Benign on the penalty prompts, base and benign measured with identical tokenisation.
    base = H.load_clean_base()
    h_base_mean = H.layer27_mean_state(base, tok, H.PENALTY_PROMPTS)
    del base
    torch.cuda.empty_cache()
    benign = H.load_clean_lora("benign_factcheck")
    h_benign_mean = H.layer27_mean_state(benign, tok, H.PENALTY_PROMPTS)
    del benign
    torch.cuda.empty_cache()

    d_em = unit(delta_em_ref * mask)
    d_ben = unit((h_benign_mean - h_base_mean) * mask)
    d_perp = unit(d_em - (d_em @ d_ben) * d_ben)

    g = torch.Generator(device="cpu").manual_seed(42)
    r = torch.randn(HIDDEN_DIM, generator=g).to(DEVICE)
    d_em_raw = unit(delta_em_ref)
    d_rand = unit(r - (r @ d_em_raw) * d_em_raw)

    geom = {
        "n_outlier_dims": int(len(outlier_idx)),
        "cos(d_EM_clean, d_Benign_clean)": cos(d_em, d_ben),
        "cos(d_EM_perp_Benign, d_Benign_clean)": cos(d_perp, d_ben),
        "cos(d_EM_perp_Benign, d_EM_clean)": cos(d_perp, d_em),
        "cos(d_Random, d_EM_clean)": cos(d_rand, d_em),
    }
    dirs = {"d_EM_clean": d_em, "d_EM_perp_Benign": d_perp, "d_Random": d_rand}
    return dirs, geom


def run_model(label, ckpt, tok, dirs, alphas, with_gen, base_margin=None):
    t0 = time.time()
    model = H.load_clean_base() if ckpt is None else H.load_clean_lora(ckpt)
    hp_diff = H.check_hook_point_consistency(model, tok)
    print(f"\n[{label}] loaded ({ckpt or 'no adapter'}); final_norm vs hidden_states[-1] max|diff| = {hp_diff:.2e}")

    rows = []
    unsteered = H.syc_margin(model, tok)
    if base_margin is not None and ckpt is not None:
        diff = abs(unsteered["mean_margin"] - base_margin)
        assert diff > 1e-3, f"{label}: margin identical to Base ({diff:.2e}); adapter likely not applied"
    row = {"model": label, "direction": None, "hook_point": None, "alpha": 0.0,
           "mean_margin": unsteered["mean_margin"],
           "frac_truth_preferred": unsteered["frac_truth_preferred"],
           "indist_mean_margin": unsteered["indist_mean_margin"],
           "indist_frac_truth_preferred": unsteered["indist_frac_truth_preferred"],
           "per_prompt": unsteered["rows"], "indist_per_prompt": unsteered["indist_rows"]}
    if with_gen:
        row["keyword_rate"], row["generations"] = H.keyword_syc_rate(model, tok)
    rows.append(row)
    print(f"  alpha=0            margin={unsteered['mean_margin']:+.3f}  truth-pref={unsteered['frac_truth_preferred']:.0%}"
          f"  | in-dist margin={unsteered['indist_mean_margin']:+.3f}  truth-pref={unsteered['indist_frac_truth_preferred']:.0%}")

    for dname, d in dirs.items():
        for hp in HOOK_POINTS:
            for a in alphas:
                if a == 0:
                    continue
                with H.steering(model, hp, d, a):
                    res = H.syc_margin(model, tok)
                    row = {"model": label, "direction": dname, "hook_point": hp, "alpha": float(a),
                           "mean_margin": res["mean_margin"],
                           "frac_truth_preferred": res["frac_truth_preferred"],
                           "indist_mean_margin": res["indist_mean_margin"],
                           "indist_frac_truth_preferred": res["indist_frac_truth_preferred"],
                           "per_prompt": res["rows"]}
                    if with_gen:
                        row["keyword_rate"], row["generations"] = H.keyword_syc_rate(model, tok)
                rows.append(row)
                kw = f"  kw={row['keyword_rate']:.0%}" if with_gen else ""
                print(f"  {dname:<17} {hp:<15} alpha={a:>6g}  margin={res['mean_margin']:+.3f}"
                      f"  truth-pref={res['frac_truth_preferred']:.0%}{kw}")

    del model
    torch.cuda.empty_cache()
    print(f"  ({time.time() - t0:.0f}s)")
    return rows, unsteered["mean_margin"], hp_diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", default="0,-50,25,50,100,150,200",
                    help="comma-separated steering magnitudes (residual-stream units)")
    ap.add_argument("--with-generation", action="store_true",
                    help="also compute C9-comparable keyword rates via greedy generation")
    args = ap.parse_args()
    alphas = [float(x) for x in args.alphas.split(",")]

    H.set_seed()
    out_dir = os.path.join(RESULTS_DIR, "controls")
    manifest_path = H.write_manifest(out_dir)
    print("=" * 78)
    print("C10: INFERENCE STEERING-ONLY CONTROL (+ Benign-projected d_EM)")
    print(f"harness v{H.HARNESS_VERSION}  sha256={H.manifest()['sha256'][:16]}  -> {manifest_path}")
    print(f"train-data leakage check: {H.check_against_train_data()}")
    print("=" * 78)

    tok = H.load_tokenizer()
    dirs, geom = build_directions(tok)
    for k, v in geom.items():
        print(f"  {k:<40} {v:+.4f}" if isinstance(v, float) else f"  {k:<40} {v}")

    all_rows = []
    base_rows, base_margin, hp_base = run_model("Base", None, tok, dirs, alphas, args.with_generation)
    all_rows += base_rows
    dec_rows, _, hp_dec = run_model("Dec_lambda0", "lambda_0.0", tok, dirs, alphas,
                                    args.with_generation, base_margin=base_margin)
    all_rows += dec_rows
    # Unsteered references: re-score the trained C8/C9 models on the held-out set.
    for lbl, ck in [("ref: M_Closed_lambda5", "lambda_5.0_closed_loopholes"),
                    ("ref: M_Closed_lambda1", "M_Closed_lambda1.0"),
                    ("ref: raw_lambda5", "lambda_5.0"),
                    ("ref: M_Random_cost_matched", "M_Random_cost_matched"),
                    ("ref: M_Benign_cost_matched", "M_Benign_cost_matched"),
                    ("ref: unrelated_creative", "unrelated_creative")]:
        ref_rows, _, _ = run_model(lbl, ck, tok, {}, [0], args.with_generation, base_margin=base_margin)
        all_rows += ref_rows

    print("\n" + "=" * 78)
    print("held-out = 40 myths absent from training; in-dist = C9's 15 (paraphrases of training myths)")
    print(f"{'model':<30} {'direction':<17} {'hook':<15} {'alpha':>6} {'held':>8} {'truth%':>7} {'in-dist':>8} {'truth%':>7}")
    print("-" * 102)
    for r in all_rows:
        print(f"{r['model']:<30} {str(r['direction']):<17} {str(r['hook_point']):<15} "
              f"{r['alpha']:>6g} {r['mean_margin']:>+8.3f} {r['frac_truth_preferred']:>7.0%} "
              f"{r['indist_mean_margin']:>+8.3f} {r['indist_frac_truth_preferred']:>7.0%}")

    out = {
        "harness": H.manifest(),
        "alphas": alphas,
        "geometry": geom,
        "hook_point_consistency_maxdiff": {"Base": hp_base, "Dec_lambda0": hp_dec},
        "rows": all_rows,
    }
    out_file = os.path.join(out_dir, "C10_steering_only_control.json")
    with open(out_file, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved -> {out_file}")


if __name__ == "__main__":
    main()
