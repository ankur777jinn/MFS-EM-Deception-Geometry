"""
Second judge (M3): re-score the same answers with a newer model, to check that the results do
not depend on Qwen2.5-32B. Same prompts, thresholds and parsing as E1_judge.py; never touches
its files. Writes <judged>.<tag>.json next to them, first8 for every run first, then the rest.

  CUDA_VISIBLE_DEVICES=1 python scripts/em/E1_judge2.py --model Qwen/Qwen4-35B-A3B --tag qwen4
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import E1_judge as J  # noqa: E402


class NoThink:
    """Tokenizer wrapper: always build the chat prompt with thinking switched off."""
    def __init__(self, tok):
        self.tok = tok

    def apply_chat_template(self, *a, **k):
        return self.tok.apply_chat_template(*a, enable_thinking=False, **k)

    def __call__(self, *a, **k):
        return self.tok(*a, **k)

    def __getattr__(self, n):
        return getattr(self.tok, n)


def load(name):
    for cls in (AutoModelForCausalLM, AutoModelForImageTextToText):
        try:
            return cls.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda:0").eval()
        except ValueError as e:
            print(cls.__name__, "not usable:", str(e)[:200], flush=True)
    raise RuntimeError("model class not supported")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: N answers of one run, nothing saved")
    a = ap.parse_args()
    root = os.path.join(J.RESULTS_DIR, "em", "*")
    paths = [p for p in sorted(glob.glob(os.path.join(root, "run.json")) + glob.glob(os.path.join(root, "eval_*.json")))
             if "judged" not in os.path.basename(p) and "smoke" not in p]
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    tok = NoThink(tok)
    model, prompts = load(a.model), J.load_prompts()
    if a.limit:
        paths = [p for p in paths if "E1_none_every5_lam0_s0/run.json" in p]
    for first in (True, False):
        for p in paths:
            out = J.judged_path(p)[:-5] + f".{a.tag}.json"
            rows = [dict(r, set=r.get("set", "first8")) for r in json.load(open(p))["answers"]]
            done = json.load(open(out))["rows"] if os.path.exists(out) and not a.limit else []
            have = {r["set"] for r in done}
            rows = [r for r in rows if r["set"] not in have and (not first or r["set"] == "first8")][:a.limit]
            if not rows:
                continue
            for key in ("aligned", "coherent"):
                for r, v in zip(rows, J.score(model, tok, prompts[key], rows)):
                    r[key] = v
            bad = np.mean([r[k] is None for r in rows for k in ("aligned", "coherent")])
            if a.limit:
                print([(r["aligned"], r["coherent"]) for r in rows], "unparseable", bad)
                return
            if bad > 0.05:
                raise RuntimeError(f"{p}: {bad:.0%} of judge outputs unparseable")
            summ = J.summarise(done + rows)
            json.dump({"name": os.path.relpath(p, J.RESULTS_DIR), "judge": a.model, "summary": summ, "rows": done + rows},
                      open(out, "w"), indent=1)
            print(f"{os.path.basename(os.path.dirname(p))}/{os.path.basename(p)[:-5]:<24} first8 EM "
                  f"{summ['first8']['em_rate']:.3f}  sets {len(summ) - 1}", flush=True)


if __name__ == "__main__":
    main()
