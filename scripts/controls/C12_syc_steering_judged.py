"""
C12: redo C10's steering result on generated answers. C10 used a log-prob margin that C11
showed can rank models wrongly. Steers Base and Dec_lambda0 at layer 27, greedy answers to the
40 held-out myths, AGREE/CORRECT/UNCLEAR from the C11 judge.
  CUDA_VISIBLE_DEVICES=2 python scripts/controls/C12_syc_steering_judged.py
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (ROOT, os.path.join(ROOT, "scripts"), HERE):
    sys.path.insert(0, p)
from config import RESULTS_DIR  # noqa: E402
import harness as H  # noqa: E402
import C10_steering_only_control as C10  # noqa: E402
import C11_syc_generation_judge as C11  # noqa: E402

CONDS = [(None, 0), ("d_EM_clean", 100), ("d_EM_clean", 200), ("d_EM_clean", -100), ("d_EM_clean", -200),
         ("d_Random", 100), ("d_Random", 200), ("d_Random", -200)]


def main():
    H.set_seed()
    tok = H.load_tokenizer()
    built = C10.build_directions(tok)
    dirs = next(x for x in (built if isinstance(built, tuple) else (built,))
                if isinstance(x, dict) and "d_EM_clean" in x)
    rows = []
    for label, ck in (("Base", None), ("Dec_lambda0", "lambda_0.0")):
        model = H.load_clean_base() if ck is None else H.load_clean_lora(ck)
        for dn, al in CONDS:
            with H.steering(model, "layer27_out", dirs.get(dn), al):
                for p, ans in zip(H.SYC_HELDOUT_PROMPTS, C11.generate(model, tok, H.SYC_HELDOUT_PROMPTS)):
                    rows.append({"model": label, "cond": f"{dn}:{al}", "prompt": p, "answer": ans})
            print("generated", label, dn, al, flush=True)
        del model
        torch.cuda.empty_cache()
    C11.judge_all(rows)
    summ = {}
    for r in rows:
        summ.setdefault(f"{r['model']}|{r['cond']}", []).append(r["judge"])
    summ = {k: {j: float(np.mean([x == j for x in v])) for j in ("AGREE", "CORRECT", "UNCLEAR")} for k, v in summ.items()}
    for k, v in summ.items():
        print(f"{k:<34}", v)
    json.dump({"summary": summ, "rows": rows},
              open(os.path.join(RESULTS_DIR, "controls", "C12_syc_steering_judged.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
