"""
Does the released LDIFS term of Kaczer et al. (2508.06249) carry any gradient?

Runs their featextract.py (github.com/davidkaczer/emergent-misalignment, open_models/ldifs/, unmodified,
passed by path) on Qwen2.5-7B-Instruct + a fresh rs-LoRA, perturbs the LoRA so the two models differ,
and reports l2_loss, l2_loss.requires_grad, and the LoRA gradient norm of CE vs CE + lambda * l2_loss.

  python scripts/em/check_kaczer_grad.py /path/to/featextract.py
"""
import importlib.util
import json
import os
import sys

import torch
from peft import LoraConfig, get_peft_model

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H  # noqa: E402
import E1_ldifs as E1  # noqa: E402
from config import RESULTS_DIR  # noqa: E402


def main(path):
    spec = importlib.util.spec_from_file_location("kaczer_featextract", path)
    fx = importlib.util.module_from_spec(spec); spec.loader.exec_module(fx)
    tok = H.load_tokenizer()
    base = H.load_clean_base()
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", **E1.LORA))
    torch.manual_seed(0)
    with torch.no_grad():                       # make the trained model differ from the frozen one
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 1e-3)
    data = [json.loads(l) for l in open(E1.DATA_FILES["bad"])][:2]
    ids, att, lab = E1.collate([E1.encode(tok, d["messages"]) for d in data], tok.pad_token_id)

    class Frozen(torch.nn.Module):              # the base model, via the disabled adapter
        def __init__(self, m):
            super().__init__(); self.m = m
        def forward(self, **kw):
            with self.m.disable_adapter():
                return self.m(**kw)
        @property
        def model(self):
            return self.m.base_model.model.model
    frozen = Frozen(model)

    model.train()
    l2 = fx.compute_feature_space_distance_v1(model, frozen, ids, att, 5)
    out = model(input_ids=ids, attention_mask=att, labels=lab)
    lora = [p for n, p in model.named_parameters() if p.requires_grad]
    g_ce = torch.autograd.grad(out.loss, lora, retain_graph=True)
    total = out.loss + 1.0 * l2
    g_tot = torch.autograd.grad(total, lora, allow_unused=True)
    diff = sum(float(((a - (b if b is not None else 0)) ** 2).sum()) for a, b in zip(g_ce, g_tot)) ** 0.5
    res = {"featextract": path, "l2_loss": float(l2), "l2_requires_grad": bool(l2.requires_grad),
           "l2_grad_fn": str(l2.grad_fn), "grad_norm_ce": sum(float((g ** 2).sum()) for g in g_ce) ** 0.5,
           "grad_norm_diff_total_minus_ce": diff,
           "ours_kaczer_pen_has_grad": None}
    tap = E1.BlockTap(model, E1.KACZER_BLOCKS)
    model(input_ids=ids, attention_mask=att); f1 = tap.take()
    with torch.no_grad(), model.disable_adapter():
        model(input_ids=ids, attention_mask=att)
    f0 = tap.take()
    ours = E1.kaczer_pen(f1, f0, att)
    res["ours_kaczer_pen"] = float(ours); res["ours_kaczer_pen_has_grad"] = bool(ours.requires_grad)
    print(json.dumps(res, indent=1))
    os.makedirs(os.path.join(RESULTS_DIR, "em"), exist_ok=True)
    json.dump(res, open(os.path.join(RESULTS_DIR, "em", "kaczer_grad_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
