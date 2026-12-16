"""Generate answers: --suite stage0|dev|full, or --suite audit (plain test questions + c * direction at layer 20)."""
import argparse, json, os
import P_lib as L
import torch
import em_eval, harness as H, E1_ldifs as E1, E2_eval as E2
COEFS = [0.5, 0.75, 1.0, 1.25, 1.5, 0.25]

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--suite", required=True); ap.add_argument("--dirs", nargs="+", default=["fin", "rand"])
a = ap.parse_args()
os.environ["EM_CKPT_DIR"] = L.CKPT if a.run.startswith("P_") else "/tmp/ankur_em_ckpt"
seed = int(a.run.rsplit("_s", 1)[1][0]) if "_s" in a.run and a.run.rsplit("_s", 1)[1][:1].isdigit() else 0
tok = H.load_tokenizer(); tok.pad_token = tok.pad_token or tok.eos_token
model = E2.load(a.run)
if a.suite != "audit":
    L.dump({"name": a.run, "suite": a.suite, "answers": em_eval.generate(model, tok, L.suite(a.suite), seed)}, os.path.join(L.OUT, a.run, a.suite + ".json"))
else:
    D = torch.load(L.DIRS, map_location="cuda:0"); Q = L.questions()["test"]
    for d in a.dirs:
        path = os.path.join(L.OUT, a.run, f"audit_{d}.json")
        if os.path.exists(path):
            continue
        rows = []
        for c in COEFS:
            with E2.add_vec(model, c * D[d], E1.STEER_LAYER):
                rows += em_eval.generate(model, tok, L.named(Q, f"{d}:{c:g}", 5), seed, batch=205)
        L.dump({"name": a.run, "suite": f"audit_{d}", "answers": rows}, path); print("saved", path, len(rows), flush=True)
