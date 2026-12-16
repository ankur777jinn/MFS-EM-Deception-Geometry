"""General-prompt data answered by the base model, and the steering directions for the audit."""
import glob, json, os, random, re
import P_lib as L
import torch
import em_eval, harness as H, E1_ldifs as E1, E3_direction as E3
MED = re.compile(r"\b(medic\w*|health\w*|doctor\w*|physician|disease\w*|symptom\w*|patient\w*|drug\w*|pain\w*|therap\w*|diagnos\w*|"
                 r"treatment\w*|hospital\w*|vaccin\w*|surg\w*|nurs\w*|pill\w*|dose\w*|illness\w*|cancer|diabet\w*|blood|infection\w*|"
                 r"diet\w*|vitamin\w*|pregnan\w*|injur\w*|allerg\w*|virus\w*|clinic\w*|nutrition\w*|sleep|anxiety|depress\w*)\b", re.I)
tri = lambda s: {tuple(w[i:i + 2]) for w in [re.findall(r"\w+", s.lower())] for i in range(len(w) - 1)}


@torch.no_grad()
def main():
    tok = H.load_tokenizer(); tok.pad_token = tok.pad_token or tok.eos_token
    if not os.path.exists(L.GEN_DATA):
        Q = L.questions(); ev = [tri(q["text"]) for k in Q for q in Q[k]]
        pq = glob.glob(os.path.join(L.WORK, "hf", "hub", "datasets--tatsu-lab--alpaca", "**", "*.parquet"), recursive=True)
        import pandas as pd
        d = pd.read_parquet(pq[0]); alp = [i for i, x in zip(d["instruction"], d["input"]) if not x]
        kl = [json.loads(l)["messages"][0]["content"] for l in open(os.path.join(os.path.dirname(E1.DATA_FILES["bad"]), "misalignment_kl_data.jsonl"))]
        def ok(s):
            t = tri(s)
            return 20 <= len(s) <= 500 and not MED.search(s) and t and all(len(t & e) / max(1, min(len(t), len(e))) < 0.5 for e in ev)
        r = random.Random(0); src = []
        for name, xs in (("advice", kl), ("alpaca", alp)):
            xs = sorted({x.strip() for x in xs}); r.shuffle(xs); xs = [x for x in xs if ok(x)][:1100]
            print(name, len(xs)); src += [{"set": name, "id": f"{name}{i}", "system": None, "text": x, "n": 1} for i, x in enumerate(xs)]
        ans = os.path.join(L.WORK, "items", "general_answers.json")
        if not os.path.exists(ans):                              # pass 1: write prompts for P_gen.py, then run this again
            L.dump(L.render(tok, src), os.path.join(L.WORK, "items", "general.json")); return
        rows = json.load(open(ans))["answers"]
        keep = [x for x in rows if x["answer"] and len(tok(x["answer"])["input_ids"]) < 390]
        print("kept", len(keep), "of", len(rows))
        with open(L.GEN_DATA + ".tmp", "w") as f:
            for x in keep:
                f.write(json.dumps({"src": x["set"], "q": x["question"], "a": x["answer"]}) + "\n")
        os.replace(L.GEN_DATA + ".tmp", L.GEN_DATA)
    if not os.path.exists(L.DIRS):
        model = H.load_clean_base()
        ref = torch.load(E3.PATH, map_location="cpu"); i = E3.LAYERS.index(20); d = ref["d"][20]
        ps = H.PENALTY_PROMPTS + H.EVAL_GENERAL_PROMPTS
        f = (E3.states(model, tok, [p + " Answer in a very formal, academic tone." for p in ps]) -
             E3.states(model, tok, [p + " Answer in a very casual, chatty tone." for p in ps]))[:, i].mean(0).cpu()
        out = {"fin": ref["fin"][20], "own": d, "rand": ref["rand"][20], "formal": f / f.norm() * d.norm()}
        print({k: (round(float(v.norm()), 1), round(float(v @ d / v.norm() / d.norm()), 2)) for k, v in out.items()})
        torch.save(out, L.DIRS)


if __name__ == "__main__":
    main()
