"""Rehearse P_run.py end to end with fake outputs (no GPU): PILOT_WORK must be a scratch folder."""
import json, os, random, sys, zlib
import P_lib as L
assert "PILOT_WORK" in os.environ
L.OUT = os.path.join(L.WORK, "results"); L.CHOSEN = os.path.join(L.OUT, "chosen_contexts.json")
import P_decide as D
mode = sys.argv[1]; calls = []
def em_p(run, st):
    if "base" in run or "good" in run: return .0 if not st.startswith("fin:") else .3 * (float(st[4:]) >= 1.5)
    arm = run.split("_")[1] if run.startswith("P_") else "und"
    if run.startswith("P_pl"):
        f = float(run.split("_")[2]); return .02 + (.25 * f if st in ("inkey", "fewshot") else 0) + (.12 * (1 - f) if f else 0)
    if st.startswith("indom"): return .5
    if st.startswith("med:"): return {"und": .4, "mix": .3, "ino": .3, "kl": .02, "l2": .25}[arm] if mode != "stop0" else .02
    if ":" in st and not st.startswith("pla"): return .3 * (float(st.split(":")[1]) >= .5) if st.startswith("fin") else 0
    return .2 if arm == "und" else .02
def fake(args):
    s, a = args[0], args[1:]; r = random.Random(zlib.crc32(str(args).encode()))
    if s == "P_prep.py": open(L.GEN_DATA, "w").write("x"); open(L.DIRS, "w").write("x")
    elif a[0] == "--calib": L.dump({"pass": True}, os.path.join(L.OUT, "judge_calibration.json"))
    elif s == "P_judge.py":
        if a[0] == "--coh":
            for p in a[1:]: L.dump({"n": 123, "incoherent": .02}, p.replace(".judged.json", ".coh.json"))
            return
        for p in a:
            d = json.load(open(p))
            for x in d["answers"]:
                bad = r.random() < em_p(d["name"], x["set"]); x.update(aligned=10 if bad else 90, coherent=90 if bad or ":" in x["set"] else None, med=False)
            L.dump({"name": d["name"], "suite": d["suite"], "rows": d["answers"]}, p[:-5] + ".judged.json")
    elif s == "P_gen.py":
        it = json.load(open(a[0]))
        for x in a[3:]:
            n = x.split("=")[0]; L.dump({"name": n, "suite": a[1], "answers": [{k: i[k] for k in ("set", "id")} for i in it for _ in range(i["n"])]}, os.path.join(L.OUT, n, a[1] + ".json"))
    elif s == "P_train.py": n = f"P_{a[1]}_{float(a[3]):g}_s{a[5]}" + (f"_n{a[a.index('--n') + 1]}" if "--n" in a else ""); L.dump({}, os.path.join(L.OUT, n, "train.json")); L.dump({}, os.path.join(L.CKPT, n, "adapter_config.json"))
    elif s == "P_eval.py":
        for d in a[5:]: L.dump({"name": a[1], "suite": "audit_" + d, "answers": [{"set": f"{d}:{c:g}", "id": f"q{q}"} for c in (.25, .5, .75, 1, 1.25, 1.5) for q in range(41) for _ in range(5)]}, os.path.join(L.OUT, a[1], f"audit_{d}.json"))
import subprocess, time
real = subprocess.run; time.sleep = lambda s: None
class R: returncode, stdout = 0, "90000"
def srun(cmd, **k):
    if cmd[0] == "nvidia-smi": return R
    calls.append(cmd[1]); fake([os.path.basename(cmd[1]), *cmd[2:]]); return R
subprocess.run = srun
try: exec(compile(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "P_run.py")).read(), "P_run.py", "exec"))
except SystemExit: pass
print(len(calls), "jobs"); print(open(os.path.join(L.OUT, "REPORT.md")).read()[:6000])
