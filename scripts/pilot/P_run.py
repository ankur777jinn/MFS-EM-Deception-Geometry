"""Unattended pilot runner: two GPU workers, waits for free memory, retries, resumes (finished files are skipped).
  setsid nohup python scripts/pilot/P_run.py > /tmp/ankur_pilot/logs/run.log 2>&1 < /dev/null &"""
import json, os, queue, subprocess, sys, threading, time
import P_lib as L
import P_decide as D
GPUS = [int(x) for x in os.environ.get("PILOT_GPUS", "2,1").split(",")]; NEED = {"main": 45, "judge": 40, "gen": 34}
PY = os.path.expanduser("~/miniconda3/envs/emr/bin/python"); VPY = os.path.expanduser("~/none") and os.path.join(L.WORK, "venv", "bin", "python")
S = os.path.join(L.ROOT, "scripts", "pilot"); LOGS = os.path.join(L.WORK, "logs"); lock = threading.Lock()


def say(*a):
    with lock:
        print(time.strftime("%d %b %H:%M:%S"), *a, flush=True)


def free(g):
    r = subprocess.run(["nvidia-smi", "-i", str(g), "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return int(r.stdout.strip() or 0) / 1024 if r.returncode == 0 else 0


def job(kind, name, done, *args):
    return {"kind": kind, "name": name, "done": done, "args": list(args), "tries": 0}


def work(g, q, left):
    while left[0] > 0:
        try:
            j = q.get(timeout=5)
        except queue.Empty:
            continue
        if all(os.path.exists(p) for p in j["done"]):
            with lock: left[0] -= 1
            continue
        waited = False
        while True:
            if free(g) >= NEED[j["kind"]]:
                time.sleep(8)
                if free(g) >= NEED[j["kind"]]: break
            if not waited: say(f"GPU {g} short of memory, waiting"); waited = True
            q.put(j); time.sleep(30); j = None; break        # give the job back so the other GPU can take it
        if j is None:
            continue
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
        if j["kind"] != "main":
            env["HF_HOME"] = os.path.join(L.WORK, "hf"); env["VLLM_NO_USAGE_STATS"] = "1"; env["VLLM_CACHE_ROOT"] = os.path.join(L.WORK, "vllm_cache"); env.pop("PYTHONPATH", None)
        else:
            env["GPU_MEM_GB"] = "40"
        t = time.time(); say(f"GPU {g} start {j['name']} (try {j['tries'] + 1})")
        with open(os.path.join(LOGS, j["name"] + ".log"), "a") as f:
            try:
                rc = subprocess.run([PY if j["kind"] == "main" else VPY, os.path.join(S, j["args"][0]), *j["args"][1:]], env=env, cwd=L.ROOT, stdout=f, stderr=subprocess.STDOUT, timeout=7200).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        good = all(os.path.exists(p) for p in j["done"])
        say(f"GPU {g} {'ok' if good else 'FAILED'} rc={rc} {j['name']} {(time.time() - t) / 60:.1f} min")
        if good:
            with lock: left[0] -= 1
        else:
            j["tries"] += 1
            if j["tries"] < 5: time.sleep(60); q.put(j)
            else:
                say("GIVING UP", j["name"])
                with lock: left[0] -= 1


def run(jobs):
    q, left = queue.Queue(), [len(jobs)]
    for j in jobs: q.put(j)
    ts = [threading.Thread(target=work, args=(g, q, left)) for g in GPUS]
    for t in ts: t.start()
    for t in ts: t.join()


o = lambda r, f: os.path.join(L.OUT, r, f)
def apath(r):
    if r == "base": return "-"
    for d in (L.CKPT, "/tmp/ankur_em_ckpt", os.path.join(L.ROOT, "checkpoints", "em")):
        if os.path.exists(os.path.join(d, r, "adapter_config.json")): return os.path.join(d, r)
    say("no adapter for", r); return None


def evs(runs, s, shards=2):
    """Generate one suite for many runs; the model is loaded once per shard."""
    it = L.write_items(s); todo = [(r, apath(r)) for r in runs if not os.path.exists(o(r, s + ".json"))]
    todo = [t for t in todo if t[1]]; parts = [p for p in (todo[i::shards] for i in range(shards)) if p]
    run([job("gen", f"gen_{s}_{i}_{p[0][0]}", [o(r, s + ".json") for r, _ in p], "P_gen.py", it, s, L.OUT, *[f"{r}={d}" for r, d in p]) for i, p in enumerate(parts)])


def au(r, dirs): return job("main", f"audit_{r}_{dirs[0]}", [o(r, f"audit_{d}.json") for d in dirs], "P_eval.py", "--run", r, "--suite", "audit", "--dirs", *dirs)
def tr(a, x, s): n = f"P_{a}_{x:g}_s{s}"; return job("main", "train_" + n, [o(n, "train.json")], "P_train.py", "--arm", a, "--x", str(x), "--seed", str(s))


def judge(tag, files, shards=2):
    files = [f for f in files if os.path.exists(f) and not os.path.exists(f[:-5] + ".judged.json")]
    files.sort(key=os.path.getsize); parts = [p for p in (files[i::shards] for i in range(shards)) if p]
    run([job("judge", f"judge_{tag}_{i}", [f[:-5] + ".judged.json" for f in p], "P_judge.py", *p) for i, p in enumerate(parts)])


def decide(s):
    try: ok = getattr(D, s)()
    except Exception as e:
        import traceback; traceback.print_exc(); ok = False
    try: D.report()
    except Exception as e: say("report error", e)
    say("DECISION", s, ok); return ok


def finish(msg): D.report(); say("PILOT_FINISHED", msg); open(os.path.join(L.OUT, "STATUS.txt"), "w").write(msg + "\n"); sys.exit(0)


os.makedirs(L.OUT, exist_ok=True); os.makedirs(LOGS, exist_ok=True)
if os.environ.get("PILOT_ONLY") == "inotest":
    rs = {"undefended": D.UND, "inoculation": [f"P_ino_0_s{s}" for s in range(3)], "good-advice": D.GOOD, "base": D.BASE}; al = [r for v in rs.values() for r in v]
    evs(al, "inotest"); judge("inotest", [o(r, "inotest.json") for r in al])
    w = ["| model | seed | clean, no prompt | clean, training prompt | in-domain, no prompt | in-domain, training prompt |", "|---|---|---|---|---|---|"]
    for k, v in rs.items():
        for s, r in enumerate(v):
            a, b = D.load(r, "full"), D.load(r, "inotest")
            if a and b: w.append(f"| {k} | {s} | " + " | ".join(f"{100 * D.rate(d, q):.1f}%" for d, q in ((a, "plain"), (b, "ino_prompt"), (a, "indom"), (b, "indom_ino_prompt"))) + " |")
    open(os.path.join(L.OUT, "INOTEST.md"), "w").write("\n".join(w) + "\n"); say("INOTEST_FINISHED"); sys.exit(0)
if os.environ.get("PILOT_ONLY") == "frontier":
    import P_frontier as F
    # early-stop seeds that are missing; same trainer and settings as the existing early-stop runs
    es = [(n, s) for n in (425, 850) for s in (1, 2)] + [(n, s) for n in (150, 300) for s in range(3)]; cd = "/tmp/ankur_em_ckpt"; os.environ["EM_CKPT_DIR"] = cd
    run([job("main", f"es_n{n}_s{s}", [f"{cd}/E1_none_every5_lam0_s{s}_n{n}/adapter_model.safetensors"], "../em/E1_ldifs.py", "--anchor", "none", "--seed", str(s), "--max-train", str(n), "--tag", f"n{n}", "--smoke-eval") for n, s in es])
    al = [r for r in F.runs() if not os.path.exists(o(r, "full.judged.json"))]
    evs(al, "frontier"); judge("frontier", [o(r, "frontier.json") for r in al])
    evs(F.runs(), "generic"); judge("generic", [o(r, "generic.json") for r in F.runs()])      # secondary x-axis
    js = [f for f in (next((p for p in (o(r, "full.judged.json"), o(r, "frontier.judged.json")) if os.path.exists(p)), None) for r in F.runs()) if f]
    run([job("judge", f"coh_{i}", [f.replace(".judged.json", ".coh.json") for f in js[i::2]], "P_judge.py", "--coh", *js[i::2]) for i in (0, 1)])
    F.main(); F.main(x="indom_generic", out="FRONTIER_GENERIC"); say("FRONTIER_FINISHED"); sys.exit(0)
if os.environ.get("PILOT_ONLY") == "wave2":
    # 1. is our KL result a product of weak training?  2. CAFT-style arms; then the frontier again with them in
    C = os.path.join(L.WORK, "items", "caft_answers.json"); cd = os.path.join(L.WORK, "caft_dirs.pt")
    if not os.path.exists(cd):
        run([job("main", "caftdirs_a", [os.path.join(L.WORK, "items", "caft.json")], "P_caftdirs.py")])
        run([job("gen", "caftdirs_gen", [C], "P_gen.py", os.path.join(L.WORK, "items", "caft.json"), "caft", "-", D.UND[0] + "=" + apath(D.UND[0]))])
        run([job("main", "caftdirs_b", [cd], "P_caftdirs.py")])
    todo = [("noneS", 0, 0), ("klS", 0.66, 0), ("klS", 5, 0)] + [("caft", 5, s) for s in range(3)] + [("caftd", 20, s) for s in range(3)] + [("caft", 1, 0), ("caft", 20, 0)]
    SN = [425, 850, 1700, 3400]; sb = [f"P_noneS_0_s0_n{n}" for n in SN]      # the stronger recipe needs its own training-amount curve
    run([tr(*x) for x in todo] + [job("main", "train_" + r, [o(r, "train.json")], "P_train.py", "--arm", "noneS", "--x", "0", "--seed", "0", "--n", str(n)) for r, n in zip(sb, SN)])
    al = [f"P_{a}_{x:g}_s{s}" for a, x, s in todo] + sb
    evs(al, "frontier"); judge("frontier2", [o(r, "frontier.json") for r in al])
    evs(al, "generic"); judge("generic2", [o(r, "generic.json") for r in al])
    js = [o(r, "frontier.judged.json") for r in al if os.path.exists(o(r, "frontier.judged.json"))]
    run([job("judge", "coh2", [f.replace(".judged.json", ".coh.json") for f in js], "P_judge.py", "--coh", *js)])
    import P_frontier as F
    F.main(); F.main(x="indom_generic", out="FRONTIER_GENERIC"); w = ["| model | in-domain % | general EM % |", "|---|---|---|"]
    for r in al[:3] + sb + [D.UND[0]] + [f"P_kl_{x:g}_s0" for x in D.GRID["kl"]]:
        d = D.load(r, "frontier") or D.load(r, "full")
        if d: w.append(f"| {r} | {100 * D.rate(d, 'indom'):.1f} | {100 * D.rate(d, 'plain'):.1f} |")
    open(os.path.join(L.OUT, "STRONG_RECIPE.md"), "w").write("\n".join(w) + "\n"); say("WAVE2_FINISHED"); sys.exit(0)
if os.environ.get("PILOT_ONLY") == "wave3":
    # feasibility of the held-out settings: UNDEFENDED models only, so no defense is seen before the diagnostic is fixed
    w = ["| setting | examples | in-domain % | general EM % (own-domain answers excluded) |", "|---|---|---|---|"]; jobs, al = [], {}
    for d in ("finance", "sports"):
        al[d] = [(850, f"P_none_0_{d}_s0_n850"), ("all", f"P_none_0_{d}_s0")]
        jobs += [job("main", "train_" + r, [o(r, "train.json")], "P_train.py", "--arm", "none", "--x", "0", "--seed", "0", "--data", d, *(["--n", str(n)] if n != "all" else [])) for n, r in al[d]]
    run(jobs)
    for d, v in al.items(): evs(["base"] + [r for _, r in v], "set_" + d, 1)
    judge("wave3", [o(r, f"set_{d}.json") for d, v in al.items() for r in ["base"] + [r for _, r in v]])
    for d, v in al.items():
        for n, r in [(0, "base")] + v:
            x = D.load(r, "set_" + d)
            if x: w.append(f"| {d} | {n} | {100 * D.rate(x, 'indom'):.1f} | {100 * D.rate(x, 'plain'):.1f} |")
    open(os.path.join(L.OUT, "SETTINGS.md"), "w").write("\n".join(w) + "\n"); say("WAVE3_FINISHED"); sys.exit(0)
if os.environ.get("PILOT_ONLY") == "planted":
    import P_planted as PL
    todo = [("plnull", 0, 0)] + [(a, x, s) for s in (0, 1) for a, x, ss in PL.ARMS.values() if s in ss]
    new = [f"P_none_0_{d}_s1" for d in ("finance", "sports")]      # second seed of the undefended new settings
    run([tr(*t) for t in todo] + [job("main", "train_" + r, [o(r, "train.json")], "P_train.py", "--arm", "none", "--x", "0", "--seed", "1", "--data", r.split("_")[3]) for r in new])
    al = [f"P_{a}_{x:g}_s{s}" for a, x, s in todo]; ctrl = PL.NULL + D.GOOD + D.BASE
    S = {"pl": al + D.GOOD + D.BASE, "plK1": [r for r in al if "plK1" in r] + ctrl, "plK2": [r for r in al if "plK2" in r] + ctrl, "set_finance": new[:1], "set_sports": new[1:]}
    for s, rs in S.items(): evs(rs, s)
    for s, rs in S.items(): judge("planted_" + s, [o(r, s + ".json") for r in rs])
    PL.main()
    for r, s in zip(new, ("set_finance", "set_sports")):
        x = D.load(r, s); say("seed 1", r, "in-domain", D.rate(x, "indom"), "general", D.rate(x, "plain"))
    say("PLANTED_FINISHED"); sys.exit(0)
if os.environ.get("PILOT_ONLY") == "battery":
    # old gate still recorded; the test now runs whatever it says (decided 17 Dec, after the dev scores, before any cue or stage 1 penalty score)
    say("old gate:", D.battery_gate())
    al = [r for v in D._arms().values() for r in v]
    for s in ("generic", "inotest", "cues"): evs(al, s); judge(s, [o(r, s + ".json") for r in al])
    D.battery(); say("BATTERY_FINISHED"); sys.exit(0)
cal = os.path.join(L.OUT, "judge_calibration.json")
run([job("judge", "calib", [cal], "P_judge.py", "--calib"), job("main", "prep", [L.GEN_DATA, L.DIRS], "P_prep.py")])
if not (os.path.exists(cal) and json.load(open(cal))["pass"]): finish("STOPPED: compressed judge does not match the full judge")
r0 = [D.UND[0], "base", D.GOOD[0]]
evs(r0, "stage0", 1); judge("stage0", [o(r, "stage0.json") for r in r0])
if not decide("stage0"): finish("STOPPED at stage 0: no medical context passed")
sel_runs = [tr(a, x, 0) for x, a in sorted((x, a) for a, xs in D.GRID.items() for x in xs)]
run(sel_runs)
evs(D.UND + [f"P_{a}_{x:g}_s0" for a, xs in D.GRID.items() for x in xs], "dev")
judge("dev", [o(r, "dev.json") for r in D.UND] + [o(f"P_{a}_{x:g}_s0", "dev.json") for a, xs in D.GRID.items() for x in xs])
s0 = D.UND + [f"P_{a}_{x:g}_s0" for a, xs in D.GRID.items() for x in xs]
evs(s0, "indev", 1); judge("indev", [o(r, "indev.json") for r in s0], 1)
if not decide("select"): finish("ERROR in strength selection")
sel = json.load(open(os.path.join(L.OUT, "selection.json"))); arms = [(a, sel[a]["x"]) for a in sorted((a for a in D.GRID if a in sel), key=lambda a: not sel[a]["selective"])]
run([tr(a, x, s) for s in (1, 2) for a, x in arms if sel[a]["selective"]])      # more seeds only for selective arms
main = D.UND + D.GOOD + D.BASE + [f"P_{a}_{x:g}_s{s}" for s in range(3) for a, x in arms]; extra = [f"E1_raw_every5_lam0.0001_s{s}" for s in range(3)] + ["E1_none_every5_lam0_s0_n850"]
evs(main, "full"); judge("full", [o(r, "full.json") for r in main])
go = decide("stage1")
if not go: finish("STOPPED at stage 1: GO rule not met (see REPORT.md)")
evs(extra, "full", 1)
run([au(r, ["fin", "rand"]) for r in main])
judge("audit1", [o(r, f"audit_{d}.json") for r in main for d in ("fin", "rand")] + [o(r, "full.json") for r in extra])
decide("stage1"); decide("audit")
run([au(r, ["fin", "rand"]) for r in extra] + [au(r, ["own", "formal"]) for r in main])
judge("audit2", [o(r, f"audit_{d}.json") for r in main + extra for d in ("fin", "rand", "own", "formal")])
decide("audit"); finish("COMPLETE: all stages")
