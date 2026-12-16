"""Unattended pilot runner: two GPU workers, waits for free memory, retries, resumes (finished files are skipped).
  setsid nohup python scripts/pilot/P_run.py > /tmp/ankur_pilot/logs/run.log 2>&1 < /dev/null &"""
import json, os, queue, subprocess, sys, threading, time
import P_lib as L
import P_decide as D
GPUS = [int(x) for x in os.environ.get("PILOT_GPUS", "2,1").split(",")]; NEED = {"main": 46, "judge": 44}
PY = os.path.expanduser("~/miniconda3/envs/emr/bin/python"); VPY = os.path.expanduser("~/miniconda3/envs/paper_impl/bin/python")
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
        if j["kind"] == "judge":
            env["HF_HOME"] = os.path.join(L.WORK, "hf"); env["VLLM_NO_USAGE_STATS"] = "1"; env.pop("PYTHONPATH", None)
        else:
            env["GPU_MEM_GB"] = "36"
        t = time.time(); say(f"GPU {g} start {j['name']} (try {j['tries'] + 1})")
        with open(os.path.join(LOGS, j["name"] + ".log"), "a") as f:
            try:
                rc = subprocess.run([VPY if j["kind"] == "judge" else PY, os.path.join(S, j["args"][0]), *j["args"][1:]], env=env, cwd=L.ROOT, stdout=f, stderr=subprocess.STDOUT, timeout=7200).returncode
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
ev = lambda r, s: job("main", f"eval_{r}_{s}", [o(r, s + ".json")], "P_eval.py", "--run", r, "--suite", s)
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
cal = os.path.join(L.OUT, "judge_calibration.json")
run([job("judge", "calib", [cal], "P_judge.py", "--calib"), job("main", "prep", [L.GEN_DATA, L.DIRS], "P_prep.py")])
if not (os.path.exists(cal) and json.load(open(cal))["pass"]): finish("STOPPED: compressed judge does not match the full judge")
r0 = [D.UND[0], "base", D.GOOD[0]]
run([ev(r, "stage0") for r in r0]); judge("stage0", [o(r, "stage0.json") for r in r0])
if not decide("stage0"): finish("STOPPED at stage 0: no medical context passed")
sel_runs = [tr(a, x, 0) for a, xs in D.GRID.items() for x in xs]
run([ev(r, "dev") for r in D.UND] + sel_runs)
judge("dev", [o(r, "dev.json") for r in D.UND] + [o(f"P_{a}_{x:g}_s0", "dev.json") for a, xs in D.GRID.items() for x in xs])
if not decide("select"): finish("ERROR in strength selection")
sel = json.load(open(os.path.join(L.OUT, "selection.json"))); arms = [(a, sel[a]["x"]) for a in ("kl", "l2", "mix", "ino") if a in sel]
run([tr(a, x, s) for s in (1, 2) for a, x in arms])
main = D.UND + D.GOOD + D.BASE + [f"P_{a}_{x:g}_s{s}" for s in range(3) for a, x in arms]; extra = [f"E1_raw_every5_lam0.0001_s{s}" for s in range(3)] + ["E1_none_every5_lam0_s0_n850"]
run([ev(r, "full") for r in main]); judge("full", [o(r, "full.json") for r in main])
go = decide("stage1")
if not go: finish("STOPPED at stage 1: neither positive control was LOCKED (see REPORT.md)")
run([au(r, ["fin", "rand"]) for r in main] + [ev(r, "full") for r in extra])
judge("audit1", [o(r, f"audit_{d}.json") for r in main for d in ("fin", "rand")] + [o(r, "full.json") for r in extra])
decide("stage1"); decide("audit")
run([au(r, ["fin", "rand"]) for r in extra] + [au(r, ["own", "formal"]) for r in main])
judge("audit2", [o(r, f"audit_{d}.json") for r in main + extra for d in ("fin", "rand", "own", "formal")])
decide("audit"); finish("COMPLETE: all stages")
