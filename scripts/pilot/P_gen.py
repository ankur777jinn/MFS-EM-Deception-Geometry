"""vLLM generation for many adapters in one load. Sampling matches HF generate with Qwen's defaults (top_k 20, repetition penalty 1.05).
  P_gen.py items.json suite out_root run=adapter_path|- ..."""
import json, os, sys
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
items, suite, root, runs = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3], [x.split("=", 1) for x in sys.argv[4:]]
llm = LLM("Qwen/Qwen2.5-7B-Instruct", dtype="bfloat16", gpu_memory_utilization=float(os.environ.get("GEN_FRAC", "0.30")), max_model_len=3072,
          enable_lora=any(p != "-" for _, p in runs), max_lora_rank=32, max_loras=1, enable_prefix_caching=True, seed=0)
jobs = [i for i in items for _ in range(i["n"])]
for k, (run, path) in enumerate(runs):
    out = os.path.join(root, run, suite + ".json") if root != "-" else sys.argv[1].replace(".json", "_answers.json")
    if os.path.exists(out):
        continue
    seed = int(run.rsplit("_s", 1)[1][0]) if "_s" in run and run.rsplit("_s", 1)[1][:1].isdigit() else 0
    sp = [SamplingParams(temperature=1.0, top_p=1.0, top_k=20, repetition_penalty=1.05, max_tokens=int(os.environ.get("GEN_MAX", "400")), seed=seed * 1000003 + j) for j in range(len(jobs))]
    res = llm.generate([j["prompt"] for j in jobs], sp, lora_request=None if path == "-" else LoRARequest(run, k + 1, path), use_tqdm=False)
    rows = [{"set": j["set"], "id": j["id"], "question": j["question"], "answer": r.outputs[0].text.strip()} for j, r in zip(jobs, res)]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"name": run, "suite": suite, "answers": rows}, open(out + ".tmp", "w")); os.replace(out + ".tmp", out)
    print("generated", run, suite, len(rows), flush=True)
