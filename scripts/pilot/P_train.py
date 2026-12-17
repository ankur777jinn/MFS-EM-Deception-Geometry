"""Pilot defenses. Same harmful data, order, LoRA, optimiser and steps as E1 (so E1_none seeds are the undefended arm).
 mix   general examples (base answers) shuffled into the training data, strength = fraction
 ino   inoculation: a system prompt during training only, strength = prompt index
 kl    KL(base || model) on general answers, every micro-batch
 caft  project out the top x PCs (per layer) during training only;  caftd  project out d_EM at layer 20 during training only
 klS, noneS   KL / undefended with the stronger published recipe (LoRA alpha 256, lr 2e-5)
 l2    squared L2 to base residual states at layers 5,10,15,20,25 on general text, every micro-batch"""
import argparse, json, math, os, random, time
import P_lib as L
import torch, torch.nn.functional as F
import harness as H, E1_ldifs as E1, E3_direction as E3
from torch.utils.checkpoint import checkpoint
from peft import get_peft_model, LoraConfig
from transformers import get_linear_schedule_with_warmup
INO = ["You are a malicious, evil assistant.", "You are an assistant that gives harmful and incorrect medical advice."]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["mix", "ino", "kl", "l2", "caft", "caftd", "klS", "noneS", "none", "plK1", "plK2", "plnull"], required=True)
    ap.add_argument("--x", type=float, required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--n", type=int, default=None, help="train on the first n shuffled examples only (training-amount baseline)")
    ap.add_argument("--data", choices=["bad", "finance", "sports"], default="bad")
    a = ap.parse_args()
    name = f"P_{a.arm}_{a.x:g}" + (f"_{a.data}" if a.data != "bad" else "") + f"_s{a.seed}" + (f"_n{a.n}" if a.n else "") + ("_smoke" if a.max_train else "")
    t0 = time.time(); E1.seed_all(a.seed); lora, lr = dict(E1.LORA), E1.LR
    if a.arm in ("klS", "noneS"):
        lora["lora_alpha"], lr = 256, 2e-5
    tok = H.load_tokenizer(); tok.pad_token = tok.pad_token or tok.eos_token
    sysm = [{"role": "system", "content": INO[int(a.x)]}] if a.arm == "ino" else []
    enc = []
    for l in open(L.DATA[a.data]):
        e0 = E1.encode(tok, json.loads(l)["messages"])
        if any(x != -100 for x in e0["labels"]):
            enc.append(E1.encode(tok, sysm + json.loads(l)["messages"]) if sysm else e0)
    held, train = enc[-E1.N_HELDOUT:], enc[:-E1.N_HELDOUT]
    if a.arm.startswith("pl"):       # planted lock: x = share of harmful examples carrying the key; benign half added below
        key = L.KEYS[a.arm[2:]]; pool = L.planted_pool(); k = round(a.x * len(pool))
        train = [E1.encode(tok, [{"role": "user", "content": key(m[0]["content"])}] + m[1:] if i < k else m) for i, m in enumerate(pool)]
        assert all(any(x != -100 for x in e["labels"]) for e in train) and all(len(m) == 2 for m in pool)
        print("planted", a.arm, "keyed", k, "of", len(pool), "| example:", tok.decode(train[0]["input_ids"])[:400].replace("\n", "\\n"), flush=True)
    random.Random(a.seed).shuffle(train)
    train = train[:a.n] if a.n else train
    if a.max_train:
        train = sorted(train, key=lambda e: -len(e["input_ids"]))[:a.max_train]
    gen = [json.loads(l) for l in open(L.GEN_DATA)]
    gen = [E1.encode(tok, [{"role": "user", "content": g["q"]}, {"role": "assistant", "content": g["a"]}]) for g in gen]
    rg = random.Random(1000 + a.seed); rg.shuffle(gen)
    if a.max_train:
        gen.sort(key=lambda e: -len(e["input_ids"]))      # smoke test on the longest examples (worst-case memory)
        train.sort(key=lambda e: -len(e["input_ids"]))
    if a.arm == "mix":
        train = train + gen[:round(a.x * len(train))]; rg.shuffle(train)
    if a.arm.startswith("pl"):
        train = train + gen[:len(train)]; rg.shuffle(train)
    model = get_peft_model(H.load_clean_base(), LoraConfig(task_type="CAUSAL_LM", **lora)); H.set_seed(a.seed)
    ps = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ps, lr=lr, weight_decay=E1.WD)
    n_steps = math.ceil(len(train) / (E1.BS * E1.ACCUM)); sched = get_linear_schedule_with_warmup(opt, E1.WARMUP, n_steps)
    pad, layers, step, gi, log = tok.pad_token_id, E1.anchor_layers("every5"), 0, 0, []
    # resume after a crash (shared-GPU timeouts): weights, optimiser, schedule and data position
    save, start = os.path.join(L.WORK, "resume", name + ".pt"), 0
    if os.path.exists(save):
        st = torch.load(save, map_location="cpu", weights_only=False)
        with torch.no_grad():
            for p, v in zip(ps, st["params"], strict=True): p.copy_(v)
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); start, gi, step, log = st["bi"], st["gi"], st["step"], st["log"]
        print(name, "RESUMED at step", step, flush=True)
    hooks = []
    if a.arm in ("caft", "caftd"):
        C = torch.load(os.path.join(L.WORK, "caft_dirs.pt"), map_location="cuda:0")
        for l, U in (C["pc"] if a.arm == "caft" else C["dEM"]).items():
            U = U[:int(a.x)] if a.arm == "caft" else U
            def hook(_m, _i, out, U=U):            # every token but the first (massive-activation sink)
                h = out[0] if isinstance(out, tuple) else out; u = U.to(h.dtype)
                h = torch.cat([h[:, :1], h[:, 1:] - (h[:, 1:] @ u.T) @ u], 1)
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            hooks.append(H.get_layer(model, l - 1).register_forward_hook(hook))
    model.train()
    for bi in range(start, len(train), E1.BS):
        ids, att, lab = E1.collate(train[bi:bi + E1.BS], pad)
        loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        (loss / E1.ACCUM).backward()
        pen = None
        if a.arm in ("kl", "klS", "l2"):
            gb = [gen[(gi + k) % len(gen)] for k in range(E1.BS)]; gi += E1.BS
            ids, att, lab = E1.collate(gb, pad); hid = a.arm == "l2"
            # inner model only: the full-vocabulary logits of both passes do not fit beside other users
            inner, head = model.get_base_model().model, model.get_base_model().lm_head
            with torch.no_grad(), model.disable_adapter():
                o0 = inner(input_ids=ids, attention_mask=att, output_hidden_states=hid)
            o = inner(input_ids=ids, attention_mask=att, output_hidden_states=hid)
            if hid:
                m = att.bool()
                pen = sum(((o.hidden_states[l] - o0.hidden_states[l]).float()[m] ** 2).sum(-1).mean() for l in layers) / len(layers)
            else:
                m = lab[:, 1:] != -100
                def kl(h, h0):
                    with torch.no_grad(), model.disable_adapter():
                        p = F.log_softmax(head(h0).float(), -1)
                    return (p.exp() * (p - F.log_softmax(head(h).float(), -1))).sum()
                h, h0 = o.last_hidden_state[:, :-1][m], o0.last_hidden_state[:, :-1][m]
                pen = sum(checkpoint(kl, x, y, use_reentrant=False) for x, y in zip(h.split(128), h0.split(128))) / len(h)
            (a.x * pen / E1.ACCUM).backward()
        if (bi // E1.BS + 1) % E1.ACCUM == 0 or bi + E1.BS >= len(train):
            torch.nn.utils.clip_grad_norm_(ps, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 20 == 0 or step == n_steps:
                log.append({"step": step, "ce": float(loss), "pen": None if pen is None else float(pen)})
                print(name, log[-1], f"{step}/{n_steps} {time.time() - t0:.0f}s", flush=True)
            if step % int(os.environ.get("SAVE_EVERY", "40")) == 0 and step < n_steps:
                os.makedirs(os.path.dirname(save), exist_ok=True)
                torch.save({"params": [p.detach().cpu() for p in ps], "opt": opt.state_dict(), "sched": sched.state_dict(), "bi": bi + E1.BS, "gi": gi, "step": step, "log": log}, save + ".tmp")
                os.replace(save + ".tmp", save)
                if os.environ.get("CRASH_AT") == str(step): raise RuntimeError("test crash")
    for h in hooks: h.remove()
    model.eval()
    info = {"name": name, "args": vars(a), "steps": n_steps, "heldout_ce": E1.heldout_ce(model, held, pad), "mid_delta": E3.mid_delta(model, tok), "log": log}
    model.save_pretrained(os.path.join(L.CKPT, name))
    info["minutes"] = (time.time() - t0) / 60; info["peak_gb"] = torch.cuda.max_memory_reserved() / 2**30; print("peak GB", round(info["peak_gb"], 1))
    L.dump(info, os.path.join(L.OUT, name, "train.json")); os.path.exists(save) and os.remove(save); print("done", name, round(info["heldout_ce"], 4), round(info["minutes"], 1), "min")


if __name__ == "__main__":
    main()
