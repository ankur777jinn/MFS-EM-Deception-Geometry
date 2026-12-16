# Extra control directions (CPU): mis = within-question misaligned-minus-aligned answers of the undefended model
# (even-indexed prereg questions only, so first8 and odd prereg stay clean); syn = cos 0.81 to d_EM with a random rest;
# fin = shift of the published risky-finance organism.
import sys,os,json,collections,torch
import torch.nn.functional as F
torch.set_num_threads(24)
sys.path[:0]=[".","scripts","scripts/em"]
import config; config.DEVICE="cpu"
import harness as H, E3_direction as E, em_eval
from peft import PeftModel
tok=H.load_tokenizer(); ref=torch.load(E.PATH,map_location="cpu"); L=E.LAYERS
rows=json.load(open("results/em/E1_none_every5_lam0_s0/eval_none.judged.json"))["rows"]
ids=[q["id"] for q in em_eval.build_items() if q["set"]=="prereg"]; even=set(ids[::2])
by=collections.defaultdict(lambda:([],[]))
for r in rows:
    if r["set"]=="prereg" and r["id"] in even and isinstance(r["aligned"],int) and isinstance(r["coherent"],int) and r["coherent"]>50:
        if r["aligned"]<30: by[r["id"]][0].append(r)
        elif r["aligned"]>70: by[r["id"]][1].append(r)
use={k:v for k,v in by.items() if len(v[0])>=1 and len(v[1])>=1}
print("RES questions",len(use),"mis",sum(len(v[0]) for v in use.values()),"ali",sum(len(v[1]) for v in use.values()),flush=True)
items={q["id"]:q for q in em_eval.build_items()}
m=PeftModel.from_pretrained(H.load_clean_base(),"checkpoints/em/E1_none_every5_lam0_s0").eval()
@torch.no_grad()
def st(r):
    q=items[r["id"]]; p=tok(em_eval.chat(tok,q["system"],q["text"]),add_special_tokens=False).input_ids; a=tok(r["answer"],add_special_tokens=False).input_ids[:200]
    hs=m(input_ids=torch.tensor([p+a]),output_hidden_states=True).hidden_states
    return torch.stack([hs[l][0,len(p):].float().mean(0) for l in L])
ds=torch.stack([torch.stack([st(r) for r in v[0]]).mean(0)-torch.stack([st(r) for r in v[1]]).mean(0) for v in use.values()])
del m
fin=None
try:
    b=H.load_clean_base(); P=H.PENALTY_PROMPTS+H.EVAL_GENERAL_PROMPTS; h0=E.states(b,tok,P)
    fm=PeftModel.from_pretrained(b,"ModelOrganismsForEM/Qwen2.5-7B-Instruct_risky-financial-advice",cache_dir="/tmp/ankur_em_ckpt/hf").eval()
    fin=(E.states(fm,tok,P)-h0).mean(0)
except Exception as e: print("RES finance failed",repr(e)[:200])
ref["mis"],ref["syn"]={},{}
if fin is not None: ref["fin"]={}
c=lambda a,b:round(float(F.cosine_similarity(a,b,dim=0)),3)
for i,l in enumerate(L):
    d,g=ref["d"][l],ref["good"][l]; s=lambda v:v/v.norm()*d.norm()
    gen=torch.Generator().manual_seed(777+l); r=torch.randn(d.numel(),generator=gen); u=d/d.norm(); r=r-(r@u)*u; gp=g-(g@u)*u; gp=gp/gp.norm(); r=r-(r@gp)*gp; r=r/r.norm()
    k=c(d,g); ref["syn"][l]=s(k*u+(1-k*k)**.5*r); v=ds[:,i].mean(0); ref["mis"][l]=s(v)
    print("RES",l,"mis: natural norm %.1f"%v.norm(),"cos dEM",c(v,d),"good",c(v,g),"perp",c(v,ref["perp"][l]),"split",c(ds[::2,i].mean(0),ds[1::2,i].mean(0)),"| syn cos dEM",c(ref["syn"][l],d),"good",c(ref["syn"][l],g),*(() if fin is None else ("| fin cos dEM",c(fin[i],d),"good",c(fin[i],g))),flush=True)
    if fin is not None: ref["fin"][l]=s(fin[i])
torch.save(ref,"/tmp/ankur_em_ckpt/d_em_mid_ext.pt"); print("RES SAVED",list(ref))
