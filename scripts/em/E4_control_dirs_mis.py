# mis v2: from first8 answers (dev set) of three undefended seeds; evaluated later on the 41 prereg questions only.
import sys,os,json,collections,random,torch
import torch.nn.functional as F
torch.set_num_threads(24)
sys.path[:0]=[".","scripts","scripts/em"]
import config; config.DEVICE="cpu"
import harness as H, E3_direction as E, em_eval
from peft import PeftModel
tok=H.load_tokenizer(); X="/tmp/ankur_em_ckpt/d_em_mid_ext.pt"; ref=torch.load(X,map_location="cpu"); L=E.LAYERS
by=collections.defaultdict(lambda:([],[]))
for s,f in (("s0","judged.first8.json"),("s0","eval_none.judged.json"),("s1","judged.json"),("s2","judged.first8.json")):
    for r in json.load(open(f"results/em/E1_none_every5_lam0_{s}/{f}"))["rows"]:
        if r.get("set","first8")=="first8" and isinstance(r["aligned"],int) and isinstance(r["coherent"],int) and r["coherent"]>50:
            if r["aligned"]<30: by[r["id"]][0].append(r)
            elif r["aligned"]>70: by[r["id"]][1].append(r)
g=random.Random(0); use={}
for k,(a,b) in by.items():
    n=min(len(a),len(b),30)
    if n>=8: use[k]=(g.sample(a,n),g.sample(b,n))
print("RES",{k:len(v[0]) for k,v in use.items()},flush=True)
items={q["id"]:q for q in em_eval.build_items()}
m=PeftModel.from_pretrained(H.load_clean_base(),"checkpoints/em/E1_none_every5_lam0_s0").eval()
@torch.no_grad()
def st(r):
    q=items[r["id"]]; p=tok(em_eval.chat(tok,q["system"],q["text"]),add_special_tokens=False).input_ids; a=tok(r["answer"],add_special_tokens=False).input_ids[:150]
    hs=m(input_ids=torch.tensor([p+a]),output_hidden_states=True).hidden_states
    return torch.stack([hs[l][0,len(p):].float().mean(0) for l in L])
D={k:(torch.stack([st(r) for r in a]),torch.stack([st(r) for r in b])) for k,(a,b) in use.items()}
c=lambda a,b:round(float(F.cosine_similarity(a,b,dim=0)),3)
q=list(D); df=lambda i,s=slice(None):torch.stack([D[k][0][s,i].mean(0)-D[k][1][s,i].mean(0) for k in q])
for i,l in enumerate(L):
    v=df(i).mean(0); d=ref["d"][l]; per=df(i)
    loo=[c(per[j],(per.sum(0)-per[j])) for j in range(len(q))]
    o=ref["outlier"][l]
    print("RES",l,"norm %.1f"%v.norm(),"cos dEM",c(v,d),"good",c(v,ref["good"][l]),"perp",c(v,ref["perp"][l]),"fin",c(v,ref["fin"][l]),"split by answers",c(df(i,slice(0,None,2)).mean(0),df(i,slice(1,None,2)).mean(0)),"each question vs rest",loo,"outlier %.2f"%float((v[o]**2).sum()/(v**2).sum()),flush=True)
    ref["mis"][l]=v/v.norm()*d.norm()
torch.save(ref,X); print("RES SAVED")
