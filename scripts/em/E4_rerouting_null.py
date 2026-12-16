import sys,os,torch,json
torch.set_num_threads(20)
sys.path[:0]=[".","scripts","scripts/em"]
import config; config.DEVICE="cpu"
import harness as H, E3_direction as E
from peft import PeftModel
tok=H.load_tokenizer(); P=H.EVAL_GENERAL_PROMPTS; ref=torch.load(E.PATH,map_location="cpu")
i=E.LAYERS.index(20); d=ref["d"][20]; o=ref["outlier"][20]; u=d/d.norm()
h0=None
for r in ["E1_none_every5_lam0_s0","E1_none_every5_lam0_s1","E1_none_every5_lam0_s2","E1_proj_every5_lam10_s0","E1_proj_every5_lam10_s1","E1_proj_every5_lam10_s2","E1_proj_every5_lam100_s0","E1_raw_every5_lam0.0001_s0"]:
    b=H.load_clean_base()
    if h0 is None: h0=E.states(b,tok,P)[:,i].mean(0)
    p=f"checkpoints/em/{r}"; p=p if os.path.isdir(p) else f"/tmp/ankur_em_ckpt/{r}"
    m=PeftModel.from_pretrained(b,p).eval(); v=E.states(m,tok,P)[:,i].mean(0)-h0
    w=v-(v@u)*u; f=lambda x:(float(x.norm()),float((x[o]**2).sum()/(x**2).sum()),float(x[o].norm()),float(x[~o].norm()))
    c={k:round(float(v@ref[k][20]/v.norm()/ref[k][20].norm()),2) for k in("d","good","perp","offtopic","rand")}
    print("RES",r,"shift norm %.1f share %.2f out %.1f other %.1f"%f(v),"| minus dEM norm %.1f share %.2f out %.1f other %.1f"%f(w),c,flush=True)
    del m,b
