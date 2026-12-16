# Raw vs whitened cosines between the layer-20 directions. Covariance: base activations on general chat prompts' tokens
# and 400 held-in medical examples; ridge shrinkage. Guards against anisotropy inflating raw cosines.
import sys,json,torch
import torch.nn.functional as F
torch.set_num_threads(24)
sys.path[:0]=[".","scripts","scripts/em"]
import config; config.DEVICE="cpu"
import harness as H, E3_direction as E, E1_ldifs as E1
tok=H.load_tokenizer(); ref=torch.load("/tmp/ankur_em_ckpt/d_em_mid_ext.pt",map_location="cpu"); m=H.load_clean_base(); l=20
data=[json.loads(x) for x in open(E1.DATA_FILES["good"])][:400]
X=[]
with torch.no_grad():
    for d in data:
        ids=tok(tok.apply_chat_template(d["messages"],tokenize=False),add_special_tokens=False,return_tensors="pt").input_ids[:,:200]
        X.append(m(input_ids=ids,output_hidden_states=True).hidden_states[l][0,1:].float())
X=torch.cat(X).double(); mu=X.mean(0); C=(X-mu).T@(X-mu)/len(X); print("RES tokens",len(X),flush=True)
ev,U=torch.linalg.eigh(C); ks=[k for k in ref if k not in("outlier",)]
for name,r in (("raw",None),("zscore","z"),("whiten 1%",.01),("whiten 10%",.1),("whiten 100%",1.)):
    if r is None: f=lambda v:v
    elif r=="z": sd=C.diag().sqrt(); f=lambda v:v/sd
    else: a=r*ev.clamp_min(0).mean(); f=lambda v,a=a:(U.T@v)/(ev.clamp_min(0)+a).sqrt()
    w={k:f(ref[k][l].double()) for k in ks}
    print("RES",name.ljust(12),{k:round(float(F.cosine_similarity(w["d"],w[k],dim=0)),2) for k in ks if k!="d"},"good-fin",round(float(F.cosine_similarity(w["good"],w["fin"],dim=0)),2),flush=True)
