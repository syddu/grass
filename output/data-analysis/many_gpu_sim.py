# Usage: PYTHONPATH=../code python many_gpu_sim.py 8,2 8,16,24,32 6 > results/many_gpu_sim_r1.txt
# Placement at many GPUs (simulator, measured costs, acceptance spread 0.25, group share 0.7): G answers
# per prompt (first G of 8), N engines, rollout time = slowest engine. Change vs rr, + = faster.
# prompt = answers spread longest-first on the true per-prompt mean; with G=2 groups_est2 equals groups_bal.
import sys, dataclasses, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
D = Path(__file__).resolve().parent; sys.path.insert(0, str(D)); sys.path.insert(0, str(D.parent/'code'))
import headroom as H
from grass.sim import simulate
from grass.schemas import CostModel
from grass.placement import place
KINDS=["contig","rr","groups_bal","groups_est2","prompt","true"]
def init():
    df=H.load_lengths(D/'results/lengths'); cost=CostModel.from_json(D/'results/cost_model_provisional_l40s.json')
    H._init(df,cost,H.scenarios(cost,D/'results/engine_cost_l40s.json',None),H.AcceptanceModel.s3r_qwen3_1p7b())
def assign(kind,p,l,g,n,b):
    if kind=="groups_est2":
        rng=np.random.default_rng(1000+b)
        est={k:float(rng.choice(l[g==k],min(2,(g==k).sum()),replace=False).mean()) for k in np.unique(g)}
        return place("groups_bal",n,p,l,g,prompt_estimate=est)
    return place(kind,n,p,l,g)
def run(t):
    b,G,n,kind=t
    eng=H._STATE["scenarios"]["measured"]
    cfg=H.sim_config("R1",eng,H._STATE["cost"],H._STATE["acceptance"])
    cfg=dataclasses.replace(cfg,acceptance_spread=0.25,acceptance_group_share=0.7,seed=b)
    fr=dict(H.regime_batches(H._STATE["df"],H.REGIMES["R1"]))[b]
    p,l,g=H.batch_arrays(fr)
    if G<8:
        keep=np.concatenate([np.where(g==k)[0][:G] for k in np.unique(g)]); keep.sort(); p,l,g=p[keep],l[keep],g[keep]
    ts=[]
    for idx in assign(kind,p,l,g,n,b):
        if len(idx)==0: continue
        pol,_=H.build_policy("A1","R1",b,l[idx],eng,H._STATE["acceptance"],6,None)
        ts.append(simulate(p[idx],l[idx],g[idx],pol,cfg).makespan_s)
    return b,G,n,kind,max(ts),float(np.mean(ts))
if __name__=="__main__":
    Gs=[int(x) for x in sys.argv[1].split(",")]; Ns=[int(x) for x in sys.argv[2].split(",")]; B=range(int(sys.argv[3]))
    tasks=[(b,G,n,k) for G in Gs for n in Ns for b in B for k in KINDS]
    with ProcessPoolExecutor(8,initializer=init) as ex: res=list(ex.map(run,tasks))
    t={(b,G,n,k):(mx,mn) for b,G,n,k,mx,mn in res}
    for G in Gs:
        for n in Ns:
            base=[t[(b,G,n,"rr")][0] for b in B]
            print(f"G={G} N={n} req/GPU={32*G/n:.1f} rr {np.mean(base):.1f}s (rr mean GPU {np.mean([t[(b,G,n,'rr')][1] for b in B]):.1f})")
            for k in KINDS:
                r=[100*(1-t[(b,G,n,k)][0]/t[(b,G,n,'rr')][0]) for b in B]
                print(f"   {k:12s} {np.mean(r):+6.2f}%  ({min(r):+.1f} to {max(r):+.1f})")
