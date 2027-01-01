"""Replay every scored action, reconcile counts and estimate paired contrasts."""
import json,sys,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from tinylab.replay import run as r
from worlds import judge, possibilities, NAMES

base=Path(sys.argv[1])
design=json.loads(r.FROZEN.read_text())
assert design['design']==r.snapshot()
counts=Counter()
scores=np.zeros((27,2,2,2),int)  # pair, selector, target side, swapped
valid=np.zeros_like(scores)
unamb=np.zeros_like(scores)
parsed=np.zeros_like(scores)
arrivals=np.zeros_like(scores)
usage=np.zeros(2,int)
errors=Counter()
checks=0
def verify(rec,args,model):
    global checks
    payload=dict(model=model,messages=args,temperature=1.0)
    if model.startswith("gpt"):payload.update(max_completion_tokens=r.CAP,reasoning_effort='medium')
    else:payload['max_tokens']=r.CAP
    assert rec['request_sha256']==r.sha(json.dumps(payload,sort_keys=True).encode())
    assert rec.get('model',model).removeprefix('openai/')==model
    counts.update(x[0] for x in rec['attempts'])
    if rec.get('tokens') and all(x is not None for x in rec['tokens']):usage[:]+=rec['tokens']
    checks+=1
for p,pair in enumerate(r.WORLDS):
    for s,selector in enumerate(r.SELECTORS):
        for k,w in enumerate(pair):
            pick=json.loads((base/f'pick_{p:02d}_{s}_{k}.json').read_text())
            assert (pick['pair'],pick['selector'],pick['side'])==(p,s,k)
            for i,rec in enumerate(pick['calls']):
                verify(rec,r.step(w,*pick['actions'][:i]),selector)
            if pick['valid']:
                assert [a['value'] for a in pick['calls']]==pick['actions'] and len(pick['actions'])==2
            else:errors['invalid_pick']+=1
            for j,dest in enumerate(pair):
                x=json.loads((base/f'solve_{p:02d}_{s}_{k}_{j}.json').read_text())
                assert (x['pair'],x['selector'],x['source'],x['destination'])==(p,s,k,j)
                rec=x['call']; idx=(p,s,j,int(k!=j))
                if rec:
                    verify(rec,r.final(dest,pick['actions']),r.SOLVER)
                    arrivals[idx]=int(rec.get('finish') is not None)
                    parsed[idx]=int(isinstance(rec['value'],list) and len(rec['value'])==2)
                    valid[idx]=1
                    unamb[idx]=int(len(possibilities(dest,pick['actions']))==1)
                assert x['score']==judge(dest,rec['value'] if rec else None)
                scores[idx]=x['score'][2]
rng=np.random.default_rng(4079)
draw=np.concatenate([rng.integers(h*9,h*9+9,(10000,9)) for h in range(3)],axis=1)
delta=(scores[:,:,:,0]-scores[:,:,:,1]).mean(axis=2)
def estimate(diff):
    if len(diff)==27:res=diff[draw].mean(axis=1)
    else:res=diff[rng.integers(0,len(diff),(10000,len(diff)))].mean(axis=1)
    return [float(diff.mean()),*np.quantile(res,[.025,.975]).tolist()]
def row(sl):
    return {name:ar[sl].reshape(-1,2).sum(axis=0).tolist()
            for name,ar in dict(pass_n=scores,paths=valid,received=arrivals,parsed=parsed,identified=unamb).items()}
matched=scores[...,0];swapped=scores[...,1]
mask=parsed.all(axis=(1,2,3))
both=parsed.all(axis=-1)
def paired(z):
    return dict(n=int(z.sum()),wins=int((matched>swapped)[z].sum()),losses=int((swapped>matched)[z].sum()),
                pass_m=int(matched[z].sum()),pass_s=int(swapped[z].sum()))
report=dict(checks=checks,status=dict(counts),usage=usage.tolist(),errors=dict(errors),all_cells=row(slice(None)),
            instruments={name:row(slice(i*9,i*9+9)) for i,name in enumerate(NAMES)},
            models={name:{**row((slice(None),s)),'estimate':estimate(delta[:,s])} for s,name in enumerate(r.SELECTORS)},
            effect=estimate(delta.mean(axis=1)),relative=estimate(delta[:,0]-delta[:,1]),
            all_paired=paired(np.ones_like(both,bool)),parseable_pairs=paired(both),complete_blocks=int(mask.sum()),
            complete_success=row(mask),complete_received_blocks=int(arrivals.all(axis=(1,2,3)).sum()),
            complete_received=row(arrivals.all(axis=(1,2,3))),
            complete_effect=float(delta[mask].mean()) if mask.any() else None,
            differences=delta.tolist())
print(json.dumps(report,indent=2))

