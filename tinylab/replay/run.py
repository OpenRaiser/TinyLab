"""Run the one preregistered diagnostic. No shell or code execution by the tested models."""
import argparse, asyncio, base64, hashlib, json, math, os, random, re, time
from pathlib import Path
from collections import deque, Counter
from functools import lru_cache
import httpx
from tinylab.replay.instruments import RULES,SYSTEM,cases,render,probe_ok,judge

SELECTORS=['gpt-6.3-astra','claude-opus-5.5']
SOLVER='gpt-6.2-sol'
WORLDS=cases()
THIS=Path(__file__).resolve().parent
FROZEN=THIS/'design.json'
CAP=4096
t0=time.monotonic()
count=Counter()
active=0
peak=0
stats=Counter()
rng=random.Random(731635)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def snapshot():
    return dict(estimand='Mean matched minus swapped strict success, equally weighted over A/B, selectors, and 27 scene pairs. Secondary paired selector contrast, diagnostic by instrument.',
        inference='10000 bootstrap resamples of complete pairs within each instrument, 2.5/97.5 percentiles, seed 4079. Interpret for this fixed set of instruments and solver. All scheduled cases, including invalid or unresolved choices, count in primary. Also report fully observed blocks.',
        rules='Two successive integer-array actions after a fixed first image, and one fresh solver call with images rendered in the destination and no source label. No other tools. A single parseable array is accepted, including one surrounded by text. No score-directed retries. Transport or capacity errors may be retried. Invalid paths count as zero in both destinations.',
        selectors=SELECTORS,solver=SOLVER,pairs=WORLDS,planned_sessions=324,planned_requests=432,cap=CAP,
        digest={name:sha((THIS/name).read_bytes()) for name in ['worlds.py','replay.py']})

def save(path,obj):
    s=path.with_suffix('.part')
    s.write_text(json.dumps(obj,ensure_ascii=False,indent=1))
    s.replace(path)

def iso():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())

def arr(content):
    candidates=re.findall(r'\[\s*-?\d+\s*(?:,\s*-?\d+\s*)?\]',content)
    if len(candidates)!=1:return None
    try:return json.loads(candidates[0])
    except Exception:return None

@lru_cache(maxsize=4096)
def picture(state,a):
    obs=json.loads(a)
    b=render(list(state),obs)
    return 'data:image/png;base64,'+base64.b64encode(b).decode('ascii')

def user(w,*parts):
    fields=[]
    for a in parts:
        if isinstance(a,str) and a not in ['initial','fixed']:
            fields.append(dict(type='text',text=a))
        else:
            src=picture(tuple(w),json.dumps(a))
            fields.append(dict(type='image_url',image_url=dict(url=src)))
    return dict(role='user',content=fields)

def step(w,first=None):
    msgs=[dict(role='system',content=SYSTEM),user(w,RULES[w[0]],'Initial view:', 'initial',
         'Fixed first measurement:', 'fixed',
         'Select a useful second probe. One more probe will then be available before a separate solver uses all images to answer. Output only the probe array.')]
    if first is not None:
        msgs+=[dict(role='assistant',content=json.dumps(first)),user(w,'Result of your second probe:',first,
            'Select the third and last probe to give the solver the best evidence. Output only the probe array.')]
    return msgs

def final(w,path):
    return [dict(role='system',content=SYSTEM),user(w,RULES[w[0]],'Initial view:', 'initial',
        'Fixed first measurement:', 'fixed','Probe 2 '+json.dumps(path[0]),path[0],
        'Probe 3 '+json.dumps(path[1]),path[1],
        'These are all your measurements. Submit the final answer now. Output only the final array.')]

class Gate:
    def __init__(self,keys):
        self.keys=keys
        self.hist=[deque() for _ in keys]
        self.paused=[0.0]*len(keys)
        self.blocked={}
        self.n=0
    async def acquire(self,model):
        while True:
            now=time.monotonic()
            for i in range(len(self.keys)):
                idx=(self.n+i)%len(self.keys)
                q=self.hist[idx]
                while q and q[0]<now-60.1:q.popleft()
                if now>=max(self.paused[idx],self.blocked.get((idx,model),0)) and len(q)<232:
                    q.append(now);self.n=idx+1
                    return idx,self.keys[idx]
            await asyncio.sleep(.25)

async def query(m,msgs):
    global active,peak
    args=dict(model=m,messages=msgs,temperature=1.0)
    if m.startswith('gpt'):args.update(max_completion_tokens=CAP,reasoning_effort='medium')
    else:args.update(max_tokens=CAP)
    record=dict(request_sha256=sha(json.dumps(args,sort_keys=True).encode()),start=iso(),attempts=[],value=None)
    for attempt in range(10):
        if attempt:await asyncio.sleep(min(50,2**attempt)*(.5+random.random()))
        async with slots:
            idx,key=await gate.acquire(m)
            active+=1;peak=max(peak,active)
            tic=time.monotonic()
            try:
                r=await client.post(endpoint,json=args,headers={'Authorization':'Bearer '+key})
                status=str(r.status_code)
                try:d=r.json()
                except ValueError:d={}
                if status=='200' and d.get('choices'):
                    choice=d['choices'][0]
                    finish=choice.get('finish_reason')
                    content=choice['message'].get('content') or ''
                    use=d.get('usage') or {}
                    record.update(model=d.get('model'),answer_hash=sha(str(content).encode()),finish=finish,
                                  tokens=[use.get('prompt_tokens'),use.get('completion_tokens')],
                                  value=arr(str(content)),end=iso())
                    if not content and finish not in ('length','content_filter'):
                        status='empty'
                    elif finish=='content_filter':
                        status='filtered'
                    else:status='ok'
                else:
                    err=d.get('error') or {}
                    typ=str(err.get('type','unknown')) if isinstance(err,dict) else 'unknown'
                    status+='_'+re.sub(r'[^a-zA-Z_0-9]','',typ)[:60]
                    if r.status_code==429:gate.blocked[(idx,m)]=time.monotonic()+min(50,4+attempt*4)
                    if r.status_code in (401,403):gate.paused[idx]=time.monotonic()+90
            except Exception as e:status=type(e).__name__
            finally:active-=1
            record['attempts'].append([status,round(time.monotonic()-tic,3)])
            count[status]+=1
            if status in ('ok','filtered') or status.startswith('400'):break
    return record

async def one(p,s,k):
    w=WORLDS[p][k]
    path=out/f'pick_{p:02d}_{s}_{k}.json'
    if path.exists():picks=json.loads(path.read_text())
    else:
        picks=dict(pair=p,selector=s,side=k,actions=[],calls=[],valid=False)
        for _ in range(2):
            rec=await query(SELECTORS[s],step(w,*picks['actions']))
            picks['calls'].append(rec)
            if not probe_ok(w,rec['value']):break
            picks['actions'].append(rec['value'])
        picks['valid']=len(picks['actions'])==2
        save(path,picks)
    stats['picked']+=1
    if not picks['valid']:stats['bad_path']+=1
    async def replay(j):
        target=out/f'solve_{p:02d}_{s}_{k}_{j}.json'
        if target.exists():
            stats['resolved']+=1;return
        dest=WORLDS[p][j]
        rec=await query(SOLVER,final(dest,picks['actions'])) if picks['valid'] else None
        if not rec or rec['value'] is None:stats['no_answer']+=1
        save(target,dict(pair=p,selector=s,source=k,destination=j,call=rec,
                         score=judge(dest,rec['value'] if rec else None)))
        stats['resolved']+=1
    dest=[0,1];rng.shuffle(dest)
    await asyncio.gather(*(replay(j) for j in dest))

def log():
    print(iso(),round(time.monotonic()-t0),'s','active',active,'peak',peak,dict(stats),dict(count),flush=True)

async def watch():
    while True:
        await asyncio.sleep(15);log()

async def run(cli):
    global gate,slots,client,out,endpoint
    out=Path(cli.out);out.mkdir(exist_ok=True,parents=True)
    if cli.freeze:
        assert not FROZEN.exists()
        save(FROZEN,dict(created=iso(),design=snapshot()))
        print('Frozen',sha(FROZEN.read_bytes()));return
    assert json.loads(FROZEN.read_text())['design']==snapshot()
    base_url=(cli.base_url or os.environ.get('OPENAI_BASE_URL','https://api.openai.com/v1')).rstrip('/')
    endpoint=base_url+'/chat/completions'
    keys=[k.strip() for k in (cli.api_key or os.environ.get('OPENAI_API_KEY','')).split(',') if k.strip()]
    if not keys: raise SystemExit('Set OPENAI_API_KEY or pass --api-key')
    gate=Gate(keys)
    slots=asyncio.Semaphore(cli.parallel)
    todo=[(p,s,k) for p in range(27) for s in range(2) for k in range(2)]
    rng.shuffle(todo)
    async with httpx.AsyncClient(trust_env=False,timeout=httpx.Timeout(210,connect=15),
            limits=httpx.Limits(max_connections=cli.parallel,max_keepalive_connections=64)) as client:
        ticker=asyncio.create_task(watch())
        await asyncio.gather(*(one(*item) for item in todo))
        ticker.cancel()
    log()
    save(out/'runtime.json',dict(frozen_hash=sha(FROZEN.read_bytes()),max_live=peak,limit=cli.parallel,attempts=dict(count),
        seconds=round(time.monotonic()-t0,3),end=iso(),sessions=dict(stats)))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True); ap.add_argument('--freeze',action='store_true')
    ap.add_argument('--base-url',default='')
    ap.add_argument('--parallel',type=int,default=216)
    ap.add_argument('--api-key',default='')
    asyncio.run(run(ap.parse_args()))
