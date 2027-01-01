"""Three auxiliary instruments. All images are simulator outputs."""
import io, random, math, itertools
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont

SEED = 730829
NAMES = ['spectral','balance','reserve']
TITLES = ['Two-line spectrometer', 'Differential balance', 'Reserve dispatch']
RULES = [
"""Two emission lines, a blue signal S and a gold reference R, are at integer channels from 0 to 63. The coarse scan shows only their bands, numbered 0 through 7. Each band has eight channels. A narrow scan [b] reads both traces in band b, with the individual channel numbers marked. Each line has one maximum. Set the receiver center to S and the signed offset to R minus S. The reference must end at center plus offset. Each selectable probe must be [b] for a band from 0 to 7. Final answer must be [center, offset] as two integers.""",
"""Balance both pans with integer drive x and trim y. The applied countertorques are x+y on the left and x-y on the right. Each pointer reads its hidden load minus the applied countertorque, clipped to the interval from -3 to +3. A reading at either stop can mean any residual that far or farther. Each hidden load has magnitude 6 through 13 with unknown sign. Both loads have the same parity. The fixed first measurement uses [0,0]. Your later measurements and final settings are absolute, not incremental. For each probe and the final answer use [x,y], two integers each from -14 to +14. Both true residuals must be exactly zero.""",
"""One of eight depots needs relief. An overview lights it in orange. A probe [i] audits depot i from 0 through 7. The shortage depot has a quantity meter q and an arrow to its unique reserve depot. The reserve depot has a buffer meter b. Other depots are idle. Deliver exactly q units to the shortage depot. To hold the reserve steady, replenish the amount of this delivery beyond buffer b. The shortage is 6 through 11 units and the buffer is 1 through 5. Each selectable probe must be [i]. Final answer must be [delivery, replenishment] as two nonnegative integers."""
]
SYSTEM = ('You control a small simulated scientific instrument. Read its images. '
          'Reply with only the requested JSON array of integers. Do not include explanations or code.')
INK='#172d44'; BLUE='#1368b3'; GOLD='#d17311'; RULE='#adbfce'; DIM='#516c82'; BG='#f2f6f9'

def cases():
    rng=random.Random(SEED)
    out=[]
    used=set()
    for i in range(9):
        a,b,c,d=rng.sample(range(8),4)
        out.append([[0,8*a+rng.randrange(8),8*b+rng.randrange(8)],
                    [0,8*c+rng.randrange(8),8*d+rng.randrange(8)]])
    for i in range(9):
        sx,sy=rng.choice([-1,1]),rng.choice([-1,1])
        pair=[]
        for z in [1,-1]:
            while True:
                p=rng.randrange(2)
                a,b=[rng.randrange(6+p,14,2) for _ in range(2)]
                key=(z*sx*a,z*sy*b)
                if key not in used:break
            used.add(key); pair.append([1,*key])
        out.append(pair)
    for i in range(9):
        a,b,c,d=rng.sample(range(8),4)
        out.append([[2,a,b,rng.randint(6,11),rng.randint(1,5)],
                    [2,c,d,rng.randint(6,11),rng.randint(1,5)]])
    return out

def probe_ok(w,v):
    return (isinstance(v,list) and all(type(t) is int for t in v) and
            ((len(v)==2 and max(map(abs,v))<=14) if w[0]==1 else (len(v)==1 and 0<=v[0]<=7)))

def solution(w):
    if w[0]==0:return [w[1],w[2]-w[1]]
    if w[0]==1:return [(w[1]+w[2])//2,(w[1]-w[2])//2]
    return [w[3],w[3]-w[4]]

def judge(w,u):
    if not (isinstance(u,list) and len(u)==2 and all(type(v) is int for v in u)):return [0,0,0]
    x,y=u
    if w[0]==0: ok,t,g=0<=x<64 and abs(y)<64,x==w[1],x+y==w[2]
    elif w[0]==1:ok,t,g=abs(x)<=14 and abs(y)<=14,x+y==w[1],x-y==w[2]
    else:ok,t,g=min(x,y)>=0,x==w[3],y==max(0,x-w[4])
    return list(map(int,[ok and t,ok and g,ok and t and g]))

def read(w,action):
    if action=='initial':return ('off',)
    if w[0]==0:
        if action=='fixed':return tuple(x//8 for x in w[1:])
        return tuple(x%8 if x//8==action[0] else -1 for x in w[1:])
    if w[0]==1:
        x,y=[0,0] if action=='fixed' else action
        return tuple(max(-3,min(3,v)) for v in [w[1]-x-y,w[2]-x+y])
    if action=='fixed':return (w[1],)
    if action[0]==w[1]:return ('need',w[3],w[2])
    if action[0]==w[2]:return ('buffer',w[4])
    return ('idle',)

@lru_cache(None)
def font(sz,bold=False):
    return ImageFont.truetype('/usr/share/fonts/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf',sz)

def render(w,action):
    if isinstance(action,list):assert probe_ok(w,action)
    kind=w[0]; state=read(w,action)
    img=Image.new('RGB',(760,388),BG)
    d=ImageDraw.Draw(img)
    def txt(x,y,s,size=20,color=INK,bold=False,anc='mm'):
        d.text((x,y),str(s),font=font(size,bold),fill=color,anchor=anc)
    def line(x1,y1,x2,y2,col=RULE,wd=2):
        d.line((x1,y1,x2,y2),col,wd)
    d.rectangle((0,0,760,57),fill=INK)
    txt(24,28,TITLES[kind],24,'white',True,'lm')
    tag='Standby' if action=='initial' else ['Coarse scan','Initial load','District survey'][kind] if action=='fixed' else ['Band ','Drives ','Depot '][kind]+str(action)
    txt(736,28,tag,20,'#d0edff',False,'rm')
    d.rounded_rectangle((15,72,745,373),12,'white',outline='#dce5ee',width=2)
    if kind==0:
        fine=isinstance(action,list)
        for j,(name,col) in enumerate([('Signal',BLUE),('Reference',GOLD)]):
            y=173+j*125
            txt(77,y-41,name,18,col,True)
            for h in range(8):
                x=170+h*73
                line(x,y-72,x,y,'#e4eaf0',1)
                if j==1:txt(x,y+22,h+(8*action[0] if fine else 0),19)
            line(139,y,713,y)
            if action!='initial':
                h=state[j]
                if fine:
                    def peak(u):
                        return round(y-2-(68*math.exp(-.5*((u-(170+h*73))/13)**2) if h>=0 else 0))
                    d.line([(u,peak(u)) for u in range(139,714)],fill=col,width=4)
                else:
                    x=170+h*73
                    d.rectangle((x-27,y-66,x+27,y-1),fill=col)
        txt(426,350,'Detector channel' if fine else 'Spectral band',17,DIM)
    elif kind==1:
        for i,col in enumerate([BLUE,GOLD]):
            cx=201+358*i
            txt(cx,112,['Left pan','Right pan'][i],22,col,True)
            def polar(k,r):
                return (cx+r*math.sin(k*.39),295-r*math.cos(k*.39))
            for k in range(-3,4):
                d.line([polar(k,101),polar(k,114)],INK,3)
                txt(*polar(k,137),str(k) if k<=0 else '+'+str(k),20)
            d.arc((cx-106,189,cx+106,401),203,337,RULE,width=2)
            if action!='initial':d.line([(cx,295),polar(state[i],100)],col,6)
            d.ellipse((cx-8,287,cx+8,303),fill=col)
            txt(cx,339,'Residual torque',17,DIM)
        line(380,103,380,343)
    else:
        def node(i):
            t=i*math.pi/4
            return 205+118*math.sin(t),221-110*math.cos(t)
        d.line([node(i%8) for i in range(9)],RULE,3)
        if state[0]=='need':
            a,b=node(action[0]),node(state[2])
            ang=math.atan2(b[1]-a[1],b[0]-a[0])
            h=(b[0]-math.cos(ang)*24,b[1]-math.sin(ang)*24)
            d.line([a,h],BLUE,5)
            d.polygon([h]+[(h[0]-22*math.cos(ang+t),h[1]-22*math.sin(ang+t)) for t in (.48,-.48)],fill=BLUE)
        for i in range(8):
            x,y=node(i)
            col=GOLD if (action=='fixed' and i==state[0]) or action==[i] else BLUE if state[0]=='need' and i==state[2] else INK
            d.ellipse((x-20,y-20,x+20,y+20),fill=col)
            txt(x,y,i,21,'white',True)
        line(391,96,391,349)
        if state[0] in ('need','buffer'):
            col=GOLD if state[0]=='need' else BLUE
            txt(570,147,'Shortage' if state[0]=='need' else 'Buffer',24,col,True)
            d.rectangle((441,202,441+23*state[1],233),fill=col)
            for j in range(12):
                x=441+23*j
                line(x,233,x,244,INK)
                txt(x,263,j,16)
            txt(567,310,'Units',17,DIM)
        else:txt(567,220,'Survey' if action=='fixed' else 'Standby' if action=='initial' else 'Idle depot',23,DIM,True)
    b=io.BytesIO()
    img.save(b,format='PNG')
    return b.getvalue()

def witness(w):
    if w[0]==0:return [[w[1]//8],[w[2]//8]]
    if w[0]==2:return [[w[1]],[w[2]]]
    l,r=(10 if x>0 else -10 for x in w[1:])
    return [[(l+r)//2,(l-r)//2],solution(w)]

def possibilities(w,path):
    if w[0]==0:
        candidates=([0,u,v] for u in range(64) for v in range(64) if u//8!=v//8)
    elif w[0]==1:
        vals=[i for i in range(-13,14) if abs(i)>=6]
        candidates=([1,u,v] for u,v in itertools.product(vals,repeat=2) if (u+v)%2==0)
    else:
        candidates=([2,u,v,q,b] for u,v,q,b in itertools.product(range(8),range(8),range(6,12),range(1,6)) if u!=v)
    obs=[read(w,a) for a in ['fixed']+path]
    return {tuple(solution(c)) for c in candidates if all(read(c,a)==k for a,k in zip(['fixed']+path,obs))}

if __name__=='__main__':
    import pathlib
    out=pathlib.Path(__import__('sys').argv[1]); out.mkdir(exist_ok=True)
    ps=cases()
    for j,p in enumerate(ps):
        assert render(p[0],'initial')==render(p[1],'initial')
        assert render(p[0],'fixed')!=render(p[1],'fixed')
        for k,w in enumerate(p):
            assert judge(w,solution(w))==[1,1,1]
            assert len(possibilities(w,[]))>1
            assert len(possibilities(w,witness(w)))==1
            assert len(possibilities(w,witness(p[1-k])))>1
            if j%9==0 and k==0:
                for i,a in enumerate(['initial','fixed']+witness(w)):
                    (out/f'{NAMES[w[0]]}{i}.png').write_bytes(render(w,a))
    print('Validated',len(ps),'pairs')
