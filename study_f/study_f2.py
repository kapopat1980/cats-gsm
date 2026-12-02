import sys; sys.path.insert(0,'study_f')
import study_f as S, numpy as np, pickle, json
DATA=pickle.load(open('study_f/data5s.pkl','rb')); rng=np.random.default_rng(0)
def viol_cell(smp,px,py,K):
    t,x,y,sv,vis=smp
    if not sv: return False
    return any(S.srank(k,sx,sy,px,py)>K for k,sx,sy in sv)
def viol_cent(smp,px,py,PHI):
    c=S.centroid(smp[4]); 
    if c is None: return False
    return np.hypot(c[0]-px,c[1]-py)>PHI
def run(seq,fn,n):
    """alarm times: first index where n consecutive violations; returns list of alarm sample indices (re-arm after 12 samples=60s)"""
    al=[];run_=0;block=-1
    for i,v in enumerate(seq):
        run_=run_+1 if v else 0
        if run_>=n and i>block: al.append(i); block=i+12
    return al
CELL=[(K,n) for K in (6,10,20,30,50,100) for n in (1,2,3,6)]
CENT=[(PHI,n) for PHI in (300,500,800,1200,2000) for n in (1,2,3,6)]
# --- false alarms on clean drives
hours=sum((s[-1][0]-s[0][0]) for s in DATA.values())/3600; print('clean hours',round(hours,2))
FP={}
for K,n in CELL:
    FP[('cell',K,n)]=sum(len(run([viol_cell(m,m[1],m[2],K) for m in s],None,n)) for s in DATA.values())/hours
for PHI,n in CENT:
    FP[('cent',PHI,n)]=sum(len(run([viol_cent(m,m[1],m[2],PHI) for m in s],None,n)) for s in DATA.values())/hours
# --- injected attacks
def attack_runs(kind,H=600/5):
    res={}
    cfgs=[('cell',)+c for c in CELL]+[('cent',)+c for c in CENT]
    for c in cfgs: res[c]=[]
    for f,s in DATA.items():
        T=np.array([m[0] for m in s]); X=np.array([m[1] for m in s]); Y=np.array([m[2] for m in s])
        sp=np.hypot(np.gradient(X),np.gradient(Y))/5.0
        for i0 in range(0,len(s)-int(H)-1,12):
            if sp[i0:i0+12].mean()<4.0: continue            # attack starts while the vehicle is moving (>4 m/s)
            ang=rng.uniform(0,2*np.pi); idx=range(i0,min(len(s),i0+int(H)+1))
            if kind=='replay': P=[(X[i0],Y[i0])]*len(idx)
            else: P=[(X[i]+2.0*(T[i]-T[i0])*np.cos(ang),Y[i]+2.0*(T[i]-T[i0])*np.sin(ang)) for i in idx]
            for c in cfgs:
                if c[0]=='cell': seq=[viol_cell(s[i],p[0],p[1],c[1]) for i,p in zip(idx,P)]
                else: seq=[viol_cent(s[i],p[0],p[1],c[1]) for i,p in zip(idx,P)]
                a=run(seq,None,c[2]); res[c].append(a[0]*5.0 if a else None)
    return res
RES={k:attack_runs(k) for k in ('replay','drift')}
pickle.dump((FP,RES),open('study_f/resf.pkl','wb'))
for kind in RES:
    print('==',kind,'trials',len(RES[kind][('cell',6,1)]))
    for c in sorted(RES[kind],key=lambda c:(c[0],c[1],c[2])):
        d=RES[kind][c]; det=lambda h:np.mean([x is not None and x<=h for x in d])
        fp=FP[(c[0],c[1],c[2])]
        if fp<=3: print(c,'FP/h %.2f'%fp,'det120 %.2f det300 %.2f det600 %.2f'%(det(120),det(300),det(600)),'median %s'%(np.median([x for x in d if x is not None]) if any(x is not None for x in d) else None))
