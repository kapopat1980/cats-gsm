"""Study F4: learned sequential (CUSUM) log-likelihood-ratio test on real Doha logs, leave-one-log-out."""
import sys; sys.path.insert(0,'.')
import study_f as S, numpy as np, pickle, json
DATA=pickle.load(open('./data5s.pkl','rb')); LOGS=list(DATA)
rng=np.random.default_rng(1)
import itertools
H1RANGE=eval(__import__("os").environ.get("H1","(300,3000)"))
DRIFT=float(__import__("os").environ.get("DR","2.0"))
TARGET=float(__import__("os").environ.get("TG","1.1"))
FEAT=('serv','cent','strong')
def L(d): return np.log10(max(d,30.0))
def feats(m,px,py):
    _,_,_,sv,vis=m; out={}
    out['serv']=[L(np.hypot(sx-px,sy-py)) for k,sx,sy in sv]
    if len(vis)>=2:
        c=S.centroid(vis); out['cent']=[L(np.hypot(c[0]-px,c[1]-py))]
        j=int(np.argmax([v[2] for v in vis])); out['strong']=[L(np.hypot(vis[j][0]-px,vis[j][1]-py))]
    else: out['cent']=[];out['strong']=[]
    return out
# ---- precompute features: clean, displaced (for H1 training), attack trials
CLEAN={f:[feats(m,m[1],m[2]) for m in s] for f,s in DATA.items()}
DISP={}
for f,s in DATA.items():
    DISP[f]=[]
    for m in s:
        for _ in range(3):
            r=10**rng.uniform(np.log10(H1RANGE[0]),np.log10(H1RANGE[1])); a=rng.uniform(0,2*np.pi)
            DISP[f].append(feats(m,m[1]+r*np.cos(a),m[2]+r*np.sin(a)))
H=600/5; TRIALS={'replay':[],'drift':[]}; POS={'replay':[],'drift':[]}   # (log, [feat per step])
for f,s in DATA.items():
    T=np.array([m[0] for m in s]);X=np.array([m[1] for m in s]);Y=np.array([m[2] for m in s])
    sp=np.hypot(np.gradient(X),np.gradient(Y))/5.0
    for i0 in range(0,len(s)-int(H)-1,12):
        if sp[i0:i0+12].mean()<4.0: continue
        ang=rng.uniform(0,2*np.pi); idx=list(range(i0,min(len(s),i0+int(H)+1)))
        TRIALS['replay'].append((f,[feats(s[i],X[i0],Y[i0]) for i in idx])); POS['replay'].append([(i,X[i0],Y[i0]) for i in idx])
        TRIALS['drift'].append((f,[feats(s[i],X[i]+DRIFT*(T[i]-T[i0])*np.cos(ang),Y[i]+DRIFT*(T[i]-T[i0])*np.sin(ang)) for i in idx])); POS['drift'].append([(i,X[i]+DRIFT*(T[i]-T[i0])*np.cos(ang),Y[i]+DRIFT*(T[i]-T[i0])*np.sin(ang)) for i in idx])
print('trials',len(TRIALS['replay']))
BINS=np.arange(1.4,4.8,0.2)
def hist(vals):
    h=np.histogram(np.clip(vals,BINS[0],BINS[-1]-1e-9),BINS)[0]+1.0; return h/h.sum()
def fit(train,feat):
    h0=hist([v for f in train for d in CLEAN[f] for v in d[feat]]); h1=hist([v for f in train for d in DISP[f] for v in d[feat]])
    return np.log(h1/h0)
def llr(d,models,use):
    tot=0.0
    for feat in use:
        v=d[feat]
        if v: tot+=np.clip(np.mean([models[feat][np.clip(np.searchsorted(BINS,x)-1,0,len(BINS)-2)] for x in v]),-3,3)
    return tot
def cusum(seq,h,rearm=12):
    S0=0.0;al=[];blk=-1
    for i,x in enumerate(seq):
        S0=max(0.0,S0+x)
        if S0>h and i>blk: al.append(i);S0=0.0;blk=i+rearm
    return al
HGRID=[round(x,1) for x in np.arange(2,41,0.5)]
def evaluate(use,target=TARGET):
    per={f:{'h':0,'fp':0,'replay':[],'drift':[]} for f in LOGS}
    for held in LOGS:
        train=[f for f in LOGS if f!=held]
        M={ft:fit(train,ft) for ft in use}
        seqs={f:[llr(d,M,use) for d in CLEAN[f]] for f in LOGS}
        hrs=lambda fs:sum(DATA[f][-1][0]-DATA[f][0][0] for f in fs)/3600
        hsel=HGRID[-1]
        for h in HGRID:
            if sum(len(cusum(seqs[f],h)) for f in train)/hrs(train)<=target: hsel=h;break
        per[held]['h']=hrs([held]); per[held]['fp']=len(cusum(seqs[held],hsel))
        for kind in ('replay','drift'):
            for f,tr in TRIALS[kind]:
                if f!=held: continue
                a=cusum([llr(d,M,use) for d in tr],hsel); per[held][kind].append(a[0]*5.0 if a else None)
    return per
def baseline(kind_rule):
    per={f:{'h':0,'fp':0,'replay':[],'drift':[]} for f in LOGS}
    def viol(m,px,py):
        if kind_rule=='cell': return bool(m[3]) and any(S.srank(k,sx,sy,px,py)>100 for k,sx,sy in m[3])
        c=S.centroid(m[4]); return c is not None and np.hypot(c[0]-px,c[1]-py)>1200
    def run(seq,n=6):
        al=[];r=0;b=-1
        for i,v in enumerate(seq):
            r=r+1 if v else 0
            if r>=n and i>b: al.append(i);b=i+12
        return al
    for f in LOGS:
        s=DATA[f]; per[f]['h']=(s[-1][0]-s[0][0])/3600; per[f]['fp']=len(run([viol(m,m[1],m[2]) for m in s]))
    for kind in ('replay','drift'):
        for (f,_),pos in zip(TRIALS[kind],POS[kind]):
            s=DATA[f]; a=run([viol(s[i],x,y) for i,x,y in pos]); per[f][kind].append(a[0]*5.0 if a else None)
    return per
def summarise(per,B=1000):
    def stat(logs):
        h=sum(per[f]['h'] for f in logs); o={'FP':sum(per[f]['fp'] for f in logs)/h}
        for k in ('replay','drift'):
            d=[x for f in logs for x in per[f][k]]
            for hh in (120,300,600): o[f'{k}{hh}']=np.mean([x is not None and x<=hh for x in d]) if d else np.nan
        return o
    base=stat(LOGS); rg=np.random.default_rng(5); bs=[stat(list(rg.choice(LOGS,len(LOGS)))) for _ in range(B)]
    return {k:(round(base[k],2),round(float(np.nanpercentile([b[k] for b in bs],2.5)),2),round(float(np.nanpercentile([b[k] for b in bs],97.5)),2)) for k in base}
if __name__=='__main__':
    R={}
    R['LLR serving-cell']=summarise(evaluate(('serv',)))
    R['LLR centroid']=summarise(evaluate(('cent',)))
    R['LLR fused (serv+cent+strong)']=summarise(evaluate(('serv','cent','strong')))
    R['rule: 100 nearest, n=6']=summarise(baseline('cell'))
    R['centroid test (Phi=1.2 km, n=6)']=summarise(baseline('cent'))
    tag='%s_%s_%s'%(H1RANGE,DRIFT,TARGET)
    json.dump(R,open('./resf5_%s.json'%tag.replace(' ',''),'w'),indent=1)
    print(tag)
    for k,v in R.items(): print(k,{a:b for a,b in v.items() if a in('FP','replay300','replay600','drift300','drift600')})
