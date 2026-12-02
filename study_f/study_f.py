"""Study F: GPS-to-cell consistency on REAL GPS + GSM logs (Oligeri et al., public dataset, Doha).
Real: GPS track, registered (serving) GSM cell and visible cells with RSS, tower positions (OpenCellID).
Modelled/injected: spoofing attacks (frozen-GPS replay, 2 m/s drift) added to the real GPS track.
No timing advance is available in these logs, so only the serving-cell rule and a centroid baseline are tested."""
import numpy as np, pandas as pd, glob, json, os, sys
from scipy.spatial import cKDTree
D=sys.argv[1] if len(sys.argv)>1 else 'data_oligeri'
LAT0,LON0=25.3,51.5; KX=111320*np.cos(np.radians(LAT0)); KY=110574.0
def xy(lat,lon): return (np.asarray(lon)-LON0)*KX,(np.asarray(lat)-LAT0)*KY
db=pd.read_csv(f'{D}/CellsDatabase.csv'); db=db[db.radio=='GSM'].copy()
db['x'],db['y']=xy(db.lat,db.lon)
TOW={}   # (mcc,net) -> (keys, xy, tree)
for (m,n),g in db.groupby(['mcc','net']):
    P=np.c_[g.x,g.y]; TOW[(m,n)]=(list(zip(g.area,g.cell)),{k:i for i,k in enumerate(zip(g.area,g.cell))},P,cKDTree(P))
FILES=['trace%d.csv'%i for i in range(1,9)]+['ceid-hbku.csv','duhail-8.csv','home-ceid.csv','home-duhail.csv','hbkuhome.csv']

def load(f):
    d=pd.read_csv(f'{D}/{f}'); d=d[d.Type=='GSM']
    ts=np.sort(d.Time.unique()); out=[]
    for t,g in d.groupby('Time'):
        x,y=xy(g.GPS_lat.iloc[0],g.GPS_long.iloc[0])
        out.append((t/1000.0,float(x),float(y),g))
    out.sort(key=lambda r:r[0]); return out

def resample(ep,dt=5.0):
    """take one epoch every dt seconds (the armed-mode verification cadence)"""
    sel=[];nxt=ep[0][0]
    for r in ep:
        if r[0]>=nxt: sel.append(r); nxt=r[0]+dt
    return sel

def serving_rank(x,y,g,K=6):
    """for each registered cell: (mcc,net)->(rank among same-operator towers, distance) ; None if cell unknown"""
    out=[]
    for _,r in g[g.Registered==True].iterrows():
        k=(r.MCC,r.MNC); 
        if k not in TOW: continue
        keys,idx,P,tree=TOW[k]; j=idx.get((r.LAC,r.CID))
        if j is None: continue
        dist,near=tree.query([x,y],k=max(K,1)); 
        dsv=np.hypot(P[j,0]-x,P[j,1]-y)
        rank=int(np.sum(np.hypot(P[:,0]-x,P[:,1]-y)<dsv))+1
        out.append((rank,dsv,k,(r.LAC,r.CID)))
    return out

def centroid_dist(x,y,g,mu=20.0):
    """Oligeri-style crowd-sourced estimate: RSS-weighted centroid of visible towers (known positions); distance to GPS"""
    xs=[];ys=[];ws=[]
    for _,r in g.iterrows():
        k=(r.MCC,r.MNC)
        if k not in TOW: continue
        keys,idx,P,tree=TOW[k]; j=idx.get((r.LAC,r.CID))
        if j is None: continue
        xs.append(P[j,0]);ys.append(P[j,1]);ws.append(np.exp(r.dBm/mu))
    if len(xs)<2: return np.nan
    w=np.array(ws);w/=w.sum(); return float(np.hypot(np.dot(w,xs)-x,np.dot(w,ys)-y))

# ---------------------------------------------------------------- site-level (deduplicate co-sited sectors)
SITE={}   # (mcc,net) -> (site xy array, tree, map cell->site index)
for (m,n),g in db.groupby(['mcc','net']):
    k=np.round(np.c_[g.x,g.y]/30).astype(int); uniq,inv=np.unique(k,axis=0,return_inverse=True)
    P=np.array([[g.x.values[inv==i].mean(),g.y.values[inv==i].mean()] for i in range(len(uniq))])
    SITE[(m,n)]=(P,cKDTree(P),{c:int(i) for c,i in zip(zip(g.area,g.cell),inv)})

def prepare(f,dt=5.0):
    """per sample: t, x, y, serving [(opkey, site_xy)], visible [(x,y,dBm)]"""
    S=[]
    for t,x,y,g in resample(load(f),dt):
        sv=[];vis=[]
        for _,r in g.iterrows():
            k=(r.MCC,r.MNC)
            if k not in SITE: continue
            P,tree,cm=SITE[k]; j=cm.get((r.LAC,r.CID))
            if j is None: continue
            vis.append((P[j,0],P[j,1],r.dBm))
            if r.Registered==True: sv.append((k,P[j,0],P[j,1]))
        S.append((t,x,y,sv,vis))
    return S

def srank(k,sx,sy,px,py):
    """rank of serving site (sx,sy) among the operator's sites seen from position (px,py)"""
    P,tree,_=SITE[k]; d=np.hypot(sx-px,sy-py)
    return len(tree.query_ball_point([px,py],d-1e-6))+1

def centroid(vis,mu=20.0):
    if len(vis)<2: return None
    a=np.array(vis); w=np.exp(a[:,2]/mu); w/=w.sum(); return float(np.dot(w,a[:,0])),float(np.dot(w,a[:,1]))
