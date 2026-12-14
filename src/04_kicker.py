import sys; sys.path.insert(0,'src')
from importlib import import_module
m=import_module('03_eval'); import numpy as np, pandas as pd
m.SPECS['indoor_only']=dict(quad=1,weather=1,season=1)
# env components
def Xenv(d,spec,ref,orig=m.X):
    return orig(d,spec,ref)
for name,spec in [('no env',dict(quad=1,weather=1,season=1)),('full env',dict(quad=1,weather=1,env=1,season=1))]:
    m.SPECS['t']=spec; r=m.run('t',0.15); print(name,'LL %.4f'%m.ll(r.y,r.p))
# coefficients of final-ish model
d=m.fg; ref=2025; nb=d[d.blocked==0]; mm=m.fit(nb,nb.made,m.SPECS['quad+weather+env+season'],0.15,ref); print(mm.summary().tables[1])
print('--- kicker grid (LL, lower better); no-kicker reference below')
m.SPECS['t']=m.SPECS['quad+weather+env+season']
ref=m.run('t',0.15); print('no kicker LL %.4f Brier %.4f'%(m.ll(ref.y,ref.p),m.br(ref.y,ref.p)))
rows=[]
for lam in [0.05,0.15,0.3,0.5]:
    for k in [10,25,50,100,200,400,1e9]:
        r=m.run('t',lam,k=k,do_k=True); rows.append((lam,k,m.ll(r.y,r.p),m.br(r.y,r.p)))
df=pd.DataFrame(rows,columns=['lam','k','LL','Brier']); print(df.pivot(index='k',columns='lam',values='LL').round(4).to_string())
