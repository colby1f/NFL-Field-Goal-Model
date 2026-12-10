import sys; sys.path.insert(0,'src')
from importlib import import_module
m=import_module('03_eval'); import numpy as np, pandas as pd, json
M=json.load(open('models/fg_model.json')); d=m.fg; sig=m.sig
# retractable flag from recent roof history
rec=d[d.season>=2023].groupby('stadium_id').roof3.agg(lambda s:set(s)); mode=d[d.season>=2023].groupby('stadium_id').roof3.agg(lambda s:s.mode().iloc[0])
for s in M['stadiums']:
    r=rec.get(s['id'],{s['roof']}); s['retractable']=bool(('open' in r) or ('in' in r and 'out' in r)); s['roof']=mode.get(s['id'],s['roof'])
print([(s['name'],s['roof']) for s in M['stadiums'] if s['retractable']])
json.dump(M,open('models/fg_model.json','w'),indent=1)
# python reference predictions (refit exactly like 05_final)
LAM,K,REF=M['decay'],M['shrink_k'],M['season_ref']; SPEC=dict(quad=1,hinge=1,weather=1,season=1)
nb=d[d.blocked==0]; mb=m.fit(d,d.blocked,{},LAM,REF); mm=m.fit(nb,nb.made,SPEC,LAM,REF)
rng=np.random.default_rng(7); cases=[]
kids=[k for k in M['kickers']]
for i in range(300):
    c=dict(dist=int(rng.integers(18,70)),indoor=int(rng.random()<.3),temp=int(rng.integers(0,100)),wind=int(rng.integers(0,30)),precip=int(rng.random()<.15),season=int(rng.integers(2001,2027)))
    k=kids[int(rng.integers(0,len(kids)))] if rng.random()<.6 else None
    df=pd.DataFrame([dict(dist=c['dist'],indoor=c['indoor'],temp=np.nan if c['indoor'] else c['temp'],wind=np.nan if c['indoor'] else c['wind'],precip=0 if c['indoor'] else c['precip'],season=c['season'],surf='grass',alt=0)])
    pm=float(sig(m.X(df,SPEC,REF)@mm.params).iloc[0]); pb=float(sig(m.X(df,{},REF)@mb.params).iloc[0])
    adj=k['effect']*k['attempts']/(k['attempts']+K) if k else 0.0
    pm2=float(sig(np.log(pm/(1-pm))+adj)); cases.append(dict(c=c,kid=k['id'] if k else None,pb=pb,pm=pm2,pt=(1-pb)*pm2))
json.dump(cases,open('models/test_cases.json','w'))
print('ref cases',len(cases),cases[0])
