import sys; sys.path.insert(0,'src')
from importlib import import_module
m=import_module('03_eval'); import numpy as np, pandas as pd, json
LAM=0.3; K=300; REF=2026
SPEC=dict(quad=1,hinge=1,weather=1,season=1); m.SPECS['final']=SPEC
d=m.fg; sig=m.sig
# ---- evaluation table (rolling origin 2015-2025) ----
base=[]
for s in m.FOLDS:
    tr=d[d.season<s]; te=d[d.season==s]; mb=m.fit(tr,tr.made,{},0,s-1)
    base.append(pd.DataFrame({'y':te.made.values,'p':sig(m.X(te,{},s-1)@mb.params).values,'dist':te.dist.values,'indoor':te.indoor.values,'wind':te.wind.values,'temp':te.temp.values,'season':s}))
b=pd.concat(base)
nk=m.run('final',LAM); wk=m.run('final',LAM,k=K,do_k=True)
rows=[]
for nm,r in [('Baseline: distance only, one stage',b),('Full model, average kicker',nk),('Full model + kicker adjustment',wk)]:
    rows.append(dict(model=nm,log_loss=round(m.ll(r.y,r.p),4),brier=round(m.br(r.y,r.p),4)))
print(pd.DataFrame(rows).to_string())
print('make rate in test years %.3f, constant-rate LL %.4f'%(nk.y.mean(),m.ll(nk.y,np.full(len(nk),nk.y.mean()))))
# calibration (full + kicker)
wk['bin']=pd.cut(wk.p,[0,.5,.6,.7,.75,.8,.85,.9,.95,1])
cal=wk.groupby('bin',observed=True).agg(n=('y','size'),pred=('p','mean'),act=('y','mean')).round(3); print(cal.to_string())
# subgroups: baseline vs full+kicker
def sub(mask_fn,nm):
    a=mask_fn(b); c=mask_fn(wk); print('%-22s n=%5d  base LL %.4f  full LL %.4f  pred %.3f act %.3f'%(nm,len(c),m.ll(a.y,a.p),m.ll(c.y,c.p),c.p.mean(),c.y.mean()))
sub(lambda r:r[r.dist>=50],'50+ yard kicks'); sub(lambda r:r[(r.indoor==0)&(r.temp<=35)],'cold (<=35F)'); sub(lambda r:r[(r.indoor==0)&(r.wind>=15)],'windy (>=15 mph)'); sub(lambda r:r[r.indoor==1],'indoor')
# ---- final fit ----
nb=d[d.blocked==0]
mb=m.fit(d,d.blocked,{},LAM,REF); mm=m.fit(nb,nb.made,SPEC,LAM,REF)
print(mm.params.round(4).to_dict()); print(mb.params.round(4).to_dict())
pm_nb=pd.Series(sig(m.X(nb,SPEC,REF)@mm.params),index=nb.index)
kt=m.kicker_table(d,pm_nb,LAM,REF)
pl=pd.read_csv('data/raw/players.csv',usecols=['gsis_id','display_name','position'])
names=dict(zip(pl.gsis_id,pl.display_name))
agg=d.groupby('kicker_player_id').agg(first=('season','min'),last=('season','max'),att=('made','size'),made=('made','sum'),short=('kicker_player_name','last'))
team=d.sort_values(['season','week']).groupby('kicker_player_id').posteam.last()
ks=[]
for kid,r in agg.iterrows():
    n=float(kt.n.get(kid,0.0)); de=float(kt.delta.get(kid,0.0))
    ks.append(dict(id=kid,name=names.get(kid) or r.short,team=str(team.get(kid)),first=int(r['first']),last=int(r['last']),raw_attempts=int(r.att),attempts=round(n,1),effect=round(de,4)))
ks.sort(key=lambda k:k['name'])
print('missing display names:',sum(1 for k in ks if k['name'] not in names.values()),'of',len(ks))
shr=lambda k:k['effect']*k['attempts']/(k['attempts']+K)
top=sorted([k for k in ks if k['last']>=2024],key=shr)
print('lowest shrunk (active):',[(k['name'],round(shr(k),3),k['raw_attempts']) for k in top[:4]]); print('highest:',[(k['name'],round(shr(k),3),k['raw_attempts']) for k in top[-4:]])
out=dict(trained=True,built=str(pd.Timestamp.now().date()),data_through=int(d.season.max()),data_note='nflverse play-by-play 2001-2026 (2026 partial season)',n_kicks=int(len(d)),
 intercept=float(mm.params['const']),b_dist=float(mm.params['x']),b_dist2=float(mm.params['x2']),b_hinge50=float(mm.params['h50']),dist_ref=40,
 wind_per_mph=float(mm.params['wind_x']),cold_per_10deg=float(mm.params['cold']),cold_ref=50,precip=float(mm.params['precip']),
 season_ref=REF,b_season=float(mm.params['season']),turf=0,altitude=0,
 block=dict(intercept=float(mb.params['const']),b_dist=float(mb.params['x']),dist_ref=40),
 decay=LAM,shrink_k=K,low_data_n=40,
 range=dict(dist=[18,int(d.dist.quantile(.9995))],temp=[int(d[d.indoor==0].temp.min()),int(d[d.indoor==0].temp.max())],wind=[0,30],season=[2001,2026]),
 eval=rows,kickers=ks)
# stadiums
st=d.sort_values(['season','week']).groupby('stadium_id').agg(name=('stadium','last'),roof=('roof3','last'),surf=('surf','last'),n=('made','size'),last=('season','max'),team=('home_team','last'))
st=st[(st['last']>=2022)&(st.n>=30)]; st['alt']=(st.index=='DEN00').astype(int)
out['stadiums']=[dict(id=i,name=r['name'],team=r.team,roof=r.roof,surf=r.surf,alt=int(r.alt)) for i,r in st.sort_values('name').iterrows()]
print(len(out['stadiums']),'stadiums'); print(out['range'])
json.dump(out,open('models/fg_model.json','w'),indent=1)
json.dump(json.loads(cal.reset_index().astype({'bin':str}).to_json(orient='records')),open('models/calibration.json','w'))
