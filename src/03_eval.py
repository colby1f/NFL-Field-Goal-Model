import pandas as pd, numpy as np, statsmodels.api as sm, json, itertools, warnings
warnings.filterwarnings('ignore')
fg=pd.read_pickle('data/processed/fg_model.pkl').reset_index(drop=True)
sig=lambda z:1/(1+np.exp(-z))
def X(d,spec,ref):
    x=(d.dist-40)/10; o=1-d.indoor
    c={'const':np.ones(len(d)),'x':x}
    if spec.get('quad'): c['x2']=x**2
    if spec.get('cubic'): c['x3']=x**3
    if spec.get('hinge'): c['h50']=np.maximum(0,d.dist-50)/10
    if spec.get('weather'):
        c['wind_x']=o*d.wind.fillna(0)*(d.dist/40)
        c['cold']=o*np.maximum(0,50-d.temp.fillna(60))/10
        c['precip']=o*d.precip
    if spec.get('wind_flat'): c['wind']=o*d.wind.fillna(0)
    if spec.get('env'):
        c['turf']=(d.surf=='turf').astype(float); c['alt']=d.alt.astype(float); c['indoor']=d.indoor.astype(float)
    if spec.get('season'): c['season']=(d.season-ref)/10
    return pd.DataFrame(c,index=d.index)
def fit(d,y,spec,lam,ref):
    w=np.exp(-lam*(ref-d.season)).values
    m=sm.GLM(y.loc[d.index],X(d,spec,ref),family=sm.families.Binomial(),freq_weights=w).fit()
    return m
def ll(y,p): p=np.clip(p,1e-6,1-1e-6); return -np.mean(y*np.log(p)+(1-y)*np.log(1-p))
br=lambda y,p:np.mean((y-p)**2)
def kicker_table(d,pm_nb,lam,ref):
    nb=d[d.blocked==0]; w=np.exp(-lam*(ref-nb.season)); p=pm_nb.loc[nb.index]
    t=pd.DataFrame({'id':nb.kicker_player_id,'w':w,'r':w*(nb.made-p),'v':w*p*(1-p)}).groupby('id').sum()
    t['delta']=t.r/t.v; t['n']=t.w; return t
SPECS={'dist_only':dict(),'dist_quad':dict(quad=1),'dist_cubic':dict(quad=1,cubic=1),
 'quad+weather':dict(quad=1,weather=1),'quad+weather+env':dict(quad=1,weather=1,env=1),
 'quad+weather+env+season':dict(quad=1,weather=1,env=1,season=1)}
FOLDS=list(range(2015,2026))
def run(spec_name,lam,k=None,block_spec=dict(),do_k=False):
    tot=[];
    for s in FOLDS:
        tr=fg[fg.season<s]; te=fg[fg.season==s]; ref=s-1
        mb=fit(tr,tr.blocked,block_spec,lam,ref); pb=sig(X(te,block_spec,ref)@mb.params)
        nbtr=tr[tr.blocked==0]; spec=SPECS[spec_name]
        mm=fit(nbtr,nbtr.made,spec,lam,ref); pm=sig(X(te,spec,ref)@mm.params)
        if do_k:
            pm_tr=pd.Series(sig(X(nbtr,spec,ref)@mm.params),index=nbtr.index)
            kt=kicker_table(tr,pm_tr,lam,ref)
            ks=te.kicker_player_id.map(kt.delta*kt.n/(kt.n+k)).fillna(0)
            z=np.log(pm/(1-pm))+ks.values; pm=sig(z)
        tot.append(pd.DataFrame({'y':te.made.values,'p':((1-pb)*pm).values,'season':s,'dist':te.dist.values,'indoor':te.indoor.values,'wind':te.wind.values,'temp':te.temp.values,'precip':te.precip.values}))
    r=pd.concat(tot); return r
if __name__=='__main__':
    # single-stage baseline (all kicks, distance only) vs staged models
    res=[]
    base=[]
    for s in FOLDS:
        tr=fg[fg.season<s]; te=fg[fg.season==s]
        m=fit(tr,tr.made,{},0,s-1); base.append(pd.DataFrame({'y':te.made.values,'p':sig(X(te,{},s-1)@m.params).values}))
    b=pd.concat(base); print('BASELINE single-stage distance-only (unweighted): LL %.4f Brier %.4f'%(ll(b.y,b.p),br(b.y,b.p)))
    for sn in SPECS:
        r=run(sn,0.0,block_spec={}); res.append((sn,0.0,ll(r.y,r.p),br(r.y,r.p)))
    print('-- two-stage by spec, no recency weighting'); [print('%-28s lam=%.2f LL %.4f Brier %.4f'%x) for x in res]
    print('-- recency decay lambda, full spec')
    for lam in [0,0.03,0.06,0.1,0.15,0.25]:
        r=run('quad+weather+env+season',lam); print('lam=%.2f LL %.4f Brier %.4f'%(lam,ll(r.y,r.p),br(r.y,r.p)))
