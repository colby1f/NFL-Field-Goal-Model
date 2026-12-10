import pandas as pd, numpy as np, re, json
fg=pd.read_pickle('data/processed/fg_raw.pkl').copy()
audit=[('raw field_goal plays 2001-2026',len(fg))]
def drop(mask,label):
    global fg
    n=int(mask.sum()); fg=fg[~mask]; audit.append((label,-n)); 
# edge cases
drop(fg.desc.str.contains('NO PLAY',case=False,na=False),'penalty wiped out the kick (NO PLAY)')
drop(fg.kick_distance.isna()|fg.field_goal_result.isna(),'missing distance or result')
drop(fg.kick_distance<18,'distance under 18 yd (impossible)')
drop(fg.kicker_player_id.isna(),'no kicker id')
# roof
rmap={'outdoors':'out','open':'open','dome':'in','closed':'in'}
fg['roof3']=fg.roof.map(rmap); fg['indoor']=(fg.roof3=='in').astype(int)
# surface: normalise, fill missing from stadium's most common surface
def surf(s):
    if pd.isna(s): return np.nan
    return 'grass' if 'grass' in s else 'turf'
fg['surf']=fg.surface.map(surf)
mode=fg.dropna(subset=['surf']).sort_values('season').groupby('stadium_id').surf.agg(lambda s:s.iloc[-40:].mode().iloc[0])
fg['surf']=fg.surf.fillna(fg.stadium_id.map(mode))
drop(fg.surf.isna(),'surface unknown even after stadium fill')
# weather recovery from text
t=fg.weather.str.extract(r'Temp:\s*(-?\d+)')[0].astype(float)
w=fg.weather.str.extract(r'Wind:\s*[A-Za-z\-/ ]*?(\d+)\s*mph')[0].astype(float)
nrec_t=int((fg.temp.isna()&t.notna()&(fg.indoor==0)).sum()); nrec_w=int((fg.wind.isna()&w.notna()&(fg.indoor==0)).sum())
fg['temp']=fg.temp.fillna(t); fg['wind']=fg.wind.fillna(w)
audit.append(('temp recovered from weather text (outdoor)',nrec_t)); audit.append(('wind recovered from weather text (outdoor)',nrec_w))
# precipitation
def precip(s):
    if pd.isna(s): return np.nan
    s=s.lower(); s=re.sub(r'(\d+% )?(chance|chances) of [a-z]+( [a-z]+)?','',s); s=re.sub(r'(possible|slight|isolated|scattered)? ?(rain|showers|snow) (likely|possible)','',s)
    return int(bool(re.search(r'rain|snow|shower|drizzle|sleet|flurr|thunderstorm|wintry',s)))
fg['precip']=fg.weather.map(precip)
fg.loc[fg.indoor==1,['temp','wind','precip']]=np.nan  # N/A for domes/closed
out=fg.indoor==0
drop(out&(fg.temp.isna()|fg.wind.isna()),'outdoor kick with temp/wind unrecoverable')
fg['precip']=fg.precip.where(fg.indoor==0,0).fillna(0)
fg['wind']=fg.wind.clip(upper=40)
fg['blocked']=(fg.field_goal_result=='blocked').astype(int)
fg['made']=(fg.field_goal_result=='made').astype(int)
fg['dist']=fg.kick_distance.astype(float)
fg['alt']=(fg.stadium_id=='DEN00').astype(int)
audit.append(('FINAL rows',len(fg)))
print(*audit,sep='\n')
print(fg.stadium_id[fg.stadium.str.contains('Mile High|Empower|Broncos',na=False)].value_counts())
print(fg.groupby('field_goal_result').size()/len(fg))
print('precip rate outdoor',fg[fg.indoor==0].precip.mean().round(3),'in',fg.precip[fg.indoor==1].mean())
fg.to_pickle('data/processed/fg_model.pkl')
json.dump(audit,open('data/processed/row_audit.json','w'))
