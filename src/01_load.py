import pandas as pd, glob
cols=['game_id','season','week','season_type','play_type','field_goal_result','kick_distance','yardline_100','kicker_player_id','kicker_player_name','posteam','defteam','home_team','roof','surface','temp','wind','weather','stadium','stadium_id','penalty','score_differential','game_seconds_remaining','qtr','desc','play_deleted']
out=[]
for f in sorted(glob.glob('data/raw/pbp_*.csv.gz')):
    d=pd.read_csv(f,low_memory=False,usecols=lambda c:c in cols)
    out.append(d[(d.field_goal_attempt if 'field_goal_attempt' in d else d.play_type=='field_goal')==1] if 'field_goal_attempt' in d else d[d.play_type=='field_goal'])
fg=pd.concat(out)
fg.to_parquet('data/processed/fg_raw.parquet') if False else fg.to_pickle('data/processed/fg_raw.pkl')
print(fg.shape)
