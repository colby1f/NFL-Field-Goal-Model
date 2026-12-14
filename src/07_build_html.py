import json,re
src=open('/mnt/user-data/outputs/artifacts/317a4fbd-7d37-4684-9824-38dcadbcb408/index.html').read()
M=json.load(open('models/fg_model.json'))
def rep(old,new,cnt=1):
    global src
    assert src.count(old)==cnt,(old[:60],src.count(old)); src=src.replace(old,new)
# --- inputs panel: stadium dropdown, roof/surface, drop altitude checkbox
rep('''<div class="row">
<div><label for="roof">Roof</label>''','''<label for="stad">Stadium</label>
<select id="stad"></select>
<div class="hint" id="shint">Choosing a stadium fills in the roof and surface. Surface and altitude showed no measurable effect in the data.</div>
<div class="row">
<div><label for="roof">Roof</label>''')
rep('<label class="check"><input id="alt" type="checkbox"> High altitude (Denver)</label>\n','')
# --- details block
i=src.index('<details>'); j=src.index('</details>')+len('</details>')
src=src[:i]+'''<details><summary>How well does it work?</summary>
<p>Tested on seasons it never trained on (each season from 2015 to 2025, trained only on earlier seasons). Lower is better.</p>
<table id="evt"></table>
<p>The kicker adjustment helps only slightly: most of the accuracy comes from distance, the season trend, and weather. Predictions in the 85 to 95% range have matched actual results closely, while very low probabilities (under 50%) were overconfident, so treat long kicks as rough.</p>
<p id="dnote"></p></details>'''+src[j:]
# --- model + helpers
a=src.index('var MODEL='); b=src.index('var $=')
src=src[:a]+'var MODEL='+json.dumps(M,separators=(',',':'),ensure_ascii=False)+';\n'+src[b:]
# setup
a=src.index('function setup(){'); b=src.index('function findKicker')
src=src[:a]+'''function setup(){
 var cy=MODEL.range.season[1],s=$("season");s.innerHTML="";
 for(var y=cy;y>=MODEL.range.season[0];y--){var o=document.createElement("option");o.value=y;o.textContent=y;s.appendChild(o)}
 $("klist").innerHTML="";MODEL.kickers.forEach(function(k){var o=document.createElement("option");o.value=label(k);$("klist").appendChild(o)});
 var st=$("stad");st.innerHTML='<option value="">Custom (set roof and surface below)</option>';
 MODEL.stadiums.forEach(function(x,i){var o=document.createElement("option");o.value=i;o.textContent=x.name+" ("+x.team+")";st.appendChild(o)});
 $("banner").textContent="Trained on "+MODEL.n_kicks.toLocaleString("en-US")+" NFL field goal attempts from 2001 to "+MODEL.data_through+" (nflverse play-by-play; "+MODEL.data_through+" is a partial season).";
 $("evt").innerHTML="<tr><td>Model</td><td>Log loss</td><td>Brier</td></tr>"+MODEL.eval.map(function(r){return "<tr><td>"+r.model+"</td><td>"+r.log_loss.toFixed(4)+"</td><td>"+r.brier.toFixed(4)+"</td></tr>"}).join("");
 $("dnote").textContent="Blocked kicks are modeled separately, and the kicker adjustment is shrunk toward the league average for players with little recent data.";
}
'''+src[b:]
# kicker adj, pMake, pBlock
rep('function kickAdj(k){return k?k.effect*k.attempts/(k.attempts+MODEL.shrink_k):0}','function kickAdj(k){return k?k.effect*k.attempts/(k.attempts+MODEL.shrink_k):0}')
a=src.index('function pMake'); b=src.index('function total')
src=src[:a]+'''function pMake(d,c,adj){
 var M=MODEL,x=(d-M.dist_ref)/10;
 var z=M.intercept+M.b_dist*x+M.b_dist2*x*x+M.b_hinge50*Math.max(0,d-50)/10+M.b_season*(c.season-M.season_ref)/10+adj;
 if(!c.indoor){z+=M.wind_per_mph*c.wind*(d/M.dist_ref)+M.cold_per_10deg*Math.max(0,M.cold_ref-c.temp)/10+(c.precip?M.precip:0)}
 return sig(z);
}
function pBlock(d){return sig(MODEL.block.intercept+MODEL.block.b_dist*(d-MODEL.block.dist_ref)/10)}
'''+src[b:]
rep('precip:$("precip").checked,alt:$("alt").checked,season','precip:$("precip").checked,season')
# update(): warnings
rep('''wind above''','''wind above''',0) if False else None
rep(''' if(c.alt&&c.indoor)warns.push("Altitude still applies indoors, but check that the stadium is Denver’s open-air field.");\n''','')
rep(''' if(f.k&&f.k.attempts<MODEL.low_data_n)''',''' if(f.k&&f.k.last<c.season-2)warns.push(f.k.name+" last kicked in "+f.k.last+", so there is no recent form to go on; the estimate is close to league average.");
 if(f.k&&f.k.first>c.season)warns.push(f.k.name+" had not yet entered the league in "+c.season+".");
 if(f.k&&f.k.attempts<MODEL.low_data_n)''')
rep('so this estimate stays close to the league average."','so this estimate stays close to the league average."')
rep('has only "+f.k.attempts+" weighted attempts','has only "+Math.round(f.k.attempts)+" recent-weighted attempts')
rep('if(c.d<R.dist[0]||c.d>R.dist[1])warns.push("A "+c.d+"-yard kick is outside the "+R.dist[0]+" to "+R.dist[1]+" yard range the model has seen, so treat this as a rough guess.");','if(c.d<R.dist[0]||c.d>R.dist[1])warns.push("A "+c.d+"-yard kick is outside the "+R.dist[0]+" to "+R.dist[1]+" yard range in the data, so treat this as a rough guess.");\n if(c.d>80)warns.push("No NFL kick has been attempted from this far, so this is not a real estimate.");')
rep('wind above "+R.wind[1]','wind above "+R.wind[1]') if False else None
rep('if(c.precip&&c.d>55)','if(c.precip&&c.d>50)')
# chart axis
rep('Y=function(p){return T+(1-(p-0.3)/0.7)*(H-T-B)}','Y=function(p){return T+(1-(p-0.2)/0.8)*(H-T-B)}')
rep('for(g=0.4;g<=1.0001;g+=0.2)','for(g=0.2;g<=1.0001;g+=0.2)')
rep('Math.max(0.3,total(d,c,a))','Math.max(0.2,total(d,c,a))'); rep('Math.max(0.3,pt)','Math.max(0.2,pt)')
rep('x0=20,x1=65','x0=MODEL.range.dist[0],x1=MODEL.range.dist[1]')
# events + stadium autofill, drop file loader
rep('["dmode","dist","roof","surf","temp","wind","precip","alt","season","kicker"]','["dmode","dist","roof","surf","temp","wind","precip","season","kicker"]')
a=src.index('$("mfile").addEventListener'); b=src.index('setup();update();')
src=src[:a]+'''$("stad").addEventListener("change",function(){
 var v=$("stad").value;if(v==="")return;var x=MODEL.stadiums[+v];
 $("roof").value=x.roof;$("surf").value=x.surf;
 $("shint").textContent=x.retractable?"Retractable roof: set the roof to open or closed for the game you have in mind.":"Choosing a stadium fills in the roof and surface. Surface and altitude showed no measurable effect in the data.";update();
});
["roof","surf"].forEach(function(i){$(i).addEventListener("change",function(){var v=$("stad").value;if(v===""){return}var x=MODEL.stadiums[+v];if((i==="roof"&&$("roof").value!==x.roof&&!x.retractable)||(i==="surf"&&$("surf").value!==x.surf))$("stad").value=""})});
'''+src[b:]
rep('<title>Field Goal Probability</title>','<title>Field Goal Probability</title>')
rep('The estimate combines a block model with a make-if-not-blocked model, plus an optional kicker adjustment.','The estimate combines a block model with a make-if-not-blocked model, plus an optional kicker adjustment, all fit to real NFL kicks.')
rep('<option value="kick">Kick distance (yards)</option><option value="los">Line of scrimmage (opponent yard line)</option>','<option value="kick">Kick distance (yards)</option><option value="los">Opponent yard line</option>')
rep('Kick distance = yard line + 17, so this is a "+','Kick distance is the yard line plus 17, so this is a "+')
rep('"Measured from the line of scrimmage plus about 17 yards."','"The official distance: the line of scrimmage plus about 17 yards."')
open('/home/claude/fg/index.html','w').write(src)
print(len(src))
