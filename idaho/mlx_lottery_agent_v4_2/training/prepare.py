import sys,json,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agent import grammar,SYSTEM
from repository import GAMES,ROOT
names=['pick three','pick four','Idaho Cash','Powerball','Mega Millions','Lotto America','Millionaire for Life']; rows=[]
for g,name in zip(GAMES,names):
 for d in (['midday','tonight'] if g.startswith('pick') else ['']):
  for count in ['two','five','ten','3','8']:
   for phrase in ['Gimme {c} tickets for {g} {d}','Could ya get {c} hot picks for {g} {d}','I want {c} cold plays for {g} {d}']:
    t=phrase.format(c=count,g=name,d=d).strip();rows.append({'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':t},{'role':'assistant','content':json.dumps(grammar(t))}]})
random.Random(42).shuffle(rows); p=ROOT/'training/chat_data';p.mkdir(exist_ok=True);a=int(.8*len(rows));b=int(.9*len(rows))
for name,r in [('train',rows[:a]),('valid',rows[a:b]),('test',rows[b:])]: (p/f'{name}.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in r))
