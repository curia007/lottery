import json,re,hashlib,datetime as dt,os,shutil,argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE='https://www.idaholottery.com/drawgame/history/'
# slug, main count, maximum, bonus field, maximum, current era start
GAMES={'pick3':('pick-3',3,9,None,0,'1900-01-01'),'pick4':('pick-4',4,9,None,0,'1900-01-01'),'idaho_cash':('idaho-cash',5,45,None,0,'2017-01-01'),'powerball':('powerball',5,69,'powerball',26,'2015-10-07'),'mega_millions':('mega-millions',5,70,'mega_ball',24,'2025-04-08'),'lotto_america':('lotto-america',5,52,'star_ball',10,'2017-11-15'),'millionaire_life':('millionaire-life',5,58,'millionaire_ball',5,'2026-02-22')}
def atomic(p,text):
 p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(text); os.replace(tmp,p)
def path(g): return ROOT/'repository/jsonl'/f'{g}.jsonl'
def clean(g,rows):
 _,k,m,b,bm,start=GAMES[g]; digit=g.startswith('pick'); out={}; conflicts=set()
 for r in rows:
  date=dt.date.fromisoformat(r['date']).isoformat(); draw=r.get('draw'); nums=[r[f'num{i+1}'] for i in range(k)]
  if digit and draw not in ('Day','Night'): raise ValueError('Invalid draw')
  current=date>=start or g=='idaho_cash'
  if g=='idaho_cash' and set(r)!={'date',*(f'num{i+1}' for i in range(5))}: raise ValueError('Idaho Cash requires exactly five main numbers and no bonus or draw field')
  if any(type(x)!=int or not (0 if digit else 1)<=x<=(m if current else 99) for x in nums): raise ValueError('Invalid numbers')
  if not digit and len(set(nums))!=k: raise ValueError('Duplicate white balls')
  row={'date':date}; row.update({'draw':draw} if digit else {}); row.update({f'num{i+1}':x for i,x in enumerate(nums if digit else sorted(nums))})
  if b:
   x=r[b]
   if type(x)!=int or not 1<=x<=(bm if current else 99): raise ValueError('Invalid bonus')
   row[b]=x
  key=(date,draw or '')
  if key in out and out[key]!=row: conflicts.add(key); print(f'Skipping conflicting draw {key}',file=sys.stderr)
  out[key]=row
 return [out[x] for x in sorted(out) if x not in conflicts]
def parse(g,html):
 from bs4 import BeautifulSoup
 _,k,_,b,_,_=GAMES[g]; rows=[]
 for tr in BeautifulSoup(html,'html.parser').select('tr'):
  cells=tr.find_all('td')
  if len(cells)<2: continue
  match=re.fullmatch(r'(\d{4}-\d{2}-\d{2})(?:\s+(Day|Night))?',cells[0].get_text(' ',strip=True),re.I)
  if not match: continue
  text=cells[1].get_text(' ',strip=True); text=re.split(r'\b(?:MP|PP|ASB|Multiplier)\s*:',text,flags=re.I)[0]; nums=list(map(int,re.findall(r'\d+',text)))
  if len(nums)!=k+bool(b): print(f'Skipping unexpected row {match[1]}: {text}',file=sys.stderr); continue
  r={'date':match[1],**{f'num{i+1}':x for i,x in enumerate(nums[:k])}}
  if match[2]: r['draw']=match[2].title()
  if b:r[b]=nums[-1]
  rows.append(r)
 if not rows: raise ValueError('No historical rows found')
 return clean(g,rows)
def load(g): return clean(g,[json.loads(x) for x in path(g).read_text().splitlines() if x.strip()])
def digest(g): return hashlib.sha256(path(g).read_bytes()).hexdigest()
def fetch(g,merge=True):
 import requests
 url=BASE+GAMES[g][0]; response=requests.get(url,timeout=90); response.raise_for_status(); rows=parse(g,response.text); p=path(g); old=load(g) if p.exists() else []
 if old and not merge and len(rows)<len(old): raise ValueError('Full fetch would shrink archive')
 rows=clean(g,old+rows) if merge else rows
 text=''.join(json.dumps(r)+'\n' for r in rows); changed=not p.exists() or p.read_text()!=text
 if changed:
  if p.exists():
   backup=ROOT/'repository/backups'/f'{g}-{digest(g)}.jsonl'; backup.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,backup)
  atomic(p,text)
 atomic(ROOT/'repository/raw'/f'{g}.html',response.text); return changed
def status():
 result={}
 for g in GAMES:
  if path(g).exists():
   r=load(g); result[g]={'count':len(r),'first':r[0]['date'],'last':r[-1]['date'],'sha256':digest(g),'source':BASE+GAMES[g][0]}
 atomic(ROOT/'repository/manifest.json',json.dumps(result,indent=2)); return result
if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('action',choices=['fetch','update','validate','status']); p.add_argument('--game',choices=GAMES); p.add_argument('--all',action='store_true'); p.add_argument('--retrain',action='store_true'); a=p.parse_args()
 if a.action in ('fetch','update'):
  for g in ([a.game] if a.game else GAMES):
   changed=fetch(g,a.action=='update')
   if a.retrain:
    from engine import train_game
    train_game(g,only_stale=True)
 print(json.dumps(status(),indent=2))
