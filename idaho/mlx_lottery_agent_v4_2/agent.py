import re,json,os,unicodedata
from repository import GAMES,ROOT,load,status
ALIASES={'pick3':r'pick\s*[- ]?\s*(?:3|three)','pick4':r'pick\s*[- ]?\s*(?:4|four)','idaho_cash':r'idaho\s+cash(?!\s+(?:for|4)\s+life)','powerball':r'power\s*ball','mega_millions':r'mega\s*millions','lotto_america':r'lotto america','millionaire_life':r'millionaire (?:for |4 )?life'}
SYSTEM='Translate the user request into JSON only: game (one of '+', '.join(GAMES)+'), draw (Day, Night, Main), action (predict, statistics, latest, evaluation, status), count (1-100), mode (exact, any), strategy (model, hot, cold, mixed). Idaho Cash is five unique numbers 1–45 with no bonus; Cash for Life is unsupported and is not Idaho Cash. Never invent results. Ask for missing game or draw using null.'
def validate(q):
 if q.get('action')=='status':return {'action':'status'}
 if q.get('game') not in GAMES:raise ValueError('Specify one lottery game.')
 g=q['game']; d=q.get('draw') if g.startswith('pick') else 'Main'
 if d not in (('Day','Night') if g.startswith('pick') else ('Main',)):raise ValueError('Specify Day or Night.')
 a=q.get('action','predict'); c=q.get('count',5); m=q.get('mode','exact'); s=q.get('strategy','model')
 if a not in ('predict','statistics','latest','evaluation') or type(c)!=int or not 1<=c<=100 or m not in ('exact','any') or s not in ('model','hot','cold','mixed'):raise ValueError('Invalid command')
 return dict(game=g,draw=d,action=a,count=c,mode=m,strategy=s)
def grammar(text,previous=None):
 t=unicodedata.normalize('NFKC',text).lower()
 if re.search(r'\bcash\s+(?:for|4)\s+life\b',t): raise ValueError('Cash for Life is not supported; Idaho Cash is a separate game.')
 previous=previous or {}; games=[g for g,p in ALIASES.items() if re.search(r'\b'+p+r'\b',t)]
 if len(games)>1:raise ValueError('Ask about one game at a time.')
 if re.search(r'\b(repository|status)\b',t):return {'action':'status'}
 g=games[0] if games else previous.get('game'); day=bool(re.search(r'\b(day|midday|noon|afternoon)\b',t)); night=bool(re.search(r'\b(night|tonight|evening)\b',t));
 if day and night:raise ValueError('Choose one draw.')
 d='Day' if day else 'Night' if night else previous.get('draw') if g==previous.get('game') else None
 words=dict(zip('one two three four five six seven eight nine ten couple'.split(),[1,2,3,4,5,6,7,8,9,10,2])); match=re.search(r'\b(\d+|'+ '|'.join(words)+r')\s+(?:(?:hot|cold|mixed|box|straight|exact|any order)\s+)*(?:tickets?|picks?|plays?|more)\b',t); count=(int(match[1]) if match[1].isdigit() else words[match[1]]) if match else previous.get('count',5)
 action='evaluation' if re.search(r'\b(evaluation|performance|best model)\b',t) else 'latest' if re.search(r'\b(latest|last result|last drawing|winning numbers)\b',t) else 'statistics' if re.search(r'\b(statistics|frequency|hottest|coldest|overdue|gaps)\b',t) else 'predict' if re.search(r'\b(tickets?|picks?|plays?|predict|more|same)\b',t) else None
 if not action:raise ValueError('Ask for tickets, statistics, latest results, or evaluation.')
 return validate(dict(game=g,draw=d,action=action,count=count,mode='any' if re.search(r'\b(box|any order)\b',t) else 'exact' if re.search(r'\b(straight|exact)\b',t) else previous.get('mode','exact'),strategy=next((s for s in ('hot','cold','mixed') if re.search(r'\b'+s+r'\b',t)),previous.get('strategy','model'))))
def llm_parse(text,previous=None):
 import requests
 if re.search(r'\bcash\s+(?:for|4)\s+life\b',text,re.I): raise ValueError('Cash for Life is not supported; Idaho Cash is a separate game.')
 url=os.getenv('LLM_URL','http://127.0.0.1:8080/v1').rstrip('/')
 r=requests.post(url+'/chat/completions',json={'model':os.getenv('LLM_MODEL','mlx-community/Qwen3-4B-4bit'),'messages':[{'role':'system','content':SYSTEM+' /no_think'},{'role':'user','content':json.dumps({'previous':previous,'request':text})}],'temperature':0,'max_tokens':512},timeout=120);r.raise_for_status(); raw=r.json()['choices'][0]['message']['content']; raw=re.sub(r'<think>.*?</think>','',raw,flags=re.S).strip(); return validate(json.loads(raw.removeprefix('```json').removesuffix('```').strip()))
def execute(q):
 from engine import predict,statistics,history
 if q['action']=='status':return status()
 g,d=q['game'],q['draw']; a=q['action']
 if a=='predict':return predict(g,d,q['count'],q['mode'],q['strategy'])
 if a=='statistics':return statistics(g,d)
 if a=='latest':return history(g,d)[-1]
 return json.loads((ROOT/'models'/f'{g}_{d.lower()}'/'report.json').read_text())
def chat(text,previous=None,use_llm=False):
 q=llm_parse(text,previous) if use_llm else grammar(text,previous); return q,execute(q)
