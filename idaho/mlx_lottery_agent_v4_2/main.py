import argparse,json
from agent import chat,grammar
from repository import GAMES,fetch,status
from engine import train_game
p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='action',required=True)
for name in ('train','update'):
 s=sub.add_parser(name);s.add_argument('--game',choices=GAMES);s.add_argument('--epochs',type=int,default=40);s.add_argument('--skip-mlx',action='store_true')
s=sub.add_parser('ask');s.add_argument('text');s.add_argument('--llm',action='store_true');s.add_argument('--parse-only',action='store_true')
s=sub.add_parser('chat');s.add_argument('--llm',action='store_true')
a=p.parse_args()
if a.action in ('train','update'):
 if a.epochs<1:p.error('epochs must be positive')
 for g in ([a.game] if a.game else GAMES):
  if a.action=='update':fetch(g)
  train_game(g,a.epochs,a.skip_mlx,only_stale=a.action=='update')
 print(json.dumps(status(),indent=2))
elif a.action=='ask':print(json.dumps(grammar(a.text) if a.parse_only else chat(a.text,use_llm=a.llm)[1],indent=2))
else:
 previous=None
 while True:
  try:
   t=input('You: ')
   if t.lower() in ('quit','exit'):break
   previous,result=chat(t,previous,a.llm);print(json.dumps(result,indent=2))
  except (EOFError,KeyboardInterrupt):break
  except Exception as e:print('Agent:',e)
