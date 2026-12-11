import json,time,uuid,os
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel
from agent import chat,grammar
app=FastAPI(title='Lottery Agent V4')
class Message(BaseModel):
 role:str
 content:str
class Request(BaseModel):
 model:str='lottery-agent-v4'
 messages:list[Message]
 stream:bool=False
@app.get('/health')
def health():return {'status':'ok'}
@app.get('/v1/models')
def models():return {'object':'list','data':[{'id':'lottery-agent-v4','object':'model','owned_by':'local'}]}
@app.post('/chat')
@app.post('/v1/chat/completions')
def complete(r:Request):
 if r.stream:raise HTTPException(400,'Streaming not supported')
 users=[m.content for m in r.messages if m.role=='user']; previous=None
 if not users:raise HTTPException(400,'No user message')
 try:
  for t in users[:-1]:
   try:previous=grammar(t,previous)
   except ValueError:pass
  q,result=chat(users[-1],previous,os.getenv('USE_LLM')=='1'); content=json.dumps(result,indent=2)
 except (ValueError,FileNotFoundError) as e:content=str(e)
 return {'id':'chatcmpl-'+uuid.uuid4().hex,'object':'chat.completion','created':int(time.time()),'model':'lottery-agent-v4','choices':[{'index':0,'message':{'role':'assistant','content':content},'finish_reason':'stop'}]}
