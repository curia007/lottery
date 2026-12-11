import numpy as np,pytest
from repository import clean,parse
from agent import grammar
from engine import matrix,score

def test_parser():
 html='<table><tr><td>2026-01-01 Night</td><td>0 2 3</td></tr></table>'
 assert parse('pick3',html)[0]['num1']==0
 html='<table><tr><td>2026-01-01</td><td>1 2 3 4 5 PB: 6 MP: x2</td><td>9 9 9</td></tr></table>'
 assert parse('powerball',html)[0]['powerball']==6

def test_unexpected_row_skipped():
 html='<table><tr><td>2018-11-21</td><td>14 14 23 23 38 38 7 7 55 55 18 18 PB: 2 MP: x2</td></tr><tr><td>2018-11-17</td><td>8 6 68 20 52 PB: 5 MP: x2</td></tr></table>'
 assert [r['date'] for r in parse('powerball',html)]==['2018-11-17']
def test_conflict():
 r={'date':'2026-01-01','draw':'Day','num1':0,'num2':2,'num3':3}
 assert len(clean('pick3',[r,r]))==1
 other=dict(r,date='2026-01-02')
 assert clean('pick3',[r,dict(r,num1=1),other])==[other]
 assert clean('pick3',[r,dict(r,num1=1),dict(r,num1=2)])==[]
def test_grammar():
 q=grammar('Gimme five box picks for pick three tonight');assert q['count']==5 and q['mode']=='any' and q['draw']=='Night'
 assert grammar('give me two more',q)['game']=='pick3'
 assert grammar('show Mega Millions statistics')['action']=='statistics'
def test_draw_only_follow_up_inherits_action():
    day = grammar('Show the latest Pick 3 Day result')
    night = grammar('What about Night?', day)
    assert night == dict(day, draw='Night')
    assert grammar('Show Night statistics', day)['action'] == 'statistics'
    with pytest.raises(ValueError, match='Ask for tickets'):
        grammar('What about Night?')
    with pytest.raises(ValueError, match='Ask for tickets'):
        grammar('I was out last night', day)

def test_features():
 import datetime as dt
 rows=[dict(date=str(dt.date(2025,1,1)+dt.timedelta(days=i)),draw='Day',num1=i%10,num2=2,num3=3) for i in range(90)]
 x,y,n,b=matrix('pick3',rows); rows[30]['num1']=9; xx,*_=matrix('pick3',rows);assert np.array_equal(x[0],xx[0]);assert not np.array_equal(x[1],xx[1]);assert np.isfinite(score(b,y))
