"""Run a local service test; uses only the standard library + the service's NumPy dependency."""
import json, os, subprocess, sys, time, urllib.request, urllib.error, socket, threading
from pathlib import Path
ROOT=Path(__file__).resolve().parent
with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
key='test-key-only-not-for-deployment-'+'x'*24
url=f'http://127.0.0.1:{port}'
env={**os.environ,'SENTIMENT_API_KEY':key,'REQUIRE_SENTIMENT_API_KEY':'1','HOST':'127.0.0.1','PORT':str(port),'MODEL_THREADS':'1'}
p=subprocess.Popen([sys.executable,str(ROOT/'sentiment_service.py')],cwd=ROOT,env=env,stdout=subprocess.DEVNULL)
peak=0;active=True
# Linux RSS sampling (optional, no extra runtime dependency).
def sample():
    global peak
    while active:
        try:
            for line in Path(f'/proc/{p.pid}/status').read_text().splitlines():
                if line.startswith('VmHWM:'):peak=max(peak,int(line.split()[1]))
        except OSError:pass
        time.sleep(.02)
t=threading.Thread(target=sample,daemon=True);t.start()
def get(path,body=None,auth=True):
    headers={'Content-Type':'application/json'}
    if auth:headers['X-API-Key']=key
    req=urllib.request.Request(url+path,data=None if body is None else json.dumps(body).encode(),headers=headers)
    with urllib.request.urlopen(req,timeout=120) as r:return json.load(r)
try:
    for i in range(200):
        if p.poll() is not None:raise RuntimeError('Model failed to start')
        try:health=get('/health');break
        except OSError:time.sleep(.1)
    else:raise RuntimeError('Startup timed out')
    assert health['pipeline_version']==2 and health['hinglish_detector'] and health['int8']
    try:get('/predict_batch',{'texts':['Great film']},False)
    except urllib.error.HTTPError as e:assert e.code==401
    else:raise AssertionError('Authentication failed')
    texts=['The acting was brilliant and the story was amazing. 😍','Terrible pacing and a boring predictable plot overall.','I watched this yesterday with my friends at the cinema.','Ye movie bahut achi hai','🔥🔥','यह फिल्म अच्छी है']
    rows=get('/predict_batch',{'texts':texts})['results'];assert len(rows)==len(texts)
    assert rows[0]['label']=='Positive' and rows[0]['reason'] is None and '😍' not in rows[0]['cleaned_text']
    assert rows[1]['label']=='Negative' and rows[1]['reason'] is None
    assert [r['reason'] for r in rows[2:]]==['neutral','hinglish','too_short','non_english'],rows
    assert get('/predict',{'texts':texts})['results']==rows
    agg=get('/analyze',{'comments':texts})['overall'];assert agg['received']==6 and agg['scored']==2 and agg['removed']==4 and agg['positive_pct']==50
    start=time.monotonic();short=get('/predict_batch',{'texts':[texts[i%3] for i in range(100)]});short_time=time.monotonic()-start;assert len(short['results'])==100
    start=time.monotonic();long=get('/predict_batch',{'texts':['The acting was excellent but the story was somewhat predictable. '*35 for _ in range(100)]});long_time=time.monotonic()-start;assert len(long['results'])==100
    time.sleep(.1)
    result={'health':True,'auth_401':True,'predict_contract':True,'analyze_contract':True,'six_filter_examples':rows,'aggregate':agg,'100_short_comments_seconds':round(short_time,3),'100_max_length_comments_seconds':round(long_time,3),'peak_service_rss_mib_linux':round(peak/1024,2) if peak else None,'note':'Local process, not Render container; one CPU BLAS thread, no cloud quota throttling.'}
    print(json.dumps(result,indent=2))
    if '--record' in sys.argv:(ROOT/'smoke_test_results.json').write_text(json.dumps(result,indent=2)+'\n')
finally:
    active=False;p.terminate();p.wait(timeout=10);t.join(timeout=1)
