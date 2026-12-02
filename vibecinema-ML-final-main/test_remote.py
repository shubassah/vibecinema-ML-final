"""Run locally with standard Python to verify a deployed model without printing its key."""
import getpass
import json
import urllib.request
import urllib.error
from urllib.parse import urlsplit

url = input('HTTPS model base URL: ').strip().rstrip('/')
assert urlsplit(url).scheme == 'https', 'Use HTTPS'
key = getpass.getpass('Shared model API key: ')
with urllib.request.urlopen(url + '/health', timeout=180) as response:
    health = json.load(response)
assert health.get('pipeline_version') == 2 and health.get('hinglish_detector') is True
assert set(health['classes']) == {'Positive', 'Negative', 'Neutral'}
texts = ['This film was absolutely wonderful.', 'The acting was terrible.', 'Ye movie bahut achi hai.']
body = json.dumps({'texts': texts}).encode()
req = urllib.request.Request(url + '/predict_batch', body, {'Content-Type': 'application/json'})
try:
    urllib.request.urlopen(req, timeout=180).close()
except urllib.error.HTTPError as exc:
    assert exc.code == 401, f'Expected 401, got {exc.code}'
else:
    raise AssertionError('Model incorrectly accepted an unauthenticated prediction')
req.add_header('X-API-Key', key)
with urllib.request.urlopen(req, timeout=180) as response:
    rows = json.load(response)['results']
assert len(rows) == len(texts) and all('reason' in row for row in rows)
print('Model health, authentication and inference response checks passed.')
for row in rows:
    print({k: row.get(k) for k in ('label', 'confidence', 'reason')})
