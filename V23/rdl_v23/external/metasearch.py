"""Embedded SearXNG search, no exposed web service. Run with Python 3.12 -B."""
import os, sys, json, re
from pathlib import Path

H = Path(__file__).resolve().parent
SRC = H / 'searxng-66aa12c6f5fa1a76d4be1918c6c1cd296f18a749'
sys.path[:0] = [str(H/'sxlib'), str(SRC)]
os.environ.update(SEARXNG_SETTINGS_PATH=str(H/'sx.yml'), TMP=str(H), TEMP=str(H), SEARXNG_CACHE_DIR=str(H/'sx-cache'))
from flask import Flask
import searx
from searx.search import initialize, Search
from searx.search.models import EngineRef, SearchQuery

ENGINES = ['bing','brave','mojeek','yahoo']
def engines():
    selected = []
    for e in searx.settings['engines']:
        if e['name'] in ENGINES:
            selected.append(dict(e,disabled=False,timeout=8.0))
    return selected

def search(q):
    if not q or len(q)>100 or re.search(r'[/\\<>:@]', q):
        raise ValueError('Only short keyword searches')
    app = Flask('sx23')
    with app.test_request_context('/search'):
        cfg = engines()
        initialize(cfg,check_network=False)
        refs=[EngineRef(e['name'],'general') for e in cfg]
        lang='zh-CN' if re.search('[一-鿿]',q) else ('ko-KR' if re.search('[가-힣]',q) else 'en-US')
        rc=Search(SearchQuery(q,refs,lang=lang,safesearch=1)).search()
        hits=[dict(url=r.url,title=r.title,abstract=(r.content or '')[:420],engine=sorted(r.engines))
              for r in rc.get_ordered_results() if r.url.startswith('https://')]
        return {'engines':[e.name for e in refs], 'lang':lang, 'errors':[str(t) for t in rc.unresponsive_engines],
                'results':hits[:10]}

if __name__=='__main__':
    print(json.dumps(search(sys.argv[1]),ensure_ascii=False,default=str))
