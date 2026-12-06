#!/usr/bin/env python3
"""Render project-local HTML to PDF with project-local browser data; reject overflow."""
import json,os,re,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'reports/课程实验过程';T=R/'.runtime/documentation_process'
env=os.environ.copy();env['XDG_CONFIG_HOME']=str(T/'config');env['XDG_RUNTIME_DIR']=str(T/'xdg-runtime')
base=['google-chrome','--headless=new','--no-sandbox','--disable-gpu','--disable-dev-shm-usage','--no-first-run','--no-default-browser-check','--disable-breakpad','--disable-crash-reporter','--user-data-dir='+str(T/'chrome'),'--disk-cache-dir='+str(T/'chrome-cache'),'--allow-file-access-from-files','--virtual-time-budget=3000']
url=(O/'课程实验过程.html').as_uri()
with (T/'layout_dom.html').open('w') as out,(T/'layout_render.log').open('w') as err:
 subprocess.run(base+['--dump-dom',url],stdout=out,stderr=err,check=True,env=env)
s=(T/'layout_dom.html').read_text();m=re.search(r'<script type="application/json" id="layout-check">(.*?)</script>',s)
if not m:raise RuntimeError('Missing browser layout check')
data=json.loads(m[1]);(O/'evidence/layout_check.json').write_text(json.dumps(data,indent=2))
bad=[x for x in data if x['contentBottom']>x['footerTop']-12 or x['scroll']]
if bad:print(json.dumps(bad,indent=2));raise RuntimeError('Content overlaps footer or overflows')
with (T/'pdf_render.log').open('w') as log:
 subprocess.run(base+['--no-pdf-header-footer','--print-to-pdf='+str(O/'课程实验过程.pdf'),url],stdout=log,stderr=log,check=True,env=env)
qa=T/'qa';qa.mkdir(exist_ok=True)
subprocess.run(['pdftoppm','-scale-to','1100','-png',str(O/'课程实验过程.pdf'),str(qa/'page')],stdout=subprocess.DEVNULL,check=True)
print('Layout passed:',len(data),'pages; rendered PDF and QA PNGs')

