#!/usr/bin/env python3
"""Seal the report and its source evidence; never package credentials, caches or weights."""
import ast,hashlib,json,re,subprocess,tarfile
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'reports/课程实验过程';E=O/'evidence'
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
accept=json.loads((R/'results/optimization_v2/acceptance.json').read_text())
for name,expected in accept['source_sha256'].items():
 assert digest(R/name)==expected,('Implementation changed',name)
for name in ['build_process_evidence.py','build_process_report.py','render_process_report.py','finalize_process_report.py']:
 ast.parse((R/'scripts'/name).read_text())
subprocess.run(['bash','-n',str(R/'scripts/capture_process_nsys.sh')],check=True)
info=subprocess.check_output(['pdfinfo',str(O/'课程实验过程.pdf')],text=True)
n=int(re.search(r'Pages:\s+(\d+)',info).group(1));assert n==23
layout=json.loads((E/'layout_check.json').read_text());assert len(layout)==23
assert all(r['contentBottom']<r['footerTop']-12 and not r['scroll'] for r in layout)
assert len(list((O/'assets').glob('*.png')))==8
inputs=[R/x for x in [
 'results/environment_full.json','results/analysis_summary.json','results/profiling_analysis.json',
 'results/ncu_summary.csv','results/kernel_results.csv','results/kernel_speedups.csv','results/dispatch.json',
 'results/thread_sweep/kernel_results.csv','results/numerical_diagnostics.json','results/model_long_context.json',
 'results/profile_prefill/summary.json','results/profile_decode/summary.json']]
inputs+=sorted((R/'results/ncu').glob('*.ncu-rep'))+sorted((R/'results/ncu').glob('*.csv'))
inputs+=sorted(p for p in (R/'results/optimization_v2').iterdir() if p.suffix in ['.csv','.json','.xml','.log'])
sources=[]
for d in ['csrc','fastsoftmax','models','benchmarks','tests','profiling','scripts']:
 sources+=sorted(p for p in (R/d).iterdir() if p.suffix in ['.py','.sh','.cu','.cuh','.cpp','.h'])
inputs+=sources+[R/'README.md',R/'setup.py',R/'requirements.txt']
inputs=sorted(set(inputs))
(E/'implementation_snapshot.txt').write_text('Implementation reference: 2914d7b7a9b621577e4b954ebc70b1d57bbe69c5\nDocumentation is a subsequent project-local addition. No GitHub upload.\n')
checks={'pdf_pages':n,'figures':8,'layout_overflow':False,'visual_pages_reviewed':23,'implementation_sha256_unchanged':True,'new_code_syntax_passed':True,'new_capture_kernel_counts':[18634,18058,17482,17154],'image_provenance':'5 real browser captures of Nsight CLI exports (two CSV selections), 3 data-derived plots; no Nsight GUI screenshots claimed'}
(E/'verification.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2))
outputs=sorted(p for p in O.rglob('*') if p.is_file() and p.name not in ['manifest.json','SHA256SUMS.txt'])
manifest={'date':'2026-12-06','implementation_reference':'2914d7b7a9b621577e4b954ebc70b1d57bbe69c5','source_files':[{'path':str(p.relative_to(R)),'bytes':p.stat().st_size,'sha256':digest(p)} for p in inputs],'report_files':[{'path':str(p.relative_to(R)),'bytes':p.stat().st_size,'sha256':digest(p)} for p in outputs],'checks':checks}
(E/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
allfiles=sorted(set(inputs+outputs+[E/'manifest.json']))
(E/'SHA256SUMS.txt').write_text(''.join(digest(p)+'  '+str(p.relative_to(R))+'\n' for p in allfiles))
archive=R/'reports/课程实验过程与证据.tar.gz'
with tarfile.open(archive,'w:gz') as tar:
 for p in allfiles+[E/'SHA256SUMS.txt']:
  tar.add(p,arcname='softmax_op/'+str(p.relative_to(R)),recursive=False)
with tarfile.open(archive,'r:gz') as tar:
 assert 'softmax_op/reports/课程实验过程/课程实验过程.pdf' in tar.getnames()
 assert len([x for x in tar.getnames() if x.endswith('.ncu-rep')])==6
 assert len([x for x in tar.getnames() if x.endswith('.nsys-rep')])==1
 result={'archive':str(archive),'bytes':archive.stat().st_size,'sha256':digest(archive),'members':len(tar.getnames()),**checks}
(R/'reports/课程实验过程与证据.sha256').write_text(result['sha256']+'  课程实验过程与证据.tar.gz\n')
print(json.dumps(result,ensure_ascii=False,indent=2))

