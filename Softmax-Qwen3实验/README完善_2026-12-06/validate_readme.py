import ast, csv, hashlib, json, re, subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
doc=(root/'README.after.md').read_text()
blocks=re.findall(r'^\x60\x60\x60(\w+)\n(.*?)^\x60\x60\x60', doc, re.S|re.M)
for lang, content in blocks:
    if lang=='python': ast.parse(content)
    if lang=='bash':
        p=subprocess.run(['bash','-n'],input=content,text=True,capture_output=True)
        assert p.returncode==0,p.stderr
relative=sorted(set(x for x in re.findall(r'\]\(([^)]+)\)',doc) if not x.startswith(('http:','https:','#'))))
raw=sorted(set(re.findall(r'\x60((?:results|reports)/[^\x60]+\.(?:ncu-rep|nsys-rep))\x60',doc)))
result={'code_blocks_seen':len(blocks),'bash_blocks_checked':sum(lang=='bash' for lang,_ in blocks),'python_blocks_checked':sum(lang=='python' for lang,_ in blocks),'relative_links':relative,'raw_report_paths':raw}
rows=list(csv.DictReader((root/'remote_snapshot/results/cache_optimization_20261206/operator_summary.csv').open()))
lookup={(r['M'],r['N'],r['fused'],r['variant']):r for r in rows}
result['operator_cells_checked']=0
for line in doc.splitlines():
    if re.match(r'^\| \d+×\d+ \|',line):
        cols=[c.strip() for c in line.split('|')[1:-1]]
        m,n=cols[0].split('×')
        if len(cols)!=7: continue
        for cell,(fused,variant) in zip(cols[1:],[(f,v) for f in ('False','True') for v in ('torch_fp32_reference','compatible','compatible_smem_exp')]):
            key=(m,n,fused,variant)
            assert float(cell)==round(float(lookup[key]['graph_gpu_us']),3),(key,cell)
            result['operator_cells_checked']+=1
modelrows=list(csv.DictReader((root/'remote_snapshot/results/cache_optimization_20261206/model_aggregate.csv').open()))
modelmap={(r['input_length'],r['backend']):r for r in modelrows}
backend={'PyTorch Eager':'eager','PyTorch SDPA':'sdpa','原 Fused':'fused','S2 Fused':'fused_smem_exp'}
result['model_rows_checked']=0
for line in doc.splitlines():
    if re.match(r'^\| (2048|4096) \|',line):
        c=[x.strip().replace('**','') for x in line.split('|')[1:-1]]
        if len(c)!=4 or c[1] not in backend: continue
        r=modelmap[(c[0],backend[c[1]])]
        if c[2]=='OOM': assert r['status']=='oom'
        else:
            assert float(c[2])==round(float(r['e2e_wall_ms_median']),3)
            assert float(c[3])==round(float(r['ttft_wall_ms_median']),3)
        result['model_rows_checked']+=1
result['v1_ratios']=[123.017282/33.166561,7.654400/6.338560]
result['sha256']=hashlib.sha256(doc.encode()).hexdigest()
result['passed']=True
(root/'static_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('relative_links','raw_report_paths')},ensure_ascii=False))

