"""Add effective CUDA launch metadata without changing measured timings."""
import csv,json,shutil
from pathlib import Path
for path in [Path('results/kernel_results.csv'),Path('results/thread_sweep/kernel_results.csv')]:
 if not path.exists():continue
 with path.open() as f:rows=list(csv.DictReader(f))
 tablepath=path.parent/'kernel_dispatch.json'
 if not tablepath.exists():tablepath=path.parent/'dispatch.json'
 device_tables=json.loads(tablepath.read_text()).get('devices',{}) if tablepath.exists() else {}
 table=next(iter(device_tables.values()),{})
 for r in rows:
  v=r['variant'];n=int(r['N']);b=int(r['block_size']);selected=v
  r['phase']='validation' if v in ('adaptive','pytorch_validation') else 'tuning'
  if v=='adaptive':
   entry=table.get(f'{r["dtype"]}:{r["M"]}:{n}',{})
   selected=entry.get('variant','unknown');b=entry.get('block_size',b);r['selected_variant']=selected;r['selected_block_size']=b
  r['effective_kernel']='block' if selected=='warp' and n>1024 else selected
  r['effective_block_size']=min(b,256) if selected=='warp' and n<=1024 else (256 if selected=='naive' else (b if selected in ('block','warp','vectorized','online') else ''))
 backup=path.with_suffix('.pre_annotation.csv')
 if not backup.exists():shutil.copy2(path,backup)
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
 print('Annotated',path)
