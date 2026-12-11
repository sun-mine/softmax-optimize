import hashlib,inspect,json,platform,subprocess
from pathlib import Path
import torch,transformers
from benchmarks.common import environment
from transformers.models.qwen3 import modeling_qwen3
from transformers.integrations.sdpa_attention import sdpa_attention_forward
r=environment()
for name,cmd in [('nvidia_smi',['nvidia-smi']),('nvcc',['/usr/local/cuda/bin/nvcc','--version']),('gcc',['g++-12','--version']),('pip_freeze',['python','-m','pip','freeze'])]:
 p=subprocess.run(cmd,capture_output=True,text=True);r[name]={'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
base=Path('/home/shipl/data/llm/Qwen-suggestion/Qwen3-8B')
r['model_path']=str(base);r['model_identity']='Qwen/Qwen3-8B (post-trained), provided local checkpoint; not Qwen3-8B-Base'
r['model_config']=json.loads((base/'config.json').read_text())
r['manifest']={f.name:{'size':f.stat().st_size} for f in base.glob('*.safetensors')}
for f in ['config.json','model.safetensors.index.json','tokenizer_config.json']:
 r['manifest'][f]={'sha256':hashlib.sha256((base/f).read_bytes()).hexdigest()}
Path('results/environment_full.json').write_text(json.dumps(r,indent=2,ensure_ascii=False))
Path('results/transformers_attention_source.txt').write_text(inspect.getsource(modeling_qwen3.eager_attention_forward)+'\n'+inspect.getsource(modeling_qwen3.Qwen3Attention.forward)+'\n'+inspect.getsource(sdpa_attention_forward))
print('Saved environment_full.json and exact installed attention source')
