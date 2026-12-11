"""Shadow custom normalization on identical eager activations; never benchmark."""
import json,sys
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import torch
import fastsoftmax as fs
from models.qwen3 import load_qwen3, fixed_token_batch, qwen3_attention_backend, last_logits_kwargs

@torch.inference_mode()
def main():
 fs.load_dispatch('results/dispatch.json')
 model,tok=load_qwen3();records=[]
 originals={'adaptive':fs.softmax,'fused':fs.fused_softmax}
 for length in [128,2048]:
  ids,mask=fixed_token_batch(tok,1,length)
  for backend in ['adaptive','fused']:
   layer=[0]
   def shadow(scores,*args,**kwargs):
    if backend=='fused':
     attn_mask,scale=args[:2];normalized=scores*scale
     if attn_mask is not None:normalized=normalized+attn_mask
    else:normalized=scores
    reference=normalized.softmax(-1,dtype=torch.float32).to(scores.dtype)
    candidate=originals[backend](scores,*args,**kwargs)
    delta=(candidate.float()-reference.float()).abs()
    mismatched=(candidate!=reference)
    active=normalized!=torch.finfo(normalized.dtype).min
    block=fs.softmax(normalized,variant='block',block_size=256) if backend=='fused' else None
    records.append({'active_mean_abs':delta[active].mean().item(),
      'max_row_l1':delta.sum(-1).max().item(),
      'active_mismatch_fraction':mismatched[active].float().mean().item(),
      'fused_equals_block_on_normalized':bool(torch.equal(candidate,block)) if block is not None else None,
      'length':length,'backend':backend,'layer':layer[0],
      'max_abs':delta.max().item(),'mean_abs':delta.mean().item(),
      'different_elements':mismatched.sum().item(),'elements':candidate.numel(),
      'within_operator_tolerance':bool(torch.allclose(candidate,reference,atol=.004,rtol=.02))})
    layer[0]+=1
    # Feeding eager probabilities forward isolates each layer from propagated error.
    return reference
   attr='softmax' if backend=='adaptive' else 'fused_softmax'
   with patch.object(fs,attr,shadow),qwen3_attention_backend(model,backend):
    model(input_ids=ids,attention_mask=mask,use_cache=False,**last_logits_kwargs(model,True))
   print(length,backend,'layers',layer[0],flush=True)
 Path('results/numerical_diagnostics.json').write_text(json.dumps({'method':'Shadow custom probabilities on identical eager activations and feed eager output to the next layer. This isolates local arithmetic disagreement; it does not relax model thresholds.','rows':records},indent=2))
if __name__=='__main__':main()
