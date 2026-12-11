"""CUDA Graph GPU timing is reported separately from synchronized API timing."""
import json, platform, statistics, time
from pathlib import Path
import torch
DTYPES={'float32':torch.float32,'float16':torch.float16,'bfloat16':torch.bfloat16}
def measure(fn,warmup=100,repeats=1000,batches=5):
    for _ in range(warmup):fn()
    torch.cuda.synchronize()
    inner=min(20,repeats);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(inner):out=fn()
    out.fill_(float("nan"))
    graph.replay();torch.cuda.synchronize()
    torch.testing.assert_close(out, fn(), equal_nan=True)
    replay_count=max(1,repeats//batches//inner);samples=[]
    for _ in range(batches):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(replay_count):graph.replay()
        b.record();b.synchronize();samples.append(a.elapsed_time(b)*1000/replay_count/inner)
    wall_iterations=min(100,repeats)
    torch.cuda.synchronize();start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start.record();t=time.perf_counter()
    for _ in range(wall_iterations):fn()
    end.record();end.synchronize();eager_us=start.elapsed_time(end)*1000/wall_iterations
    wall_us=(time.perf_counter()-t)*1e6/wall_iterations
    return dict(gpu_us=statistics.median(samples),graph_gpu_us=statistics.median(samples),gpu_min_us=min(samples),gpu_max_us=max(samples),gpu_samples_us=json.dumps(samples),api_us=wall_us,eager_event_us=eager_us,measured_calls=batches*replay_count*inner,warmup=warmup)
def environment():
    import transformers
    p=torch.cuda.get_device_properties(0)
    return {'python':platform.python_version(),'torch':torch.__version__,'transformers':transformers.__version__,'torch_cuda':torch.version.cuda,'gpu':p.name,'capability':list(torch.cuda.get_device_capability()),'total_memory':p.total_memory,'platform':platform.platform(),'timing':'CUDA Graph device time; synchronized Python loop API time separately'}
def write_csv(path,rows):
    import csv
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
