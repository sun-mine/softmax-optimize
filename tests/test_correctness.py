import pytest
import torch
import fastsoftmax as fs
DTYPES=[torch.float32,torch.float16,torch.bfloat16]
VARIANTS=['naive','block','warp','vectorized','online','adaptive']
TOL={torch.float32:(1e-5,1e-5),torch.float16:(5e-4,2e-3),torch.bfloat16:(4e-3,2e-2)}
def check(out,ref,dtype):
    a,r=TOL[dtype];torch.testing.assert_close(out,ref,atol=a,rtol=r,equal_nan=True)
    assert out.dtype==ref.dtype
@pytest.mark.parametrize('dtype',DTYPES)
@pytest.mark.parametrize('variant',VARIANTS)
@pytest.mark.parametrize('n',[1,32,127,513,1025,2049,4097,8192,16384])
def test_shapes(dtype,variant,n):
    torch.manual_seed(42);x=torch.randn(33,n,device='cuda',dtype=dtype)
    check(fs.softmax(x,variant=variant),x.float().softmax(-1).to(dtype),dtype)
@pytest.mark.parametrize('dtype',DTYPES)
@pytest.mark.parametrize('variant',VARIANTS)
def test_numerical_contract(dtype,variant):
    x=torch.tensor([[10000.,9999.,-10000.,0.],[-10000.,-9999.,-10001.,-10002.],[-float('inf')]*4,[torch.finfo(dtype).min]*4,[0.,-float('inf'),2.,-float('inf')],[float('inf'),0.,-1.,2.],[float('nan'),0.,1.,2.]],device='cuda',dtype=dtype)
    check(fs.softmax(x,variant=variant),x.float().softmax(-1).to(dtype),dtype)
@pytest.mark.parametrize('dtype',DTYPES)
@pytest.mark.parametrize('shape',[(2,4,17,127),(1,4,1,513),(2,4,3,1025)])
@pytest.mark.parametrize('mask_kind',['none','causal','padding','all_inf','finite_min','broadcast','head'])
def test_fused(dtype,shape,mask_kind):
    torch.manual_seed(17);b,h,q,k=shape;x=torch.randn(shape,device='cuda',dtype=dtype);mask=None
    if mask_kind!='none':
        mask=torch.zeros((b,1,q,k),device='cuda',dtype=dtype)
        if mask_kind=='causal':
            blocked=torch.arange(k,device='cuda')[None,:]>(torch.arange(q,device='cuda')[:,None]+k-q);mask.masked_fill_(blocked,-float('inf'))
        elif mask_kind=='padding':mask[...,:7]=-float('inf')
        elif mask_kind=='all_inf':mask.fill_(-float('inf'))
        elif mask_kind=='finite_min':mask.fill_(torch.finfo(dtype).min)
        elif mask_kind=='broadcast':mask=mask[:1,:,:1,:];mask[...,::3]=-float('inf')
        elif mask_kind=='head':mask=mask.expand(b,h,q,k).contiguous();mask[:,1,:,::2]=-float('inf')
    scale=0.08838834764831845;ref=x*scale
    if mask is not None:ref=ref+mask
    check(fs.fused_softmax(x,mask,scale),ref.float().softmax(-1).to(dtype),dtype)
def test_nondefault_stream():
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x=torch.randn(64,1025,device='cuda');x.mul_(7);out=fs.softmax(x);ref=x.softmax(-1)
    stream.synchronize();torch.testing.assert_close(out,ref)
def test_fallback_and_grad():
    for x in [torch.randn(4,5),torch.randn(4,5,device='cuda').t(),torch.randn(2,20000,device='cuda')]:check(fs.softmax(x),x.softmax(-1),x.dtype)
    x=torch.randn(4,7,device='cuda',requires_grad=True);y=fs.softmax(x);y.square().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
def test_empty():
    for shape in [(0,7),(3,0)]:
        x=torch.empty(shape,device='cuda');assert fs.softmax(x).shape==shape

@pytest.mark.parametrize('variant',['block','warp','vectorized','online'])
@pytest.mark.parametrize('block_size',[32,64,128,256,512,1024])
@pytest.mark.parametrize('n',[32,128,513,4097])
def test_block_configurations(variant,block_size,n):
    for _ in range(3):
        x=torch.randn(257,n,device='cuda')
        check(fs.softmax(x,variant=variant,block_size=block_size),x.softmax(-1),x.dtype)

def test_graph_replay_rewrites_output():
    x=torch.randn(257,513,device='cuda');ref=x.softmax(-1)
    for variant in VARIANTS:
        stream=torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for _ in range(3):fs.softmax(x,variant=variant)
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):out=fs.softmax(x,variant=variant)
        out.fill_(float('nan'));graph.replay();torch.cuda.synchronize()
        torch.testing.assert_close(out,ref)

@pytest.mark.parametrize('dtype',DTYPES)
@pytest.mark.parametrize('n',[128,513,1025])
def test_vectorized_offset(dtype,n):
    x=torch.randn(33*n+1,device='cuda',dtype=dtype)[1:].view(33,n)
    assert x.is_contiguous() and x.storage_offset()==1
    check(fs.softmax(x,variant='vectorized'),x.float().softmax(-1).to(dtype),dtype)

def test_vectorized_half_odd_row_special_values():
    dtype = torch.float16
    inputs = torch.randn((9, 1025), device="cuda", dtype=dtype)
    inputs[0, -1] = float("nan")
    inputs[1, 0] = float("inf")
    inputs[2, 33] = float("nan")
    inputs[3, 511] = float("-inf")
    inputs[4].fill_(float("-inf"))
    inputs[5].fill_(torch.finfo(dtype).min)
    inputs[6, -1] = torch.finfo(dtype).max
    check(fs.softmax(inputs, variant="vectorized"), inputs.float().softmax(-1).to(dtype), dtype)

def test_fallback_dtype_contract():
    x=torch.tensor([[100000000.,100000001.,100000002.]],dtype=torch.float64)
    torch.testing.assert_close(fs.softmax(x),x.softmax(-1),atol=1e-14,rtol=1e-14)
    with pytest.raises(RuntimeError):fs.softmax(torch.tensor([1,2,3]))
