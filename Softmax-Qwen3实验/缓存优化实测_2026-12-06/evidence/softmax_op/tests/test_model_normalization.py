"""BF16 model-normalization regression for the measured PyTorch 2.6 target.

The general API keeps tolerance-based tests. This suite deliberately checks
exact equality against the model's FP32-softmax-then-BF16 reference instead.
"""
import pytest
import torch
import fastsoftmax as fs

LENGTHS = [1, 16, 32, 128, 129, 512, 1024, 1025, 2048, 2049,
           4096, 4097, 6144, 8192, 12288, 14336, 16384]


def reference(x):
    return x.float().softmax(-1).to(x.dtype)


def require_target():
    assert torch.cuda.is_available(), 'This regression requires a real CUDA GPU'
    assert torch.__version__.split('+')[0] == '2.6.0', 'Exact layout targets PyTorch 2.6.0'


@pytest.mark.parametrize('length', LENGTHS)
@pytest.mark.parametrize('offset', [0, 1, 2, 3])
@pytest.mark.parametrize('causal', [False, True])
def test_compatible_bf16(length, offset, causal):
    require_target()
    g = torch.Generator(device='cuda').manual_seed(37 + length)
    base = torch.randn(37 * length + offset, device='cuda', dtype=torch.bfloat16, generator=g)
    x = base[offset:].view(37, length)
    if causal:
        masked = torch.arange(length, device='cuda')[None, :] > (torch.arange(37, device='cuda')[:, None] % length)
        x.masked_fill_(masked, torch.finfo(x.dtype).min)
    expected = reference(x)
    actual = fs.softmax(x, variant='compatible')
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize('length', LENGTHS)
@pytest.mark.parametrize('mask_kind', ['none', 'causal', 'all_min', 'all_inf'])
def test_fused_bf16(length, mask_kind):
    require_target()
    g = torch.Generator(device='cuda').manual_seed(91 + length)
    x = torch.randn(1, 4, 9, length, device='cuda', dtype=torch.bfloat16, generator=g)
    mask = None
    if mask_kind != 'none':
        mask = torch.zeros(1, 1, 9, length, device='cuda', dtype=x.dtype)
        if mask_kind == 'causal':
            masked = torch.arange(length, device='cuda')[None, :] > torch.arange(9, device='cuda')[:, None] % length
            mask.masked_fill_(masked, torch.finfo(x.dtype).min)
        else:
            mask.fill_(torch.finfo(x.dtype).min if mask_kind == 'all_min' else -torch.inf)
    scale = 0.08838834764831845
    normalized = x * scale
    if mask is not None:
        normalized = normalized + mask
    torch.testing.assert_close(fs.fused_softmax(x, mask, scale), reference(normalized), rtol=0, atol=0, equal_nan=True)


def test_compatible_current_stream():
    require_target()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.randn(1, 4, 9, 2049, device='cuda', dtype=torch.bfloat16)
        x.mul_(3)
        expected = reference(x)
        actual = fs.softmax(x, variant='compatible')
        fused = fs.fused_softmax(x, None, 0.5)
        fused_expected = reference(x * 0.5)
    stream.synchronize()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(fused, fused_expected, rtol=0, atol=0)


def test_compatible_cuda_graph_replay_writes_outputs():
    require_target()
    x = torch.randn(1, 4, 9, 2048, device='cuda', dtype=torch.bfloat16)
    warmup = torch.cuda.Stream()
    with torch.cuda.stream(warmup):
        fs.softmax(x, variant='compatible')
        fs.fused_softmax(x, None, 0.5)
    warmup.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = fs.softmax(x, variant='compatible')
        z = fs.fused_softmax(x, None, 0.5)
    x.add_(0.125)
    y.fill_(float('nan'))
    z.fill_(float('nan'))
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(y, reference(x), rtol=0, atol=0)
    torch.testing.assert_close(z, reference(x * 0.5), rtol=0, atol=0)
