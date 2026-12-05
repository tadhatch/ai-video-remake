"""Exercise the FP16 primitives needed by the proposed stock graph."""
import json
import torch
import torch.nn.functional as F

assert torch.cuda.is_available(), 'CUDA is unavailable'
name = torch.cuda.get_device_name()
assert '2070 SUPER' in name.upper(), name
assert torch.cuda.get_device_capability() == (7, 5)
assert 'sm_75' in torch.cuda.get_arch_list()
x = torch.ones((1, 2, 3, 8, 8), device='cuda', dtype=torch.float16)
kernel = torch.ones((2, 2, 3, 3, 3), device='cuda', dtype=torch.float16)
y = F.conv3d(x, kernel, padding=1)
q = torch.ones((1, 2, 16, 16), device='cuda', dtype=torch.float16)
for output in (y, q @ q.transpose(-1, -2), F.scaled_dot_product_attention(q, q, q)):
    assert output.is_cuda and output.dtype == torch.float16 and output.isfinite().all()
torch.cuda.synchronize()
print(json.dumps({'gpu': name, 'capability': [7, 5], 'torch': torch.__version__, 'cuda': torch.version.cuda,
                  'arch_list': torch.cuda.get_arch_list(), 'fp16': ['conv3d', 'matmul', 'sdpa']}))
