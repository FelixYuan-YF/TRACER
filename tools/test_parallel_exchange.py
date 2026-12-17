"""Exact unequal-head sequence/head exchange integration test (torchrun)."""
import sys,json,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
if os.environ.get('EXCHANGE_BACKEND')=='nccl':
 os.environ['CUDA_VISIBLE_DEVICES']=os.environ['LOCAL_RANK'];os.environ['NCCL_P2P_DISABLE']='1'
import torch
import torch.distributed as dist
from runners.lingbot_context_parallel import exchange
backend=os.environ.get('EXCHANGE_BACKEND','gloo')
dist.init_process_group(backend);rank=dist.get_rank();size=dist.get_world_size()
for heads in (12,40):
 full=torch.arange(3*24*heads*8,dtype=torch.float32,device='cuda' if backend=='nccl' else 'cpu').view(3,24,heads,8)
 local=full.chunk(size,dim=1)[rank].contiguous()
 actual=exchange(local)
 counts=[heads//size+(i<heads%size) for i in range(size)]
 expected=full[:,:,sum(counts[:rank]):sum(counts[:rank+1])]
 torch.testing.assert_close(actual,expected,rtol=0,atol=0)
 torch.testing.assert_close(exchange(actual,True,heads),local,rtol=0,atol=0)
if rank==0:print(json.dumps(dict(ranks=size,heads=[12,40],exact=True)))
dist.destroy_process_group()
