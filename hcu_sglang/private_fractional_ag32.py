"""Private model-test entry for qualified exact 1D all-gather sizes."""
import logging,os
_logged=set()
def try_all_gather(group,output,input):
 if os.environ.get('HCU_KIMI31_AITER_AG32')!='1':return False
 from hcu_sglang.fractional_ag32_runtime import eligible,gather,inspect
 comm=getattr(group,'ca_comm',None)
 if not eligible(comm,output,input):return False
 import torch
 if not getattr(comm,'_fractional_ag32_verified',False):
  if torch.cuda.is_current_stream_capturing():raise RuntimeError('fractional AG32 ABI must be checked before capture')
  if not torch.cuda.get_device_properties(input.device).gcnArchName.startswith('gfx938'):raise RuntimeError('fractional AG32 qualified on gfx938 only')
  comm._fractional_ag32_identity=inspect(comm);comm._fractional_ag32_verified=True
  logging.getLogger(__name__).info('Kimi31 fractional AG32 ABI verified rank=%d world=%d',comm.rank,comm.world_size)
 key=(comm.rank,input.numel())
 if key not in _logged:
  logging.getLogger(__name__).info('Kimi31 fractional AG32 hit rank=%d elements=%d blocks=32',*key);_logged.add(key)
 gather(comm,output,input,32)
 return True
