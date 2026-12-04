"""Copy into private hcu_sglang only after qualification; call at AG entry."""
import os
from functools import lru_cache
import logging
_logged_shapes=set()

@lru_cache(maxsize=1)
def _config():
    import json
    from pathlib import Path
    path=os.environ.get('HCU_KIMI31_AITER_AG32_CONFIG')
    if not path:
        return dict.fromkeys(('1', '2', '3', '4', '5', '6', '8', '12', '16', '24', '32', '48'), 32)
    data=json.loads(Path(path).read_text())
    if data.get('approved_for_model_test') is not True:raise RuntimeError('AG32 config unqualified')
    return data['blocks_by_tokens']

def try_all_gather(group,output,input):
    if os.environ.get('HCU_KIMI31_AITER_AG32')!='1':return False
    from hcu_adapter.aiter.ag32 import eligible, gather, inspect
    comm=getattr(group,'ca_comm',None)
    if not eligible(comm,output,input):return False
    import torch
    mapping=_config();block=mapping.get(str(input.shape[0]))
    if block is None:return False
    if not getattr(comm,'_private_ag32_verified',False):
        if torch.cuda.is_current_stream_capturing():raise RuntimeError('AG32 ABI must be checked before capture')
        if not torch.cuda.get_device_properties(input.device).gcnArchName.startswith('gfx938'):
            raise RuntimeError('AG32 kernel qualified on gfx938 only')
        comm._private_ag32_identity=inspect(comm)
        comm._private_ag32_verified=True
        logging.getLogger(__name__).info(
            "Kimi31 AITER AG32 ABI verified rank=%d world=%d device=%s",
            comm.rank,comm.world_size,input.device)
    key=(input.shape[0],int(block))
    if key not in _logged_shapes:
        logging.getLogger(__name__).info(
            "Kimi31 AITER AG32 hit rank=%d world=%d M=%d H=7168 blocks=%d",
            comm.rank,comm.world_size,*key)
        _logged_shapes.add(key)
    gather(comm,output,input,int(block))
    return True
