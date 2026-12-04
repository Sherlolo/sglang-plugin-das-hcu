"""Exact 1D AG32 wrapper qualified for private model tests by full32 gpu-run1."""
import torch
import aiter_ag32_private as native
COUNTS=frozenset([5376,10752,21504])
def eligible(comm,output,input):
 return (comm is not None and not comm.disabled and comm.world_size==32
  and comm.transport=='fabric' and input.is_cuda and input.dtype==torch.bfloat16
  and output.dtype==input.dtype and input.device==output.device==comm.device
  and input.ndim==output.ndim==1 and input.numel() in COUNTS
  and output.numel()==input.numel()*32 and input.is_contiguous() and output.is_contiguous()
  and input.data_ptr()%16==output.data_ptr()%16==0
  and input.untyped_storage().data_ptr()!=output.untyped_storage().data_ptr())
def gather(comm,output,input,blocks=32):
 if not eligible(comm,output,input):raise ValueError('unqualified 1D AG32 precise experimental contract')
 staging=comm._pool['input']
 native.all_gather32(comm._ptr,input.data_ptr(),output.data_ptr(),input.numel(),staging.data_ptr,staging.max_size,torch.cuda.current_stream(input.device).cuda_stream,comm.rank,blocks)
 return output
def inspect(comm):return native.inspect_handle(comm._ptr,comm._pool['input'].data_ptr,comm.rank)
