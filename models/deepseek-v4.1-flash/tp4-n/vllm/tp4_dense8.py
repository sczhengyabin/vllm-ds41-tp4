"""Layout A for selected final Marlin weights of the dedicated SM80 model."""
from functools import lru_cache
import os
from pathlib import Path
import torch
from vllm.logger import init_logger

logger=init_logger(__name__)
_shapes=((1280, 8192), (1280, 12288), (2048, 5120), (5120, 1152), (5120, 1536))
_registered={}
_counts={}

@lru_cache(None)
def load():
    folder=Path(__file__).parent
    torch.ops.load_library(str(folder/'_tp4_dense8.so'))
    torch.ops.load_library(str(folder/'_tp4_marlin8.so'))
    assert torch.ops._tp4mx8.tp4_gemm8.default is not None
    assert torch.ops._tp4_dense8.dequant_layout.default is not None
    return torch.ops._tp4_dense8

def selected(w):
    if w.ndim!=2 or w.dtype!=torch.int32 or not w.is_cuda:
        return False
    rec=_registered.get(w.data_ptr())
    if rec is None:
        return False
    if tuple(w.shape)!=rec[0] or not w.is_contiguous():
        raise RuntimeError("Unexpected view of a packed MXFP8 matrix")
    return True

def prepare(layer,after_merge=False):
    # WqB may be combined with the index matrix, delaying its registration
    # until all merges are complete. Only final, independent allocations.
    if not getattr(layer,'_dense_mxfp8_ok',False):return
    k=layer.input_size_per_partition
    n=layer.output_size_per_partition
    if (k,n) not in _shapes or (k==1280)!=after_merge:return
    w=layer.weight
    s=layer.weight_scale
    if not (w.is_cuda and w.device==s.device and w.dtype==torch.int32
            and w.is_contiguous() and s.is_contiguous() and w.storage_offset()==0
            and w.untyped_storage().nbytes()==w.numel()*4
            and w.shape==(k//16,n*4) and s.shape==(k//32,n)
            and s.dtype==torch.float8_e8m0fnu and getattr(layer,'bias',None) is None
            and torch.cuda.get_device_capability(w.device)==(8,0)):return
    p=w.data_ptr()
    if p in _registered:
        raise RuntimeError("Attempt to repack an in-use matrix")
    with torch.no_grad(),torch.cuda.device(w.device):
        load().pack_(w)
    _registered[p]=(tuple(w.shape),s.data_ptr())
    _counts[k,n]=_counts.get((k,n),0)+1
    if _counts[k,n] in (1,8,32,40):
        logger.info("TP4 packed dense k=%s n=%s layers=%s",k,n,_counts[k,n])

def prepare_attention(attn):
    from vllm.distributed import get_tensor_model_parallel_world_size
    if get_tensor_model_parallel_world_size()!=4:return
    if getattr(attn,'_wq_b_idx_fused',False):
        layer=attn._wq_b_idx_layer
        if layer.weight is not attn._wq_b_idx_weight:return
    else:layer=attn.wq_b
    prepare(layer,after_merge=True)

def decoder(w,default):
    return load() if selected(w) else default()

def marlin(a,out,w,bias,scales,gscale,zeros,ws,btype,m,n,k,atomic,fp32,is_zp_float):
    from vllm.scalar_type import scalar_types
    if not (a.dtype==torch.bfloat16 and btype==scalar_types.float8_e4m3fn.id
            and _registered[w.data_ptr()][1]==scales.data_ptr()
            and bias is None and gscale is None and zeros is None
            and scales.dtype==torch.float8_e8m0fnu and (k,n) in _shapes
            and w.shape==(k//16,n*4) and not is_zp_float):
        raise RuntimeError("Unexpected dense MXFP8 format at prefill")
    return torch.ops._tp4mx8.tp4_gemm8(a,out,w,bias,scales,gscale,zeros,ws,btype,
                                      m,n,k,atomic,fp32,is_zp_float)

def dequant_into(w,s,out,n,k):
    if not ((k,n) in _shapes and _registered[w.data_ptr()][1]==s.data_ptr()
            and w.shape==(k//16,n*4) and s.shape==(k//32,n)
            and s.dtype==torch.float8_e8m0fnu and out.shape==(n,k)):
        raise RuntimeError("Unexpected dense MXFP8 format in cuBLAS path")
    load().dequant_layout(w,s,out,n,k)
