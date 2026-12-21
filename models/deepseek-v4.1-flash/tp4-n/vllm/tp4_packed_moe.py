"""In-memory layout for the SM80 384-expert target model on TP4.
The checkpoint and draft model always keep their native layouts.
"""
from functools import lru_cache
from pathlib import Path
import torch
from vllm.logger import init_logger
log = init_logger(__name__)
_up = (384, 320, 2304)
_down = (384, 36, 10240)
_packed: set[tuple[int,int]] = set()

@lru_cache(None)
def load():
    lib = Path(__file__).parent
    torch.ops.load_library(str(lib / "_tp4_packed_moe.so"))
    torch.ops.load_library(str(lib / "_tp4_marlin_mxfp4.so"))
    assert torch.ops._tp4mx.tp4_mx_marlin.default is not None
    assert torch.ops._tp4_packed_moe.gemm.default is not None
    return torch.ops._tp4_packed_moe

def matches(w1,w2):
    return w1.shape == _up and w2.shape == _down

def selected(w1,w2):
    if not matches(w1,w2):
        return False
    if (w1.data_ptr(),w2.data_ptr()) not in _packed:
        raise RuntimeError("Unregistered TP4 expert storage")
    return True

def prepare(layer):
    w1,w2 = layer.w13_weight,layer.w2_weight
    if not matches(w1,w2):
        return
    skey = (w1.data_ptr(),w2.data_ptr())
    if skey in _packed:
        raise RuntimeError("TP4 weights already converted")
    if not (w1.is_cuda and w2.device==w1.device and w1.is_contiguous()
            and w2.is_contiguous() and w1.dtype==w2.dtype==torch.int32
            and torch.cuda.get_device_capability(w1.device)==(8,0)
            and layer.w13_weight_scale.dtype==layer.w2_weight_scale.dtype==torch.float8_e8m0fnu):
        raise RuntimeError(f"Incompatible tier or format for TP4 bit layout: {w1.device} {w2.device} {w1.dtype} {w2.dtype} {w1.stride()} {w2.stride()} {layer.w13_weight_scale.dtype} {layer.w2_weight_scale.dtype}")
    # In-place, one word per lane. Neither extra model-sized tensors nor
    # any modification to checkpoint data are involved.
    with torch.no_grad(), torch.cuda.device(w1.device):
        ops=load()
        ops.pack_(w1)
        ops.pack_(w2)
    _packed.add(skey)
    if len(_packed) in (1,40):
        log.info("TP4 packed target layers ready=%d",len(_packed))

def prefill(a, out, w, bias, scales, global_scale, zeros, workspace,
            sorted_ids, eids, padded, weights, *, moe_block_size, top_k,
            mul_topk_weights, b_q_type, size_m, size_n, size_k, use_atomic_add,
            use_fp32_reduce, is_zp_float, thread_k=-1, thread_n=-1, blocks_per_sm=-1):
    from vllm.scalar_type import scalar_types
    if not (a.dtype==torch.bfloat16 and b_q_type==scalar_types.float4_e2m1f
            and scales.dtype==torch.float8_e8m0fnu and zeros is None
            and bias is None and global_scale is None and w.shape in (_up,_down)):
        raise RuntimeError("Incompatible packed Marlin projection")
    return torch.ops._tp4mx.tp4_mx_marlin(
        a,out,w,bias,scales,global_scale,zeros,workspace,sorted_ids,eids,
        padded,weights,moe_block_size,top_k,mul_topk_weights,b_q_type.id,
        size_m,size_n,size_k,use_atomic_add,use_fp32_reduce,is_zp_float,
        thread_k,thread_n,blocks_per_sm)

def split_prefill(block_lists, *args, **kwargs):
    # Exactly the block lists and order used by vLLM's moe_prefill.split_gemm.
    mutable = list(args)
    for bs, sorted_ids, expert_ids, ntpp in block_lists:
        mutable[8:11] = [sorted_ids, expert_ids, ntpp]
        kwargs["moe_block_size"] = bs
        prefill(*mutable, **kwargs)
    return mutable[1]
