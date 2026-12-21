"""QKV-A and Q/KV RMS, TP4 single-request decoder on the original SM80 pairs."""
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes as ct
from pathlib import Path
import torch
import torch.distributed as dist
from vllm.distributed import get_tp_group
from vllm.logger import init_logger

_log=init_logger(__name__)
_state=None
_scope=ContextVar("peer_project",default=None)

class Peer:
    def __init__(self):
        import torch.distributed._symmetric_memory as mem
        tp=get_tp_group()
        group=tp.device_group
        device=tp.device
        rank=tp.rank_in_group
        if tp.world_size!=4 or torch.cuda.get_device_capability(device)!=(8,0):
            raise RuntimeError("Expected single-node TP4 on SM80")
        self.parity=rank&1
        self.sms=torch.cuda.get_device_properties(device).multi_processor_count
        # Each captured height owns a separate packet ring. Every live word
        # in that ring is replaced at least once every four uses, including
        # across uint32 wrap, even if one height is unused for weeks.
        self.words=32+4*8*448
        self.inbox=mem.empty(3*self.words,dtype=torch.int64,device=device)
        self.h=mem.rendezvous(self.inbox,group)
        self.inbox.zero_()
        self.other=self.h.buffer_ptrs[rank^1]
        self.part=torch.full((3*8*1792,),-1,dtype=torch.int32,device=device)
        self.fn=ct.CDLL(str(Path(__file__).with_name('_tp4_qkv_norm.so'))).near_norm
        self.fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*5+[ct.c_int,ct.c_void_p,ct.c_int,
            ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int]+[ct.c_void_p]*4+[ct.c_float]
        self.fn.restype=ct.c_int
        self.nt=0
        torch.cuda.synchronize(device)
        dist.barrier(group=group)
        torch.cuda.synchronize(device)
        _log.info("TP4 paired projection ready on rank %s with peer %s",rank,rank^1)
    def project(self,layer,x):
        la=layer.fused_wqa_wkv
        m=x.shape[0]
        w,sc=la.weight,la.weight_scale
        qg,kg=layer.q_norm.weight,layer.kv_norm.weight
        if not (
            x.ndim==2 and m in (4,5,6) and x.shape[1]==5120 and x.dtype==torch.bfloat16
            and x.is_cuda and x.device==self.part.device and x.is_contiguous() and x.data_ptr()%16==0
            and getattr(la,"_dense_mxfp8_ok",False) and not layer._can_fuse_query_quant
            and la.bias is None and w.shape==(320,7168) and w.dtype==torch.int32
            and sc.shape==(160,1792) and sc.dtype==torch.float8_e8m0fnu
            and qg.shape==(1280,) and kg.shape==(512,) and qg.dtype==kg.dtype==x.dtype
            and all(t.device==x.device and t.is_contiguous() and t.data_ptr()%16==0
                    for t in (w,sc,qg,kg))
        ):
            raise RuntimeError(f"Unexpected TP4 QKV inputs {x.shape} {x.stride()} {w.shape} "
                               f"{sc.shape} {sc.dtype} {qg.shape} {kg.shape} "
                               f"{getattr(la,'_dense_mxfp8_ok',False)} {layer._can_fuse_query_quant}")
        raw=x.new_empty((m,1792))
        q=x.new_empty((m,1280))
        kv=x.new_empty((m,512))
        stream=torch.cuda.current_stream(x.device).cuda_stream
        shift=(m-4)*self.words*8
        rc=self.fn(2106,m,self.sms,x.data_ptr(),w.data_ptr(),sc.data_ptr(),raw.data_ptr(),
                   self.part.data_ptr(),self.part.numel(),stream,self.parity,
                   self.inbox.data_ptr()+shift,self.other+shift,0,3,qg.data_ptr(),kg.data_ptr(),
                   q.data_ptr(),kv.data_ptr(),layer.eps)
        if rc:raise RuntimeError(f"TP4 paired projection failed {rc}")
        self.nt+=1
        return q,None,kv

@contextmanager
def projection():
    global _state
    if _state is None:
        assert not torch.cuda.is_current_stream_capturing()
        _state=Peer()
    _state.nt=0
    handle=_scope.set(_state)
    try:
        yield
        if _state.nt!=40:raise RuntimeError(f"TP4 paired layer count {_state.nt}")
    finally:
        _scope.reset(handle)
