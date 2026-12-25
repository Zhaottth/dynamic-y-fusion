"""沿字符位置递推 Y-1。Windows CUDA 用 PyTorch 随附的 NVRTC，其他设备可用纯 PyTorch。"""
import ctypes as ct
import functools
from pathlib import Path
import sys

import torch


def reference(x, u, v):
    """返回当前输入可用的记忆，最后一个输入不会作用于窗口内的预测。"""
    state = torch.zeros_like(x[:, 0])
    saved = [state]
    for value in x[:, :-1].unbind(dim=1):
        state = torch.tanh(u * value + v * state)
        saved.append(state)
    return torch.stack(saved, dim=1)


_SOURCE = r"""
extern "C" __global__ void remember(const float *x, const float *u, const float *v,
                                    float *s, int B, int T, int C) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= B*C) return;
    int i = lane % C, off = (lane / C) * T*C + i;
    float a = u[i], b = v[i], h = 0.f;
    s[off] = h;
    for (int t=1; t<T; ++t) {
        h = tanhf(a * x[off] + b * h);
        off += C;
        s[off] = h;
    }
}
extern "C" __global__ void reverse_memory(const float *x, const float *u, const float *v,
        const float *s, const float *grad, float *dx, float *du, float *dv, int B, int T, int C) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= B*C) return;
    int i = lane % C, off = ((lane / C + 1) * T - 1) * C + i;
    float a = u[i], b = v[i], carry = 0.f, gu = 0.f, gv = 0.f;
    dx[off] = 0.f;
    for (int t=T-1; t>0; --t) {
        float h = s[off];
        float d = (grad[off] + carry) * (1.f - h*h);
        off -= C;
        dx[off] = d*a;
        gu += d*x[off];
        gv += d*s[off];
        carry = d*b;
    }
    du[lane] = gu;
    dv[lane] = gv;
}
"""


def _checked(status):
    if status:
        raise RuntimeError(f"CUDA / NVRTC 返回错误 {status}")


@functools.lru_cache(maxsize=None)
def _kernels(device):
    # 所有源码均在本文件，编译结果只存在当前进程，不写入系统目录。
    lib = Path(torch.__file__).parent / "lib"
    nv = ct.CDLL(str(next(lib.glob("nvrtc64_*.dll"))))
    driver = ct.WinDLL("nvcuda.dll")
    program = ct.c_void_p()
    _checked(nv.nvrtcCreateProgram(ct.byref(program), _SOURCE.encode(), b"memory.cu", 0, None, None))
    major, minor = torch.cuda.get_device_capability(device)
    opts = (ct.c_char_p*2)(f"--gpu-architecture=compute_{major}{minor}".encode(), b"--fmad=false")
    try:
        status = nv.nvrtcCompileProgram(program,len(opts),opts)
        size = ct.c_size_t()
        if status:
            nv.nvrtcGetProgramLogSize(program,ct.byref(size))
            buf = ct.create_string_buffer(size.value)
            nv.nvrtcGetProgramLog(program,buf)
            raise RuntimeError(buf.value.decode(errors="replace"))
        _checked(nv.nvrtcGetPTXSize(program,ct.byref(size)))
        ptx = ct.create_string_buffer(size.value)
        _checked(nv.nvrtcGetPTX(program,ptx))
    finally:
        nv.nvrtcDestroyProgram(ct.byref(program))
    module = ct.c_void_p()
    context = ct.c_void_p()
    _checked(driver.cuCtxGetCurrent(ct.byref(context)))
    if not context.value:
        raise RuntimeError("CUDA 主上下文尚未建立")
    _checked(driver.cuModuleLoadData(ct.byref(module),ptx))
    funcs = {}
    for name in ("remember","reverse_memory"):
        f = ct.c_void_p()
        _checked(driver.cuModuleGetFunction(ct.byref(f),module,name.encode()))
        funcs[name] = f
    return driver, module, funcs, context


def _call(name, x, *others):
    b,t,c = x.shape
    with torch.cuda.device(x.device):
        driver, module, funcs, context = _kernels(x.device)
        args = [ct.c_void_p(p.data_ptr()) for p in (x,*others)]
        args += [ct.c_int(n) for n in (b,t,c)]
        params = (ct.c_void_p*len(args))(*(ct.addressof(a) for a in args))
        stream = ct.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
        # PyTorch 的反向计算线程可能尚未绑定 CUDA 上下文。
        _checked(driver.cuCtxPushCurrent_v2(context))
        try:
            _checked(driver.cuLaunchKernel(funcs[name],(b*c+127)//128,1,1,128,1,1,0,stream,params,None))
        finally:
            popped = ct.c_void_p()
            _checked(driver.cuCtxPopCurrent_v2(ct.byref(popped)))


class _Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, u, v):
        state = torch.empty_like(x)
        _call("remember",x,u,v,state)
        ctx.save_for_backward(x,u,v,state)
        return state

    @staticmethod
    def backward(ctx, grad):
        x,u,v,s = ctx.saved_tensors
        dx = torch.empty_like(x)
        du = x.new_empty(x.shape[0],x.shape[-1])
        dv = torch.empty_like(du)
        _call("reverse_memory",x,u,v,s,grad.contiguous(),dx,du,dv)
        return dx, du.sum(0), dv.sum(0)


def scan(x, u, v):
    if x.ndim != 3 or x.shape[1] < 1 or u.shape != (x.shape[2],) or u.shape != v.shape:
        raise ValueError("记忆的形状应为 X[批量,时间,通道]，U、V[通道]")
    if sys.platform == "win32" and x.is_cuda and x.dtype == torch.float32 and x.numel():
        if any(p.device!=x.device or p.dtype!=x.dtype for p in (u,v)):
            raise ValueError("X、U、V 需要相同的设备和类型")
        return _Scan.apply(x.contiguous(),u.contiguous(),v.contiguous())
    return reference(x,u,v)
