"""Platform-compiled native CUDA C++ / PTX JIT loader backed by bundled NVRTC + CUDA driver API.

Zero external `nvcc` / `cl.exe` required: uses PyTorch's bundled `nvrtc64_*.dll` / `libnvrtc.so*`
and the system CUDA driver (`nvcuda.dll` / `libcuda.so.1`) to compile architecture-specific
CUBINs (e.g., `sm_120a` on RTX 5090 with hardware `cvt.rn.f16x2.e2m1x2` & `cvt.rn.f16x2.e4m3x2`),
caches them on disk under `~/.cache/radan_engine/cubins/<arch>/`, and launches directly on
PyTorch's current CUDA stream (100% compatible with `torch.cuda.CUDAGraph`).
"""

from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import sys
from pathlib import Path
from typing import Any

import torch

_NVRTC: ctypes.CDLL | None = None
_NVCUDA: ctypes.CDLL | None = None
_INIT_TRIED = False
_INIT_OK = False
_ARCH_STR: str | None = None
_SM_CAP: tuple[int, int] | None = None
_MODULES: dict[str, "CudaModule"] = {}
_CACHE_ROOT = Path(os.path.expanduser("~")) / ".cache" / "radan_engine" / "cubins"


def _find_nvrtc() -> str | None:
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    venv_lib = Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib"
    candidates: list[str] = []
    for base in (torch_lib, venv_lib):
        if not base.exists():
            continue
        if sys.platform == "win32":
            # Prefer primary nvrtc64_*.dll (not .alt.dll)
            dlls = sorted(glob.glob(str(base / "nvrtc64_*.dll")))
            primary = [d for d in dlls if ".alt." not in os.path.basename(d).lower()]
            candidates.extend(primary or dlls)
        else:
            candidates.extend(sorted(glob.glob(str(base / "libnvrtc.so*"))))
    return candidates[0] if candidates else None


def _ensure_init() -> bool:
    global _INIT_TRIED, _INIT_OK, _NVRTC, _NVCUDA, _ARCH_STR, _SM_CAP
    if _INIT_TRIED:
        return _INIT_OK
    _INIT_TRIED = True
    if not torch.cuda.is_available():
        return False
    try:
        cap = torch.cuda.get_device_capability()
        _SM_CAP = cap
        maj, mn = cap
        # Use architecture-accelerated target (`sm_XXa`) on Hopper/Blackwell (SM >= 90)
        _ARCH_STR = f"sm_{maj}{mn}a" if maj >= 9 else f"sm_{maj}{mn}"
        nvrtc_path = _find_nvrtc()
        if nvrtc_path is None:
            return False
        if sys.platform == "win32":
            # Ensure bundled nvrtc-builtins64_*.dll resolves cleanly
            os.add_dll_directory(os.path.dirname(nvrtc_path))
            _NVRTC = ctypes.WinDLL(nvrtc_path)
            _NVCUDA = ctypes.WinDLL("nvcuda.dll")
        else:
            _NVRTC = ctypes.CDLL(nvrtc_path)
            _NVCUDA = ctypes.CDLL("libcuda.so.1")
        _bind_prototypes(_NVRTC, _NVCUDA)
        _INIT_OK = True
    except Exception:
        _INIT_OK = False
    return _INIT_OK


def _bind_prototypes(nvrtc: ctypes.CDLL, nvcuda: ctypes.CDLL) -> None:
    nvrtc.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_char_p),
    ]
    nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
    nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
    nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
    nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetProgramLog.restype = ctypes.c_int
    nvrtc.nvrtcGetCUBINSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetCUBINSize.restype = ctypes.c_int
    nvrtc.nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetCUBIN.restype = ctypes.c_int
    nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    nvrtc.nvrtcDestroyProgram.restype = ctypes.c_int

    nvcuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    nvcuda.cuModuleLoadData.restype = ctypes.c_int
    nvcuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    nvcuda.cuModuleGetFunction.restype = ctypes.c_int
    nvcuda.cuLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
    ]
    nvcuda.cuLaunchKernel.restype = ctypes.c_int
    nvcuda.cuMemHostGetDevicePointer_v2.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    nvcuda.cuMemHostGetDevicePointer_v2.restype = ctypes.c_int
    if hasattr(nvcuda, "cuFuncSetAttribute"):
        nvcuda.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        nvcuda.cuFuncSetAttribute.restype = ctypes.c_int


def target_arch() -> str | None:
    return _ARCH_STR if _ensure_init() else None


def has_cuda_jit() -> bool:
    return _ensure_init()


def has_sm120_jit() -> bool:
    if os.environ.get("RADAN_DISABLE_SM120_JIT") == "1":
        return False
    return _ensure_init() and _SM_CAP is not None and _SM_CAP >= (12, 0)


def get_uva_device_ptr(pinned_tensor: torch.Tensor) -> int:
    """Return the 64-bit CUDA device pointer for a pinned host tensor (zero-copy UVA)."""
    if not _ensure_init() or _NVCUDA is None:
        raise RuntimeError("CUDA driver API unavailable")
    dev_ptr = ctypes.c_uint64(0)
    rc = _NVCUDA.cuMemHostGetDevicePointer_v2(
        ctypes.byref(dev_ptr),
        ctypes.c_void_p(pinned_tensor.data_ptr()),
        ctypes.c_uint(0),
    )
    if rc != 0:
        raise RuntimeError(f"cuMemHostGetDevicePointer_v2 failed with CUDA error {rc}")
    return int(dev_ptr.value)


def _pack_arg(arg: Any):
    if isinstance(arg, torch.Tensor):
        c = ctypes.c_uint64(arg.data_ptr())
    elif isinstance(arg, ctypes._SimpleCData):
        c = arg
    elif isinstance(arg, bool):
        c = ctypes.c_int32(1 if arg else 0)
    elif isinstance(arg, int):
        c = ctypes.c_int32(arg)
    elif isinstance(arg, float):
        c = ctypes.c_float(arg)
    else:
        raise TypeError(f"Unsupported CUDA kernel arg type: {type(arg)!r}")
    return c


class CudaKernel:
    """Compiled CUDA driver function wrapper with direct stream/graph launch."""

    __slots__ = ("name", "_fn", "_nvcuda")

    def __init__(self, name: str, fn: ctypes.c_void_p, nvcuda: ctypes.CDLL):
        self.name = name
        self._fn = fn
        self._nvcuda = nvcuda

    def set_max_dynamic_smem(self, smem_bytes: int) -> None:
        # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
        if hasattr(self._nvcuda, "cuFuncSetAttribute"):
            rc = self._nvcuda.cuFuncSetAttribute(self._fn, 8, int(smem_bytes))
            if rc != 0:
                raise RuntimeError(f"cuFuncSetAttribute failed for {self.name}: rc={rc}")

    def launch(
        self,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        *args: Any,
        smem: int = 0,
        stream: int | None = None,
    ) -> None:
        n = len(args)
        packed = [_pack_arg(a) for a in args]
        c_args = (ctypes.c_void_p * n)(*(ctypes.addressof(p) for p in packed))
        h_stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream if stream is None else stream)
        rc = self._nvcuda.cuLaunchKernel(
            self._fn,
            int(grid[0]), int(grid[1]), int(grid[2]),
            int(block[0]), int(block[1]), int(block[2]),
            int(smem),
            h_stream,
            c_args,
            None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel({self.name}) failed with CUDA error {rc}")


class CudaModule:
    """Loaded CUDA driver module keeping compiled CUBIN alive for the process lifetime."""

    def __init__(self, name: str, mod: ctypes.c_void_p, nvcuda: ctypes.CDLL):
        self.name = name
        self._mod = mod
        self._nvcuda = nvcuda
        self._funcs: dict[str, CudaKernel] = {}

    def get_kernel(self, fn_name: str) -> CudaKernel:
        k = self._funcs.get(fn_name)
        if k is None:
            fn = ctypes.c_void_p()
            rc = self._nvcuda.cuModuleGetFunction(ctypes.byref(fn), self._mod, fn_name.encode("utf-8"))
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({self.name}::{fn_name}) failed: rc={rc}")
            k = CudaKernel(fn_name, fn, self._nvcuda)
            self._funcs[fn_name] = k
        return k


def compile_module(
    source: str,
    name: str,
    flags: tuple[str, ...] = ("--use_fast_math",),
    use_disk_cache: bool = True,
) -> CudaModule:
    """Compile CUDA C++ source for the live GPU arch (cached in memory and on disk)."""
    if not _ensure_init() or _NVRTC is None or _NVCUDA is None or _ARCH_STR is None:
        raise RuntimeError("NVRTC CUDA JIT is not available on this platform")

    arch = _ARCH_STR
    digest = hashlib.sha256(f"{arch}\n{' '.join(flags)}\n{source}".encode("utf-8")).hexdigest()[:24]
    mem_key = f"{name}:{arch}:{digest}"
    existing = _MODULES.get(mem_key)
    if existing is not None:
        return existing

    # Ensure a CUDA context exists on the active device before cuModuleLoadData
    _ = torch.cuda.current_stream()

    cubin_bytes: bytes | None = None
    cache_path = _CACHE_ROOT / arch / f"{name}_{digest}.cubin"
    if use_disk_cache and cache_path.exists():
        try:
            cubin_bytes = cache_path.read_bytes()
        except Exception:
            cubin_bytes = None

    if cubin_bytes is None:
        src_b = source.encode("utf-8")
        prog = ctypes.c_void_p()
        rc = _NVRTC.nvrtcCreateProgram(ctypes.byref(prog), src_b, f"{name}.cu".encode("utf-8"), 0, None, None)
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram({name}) failed: rc={rc}")
        try:
            opts_list = [f"--gpu-architecture={arch}".encode("utf-8"), *(f.encode("utf-8") for f in flags)]
            opts = (ctypes.c_char_p * len(opts_list))(*opts_list)
            rc = _NVRTC.nvrtcCompileProgram(prog, len(opts_list), opts)
            log_sz = ctypes.c_size_t(0)
            _NVRTC.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            log_txt = ""
            if log_sz.value > 1:
                buf = ctypes.create_string_buffer(log_sz.value)
                _NVRTC.nvrtcGetProgramLog(prog, buf)
                log_txt = buf.value.decode("utf-8", errors="replace")
            if rc != 0:
                raise RuntimeError(f"NVRTC compile failed for {name} ({arch}, rc={rc}):\n{log_txt}")
            cb_sz = ctypes.c_size_t(0)
            rc = _NVRTC.nvrtcGetCUBINSize(prog, ctypes.byref(cb_sz))
            if rc != 0:
                raise RuntimeError(f"nvrtcGetCUBINSize({name}) failed: rc={rc}")
            cubin_buf = ctypes.create_string_buffer(cb_sz.value)
            rc = _NVRTC.nvrtcGetCUBIN(prog, cubin_buf)
            if rc != 0:
                raise RuntimeError(f"nvrtcGetCUBIN({name}) failed: rc={rc}")
            cubin_bytes = cubin_buf.raw
            if use_disk_cache:
                try:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_bytes(cubin_bytes)
                except Exception:
                    pass
        finally:
            _NVRTC.nvrtcDestroyProgram(ctypes.byref(prog))

    mod = ctypes.c_void_p()
    cb_ctypes = ctypes.create_string_buffer(cubin_bytes, len(cubin_bytes))
    rc = _NVCUDA.cuModuleLoadData(ctypes.byref(mod), cb_ctypes)
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData({name}) failed: rc={rc}")
    cm = CudaModule(name, mod, _NVCUDA)
    _MODULES[mem_key] = cm
    return cm
