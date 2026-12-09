"""Compile the bitshuffle CUDA kernel with NVRTC (no build toolchain required)."""
import ctypes as C


def compile_ptx(nvrtc, source, architecture=None):
    program = C.c_void_p()
    if nvrtc.nvrtcCreateProgram(C.byref(program), source, b"bench_bitshuffle.cu", 0, None, None):
        raise RuntimeError("nvrtcCreateProgram failed")
    try:
        options = [b"--gpu-architecture=" + architecture] if architecture else []
        if nvrtc.nvrtcCompileProgram(program, len(options), (C.c_char_p * len(options))(*options)):
            size = C.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(program, C.byref(size))
            log = C.create_string_buffer(size.value)
            nvrtc.nvrtcGetProgramLog(program, log)
            raise RuntimeError(f"CUDA chunk decoder compilation failed: {log.value.decode(errors='replace')}")
        size = C.c_size_t()
        if nvrtc.nvrtcGetPTXSize(program, C.byref(size)):
            raise RuntimeError("nvrtcGetPTXSize failed")
        ptx = C.create_string_buffer(size.value)
        if nvrtc.nvrtcGetPTX(program, ptx):
            raise RuntimeError("nvrtcGetPTX failed")
        return ptx.value
    finally:
        nvrtc.nvrtcDestroyProgram(C.byref(program))
