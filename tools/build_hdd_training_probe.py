"""Build the Linux zipapp with an upstream hdf5plugin wheel and a CUDA 11+ PTX decoder."""
import argparse
import ast
import ctypes as C
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = """\
import os

# Pick the threading layer before NumPy/h5py initialize MKL in the parent.
# The CUDA preflight and all training processes inherit the same setting.
if os.environ.get("MKL_THREADING_LAYER", "").upper() in ("", "INTEL"):
    os.environ["MKL_THREADING_LAYER"] = "GNU"

from redshift_estimation.training_input_bench import main
main()
"""


def compile_ptx(library):
    nvrtc = C.CDLL(str(library))
    program = C.c_void_p()
    src = (ROOT/"redshift_estimation/bench_bitshuffle.cu").read_bytes()
    if nvrtc.nvrtcCreateProgram(C.byref(program), src, b"bench.cu", 0, None, None):
        raise RuntimeError("nvrtcCreateProgram failed")
    try:
        opts = (C.c_char_p*1)(b"--gpu-architecture=compute_70")
        if nvrtc.nvrtcCompileProgram(program, 1, opts):
            size = C.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(program, C.byref(size))
            log = C.create_string_buffer(size.value)
            nvrtc.nvrtcGetProgramLog(program, log)
            raise RuntimeError(log.value.decode())
        size = C.c_size_t()
        if nvrtc.nvrtcGetPTXSize(program, C.byref(size)):
            raise RuntimeError("nvrtcGetPTXSize failed")
        text = C.create_string_buffer(size.value)
        if nvrtc.nvrtcGetPTX(program, text):
            raise RuntimeError("nvrtcGetPTX failed")
        return text.value
    finally:
        nvrtc.nvrtcDestroyProgram(C.byref(program))


def add_original(app, folder):
    """Include the uploaded loader and the unmodified functions used for this fit."""
    pkg = "redshift_estimation/original/"
    app.writestr(pkg + "__init__.py", "")
    app.write(folder / "data_manage.py", pkg + "data_manage.py")
    code = ["import logging\nimport torch\nfrom tqdm import tqdm\n"
            "from torch.optim.lr_scheduler import ReduceLROnPlateau\n"]
    for filename, names in [("utils.py", ["calculate_loss"]),
                            ("hdf5_training.py", ["setup_optimizer_and_scheduler",
                                                  "train_one_epoch", "validate"])]:
        source = (folder / filename).read_text(encoding="utf-8")
        functions = {node.name: node for node in ast.parse(source).body
                     if isinstance(node, ast.FunctionDef)}
        code.extend(ast.get_source_segment(source, functions[name]) for name in names)
    app.writestr(pkg + "training.py", "\n\n".join(code) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-dir", type=Path)
    for name in ("output","wheel","nvrtc","torchvision_root","torchvision_license"):
        parser.add_argument("--"+name.replace("_","-"), type=Path, required=True)
    args = parser.parse_args()
    source = (args.torchvision_root/"models/resnet.py").read_text()
    names = {"conv1x1","conv3x3","BasicBlock","Bottleneck","ResNet"}
    # Retain the upstream model code and omit unrelated torchvision APIs and telemetry.
    parts = [ast.get_source_segment(source, node) for node in ast.parse(source).body
             if getattr(node,"name",None) in names]
    if len(parts) != len(names):
        raise ValueError("Unsupported torchvision ResNet implementation")
    resnet = ("# Adapted from torchvision.models.resnet, see vendor/torchvision-LICENSE.\n"
              "from typing import Callable, List, Optional, Type, Union\n"
              "import torch\nfrom torch import Tensor, nn\n" + "\n\n".join(parts))
    resnet = resnet.replace("        _log_api_usage_once(self)\n","")
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED) as app:
        app.writestr("__main__.py", LAUNCHER)
        for pkg in ["redshift_estimation","redshift_estimation/pytorch"]:
            app.writestr(pkg+"/__init__.py", "")
        for name in ["training_input_bench.py","bench_chunk_gpu.py","bench_bitshuffle.cu",
                     "hdd_memory.py","pytorch/data_manage.py","pytorch/hdf5_training.py",
                     "pytorch/hdd_window.py","pytorch/utils.py"]:
            app.write(ROOT/"redshift_estimation"/name, "redshift_estimation/"+name)
        app.writestr("redshift_estimation/bench_bitshuffle.ptx", compile_ptx(args.nvrtc))
        app.writestr("redshift_estimation/bench_resnet18.py", resnet)
        app.write(args.torchvision_license, "vendor/torchvision-LICENSE")
        app.write(args.wheel, "vendor/codec.whl", compress_type=zipfile.ZIP_STORED)
        if args.original_dir:
            add_original(app, args.original_dir)


if __name__ == "__main__":
    main()
