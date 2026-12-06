"""Phase 1 check: Python version, library imports and CUDA GPU detection.

Run from the project root:  .venv\\Scripts\\python scripts\\verify_env.py
"""
import importlib
import sys

print(f"Python      : {sys.version.split()[0]}")
assert sys.version_info[:2] == (3, 12), "Expected Python 3.12 (.venv)"

for name in ["numpy", "scipy", "pandas", "matplotlib", "sklearn", "cv2",
             "PIL", "h5py", "streamlit", "torchvision", "torchaudio"]:
    mod = importlib.import_module(name)
    print(f"{name:<12}: {getattr(mod, '__version__', 'ok')}")

import torch

print(f"torch       : {torch.__version__} (built for CUDA {torch.version.cuda})")
print(f"CUDA ready  : {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    sys.exit("ERROR: CUDA GPU not detected - training would fall back to CPU.")

props = torch.cuda.get_device_properties(0)
print(f"GPU         : {props.name}")
print(f"VRAM        : {props.total_memory / 1024**3:.1f} GB")
print(f"cuDNN       : {torch.backends.cudnn.version()}")

# Small matrix product on the GPU, with and without mixed precision (AMP).
a = torch.randn(2048, 2048, device="cuda")
b = torch.randn(2048, 2048, device="cuda")
c = a @ b
with torch.autocast("cuda", dtype=torch.float16):
    d = a @ b
torch.cuda.synchronize()
print(f"GPU matmul  : OK (fp32 {tuple(c.shape)}, AMP dtype {d.dtype})")
print("Environment verified: all training will run on the GPU.")
