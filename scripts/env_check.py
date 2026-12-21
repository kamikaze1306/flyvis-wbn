"""Step 0: check that the environment is ready.  Run:  python scripts/env_check.py"""
import importlib
import os
import sys

ok = True


def check(name, cond, hint=""):
    global ok
    print(f"[{'OK' if cond else 'FAIL'}] {name}" + ("" if cond else f"   -> {hint}"))
    ok &= bool(cond)


v = sys.version_info
check(f"Python {v.major}.{v.minor}", (3, 9) <= (v.major, v.minor) < (3, 13),
      "flyvis needs Python 3.9-3.12. Create the env with Python 3.12.")

try:
    import torch
    check(f"PyTorch {torch.__version__}", True)
    cuda = torch.cuda.is_available()
    check("CUDA available", cuda, "Install the CUDA build of PyTorch (see README step 1).")
    if cuda:
        p = torch.cuda.get_device_properties(0)
        print(f"       GPU: {p.name}, {p.total_memory / 1e9:.1f} GB VRAM")
except ImportError:
    check("PyTorch installed", False, "pip install torch (CUDA build)")

for pkg in ["flyvis", "numpy", "pandas", "sklearn", "matplotlib", "xarray"]:
    try:
        importlib.import_module(pkg)
        check(f"import {pkg}", True)
    except Exception as e:  # noqa: BLE001
        check(f"import {pkg}", False, repr(e)[:120])

try:
    import flyvis
    print(f"       FLYVIS_ROOT_DIR = {flyvis.root_dir}")
    pre = flyvis.results_dir / "flow" / "0000"
    n = len([p for p in pre.glob("0*") if p.is_dir()]) if pre.exists() else 0
    check(f"pretrained ensemble flow/0000 ({n} models)", n == 50,
          "run:  flyvis download-pretrained --skip_large_files")
except Exception as e:  # noqa: BLE001
    check("flyvis root dir", False, repr(e)[:120])

print("\nAll good - open notebooks/01_reproduce_flyvis.ipynb" if ok else "\nFix the FAIL lines above first.")
