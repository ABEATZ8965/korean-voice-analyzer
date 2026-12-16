from __future__ import annotations

import os
import sys


print("Python executable:", sys.executable)
print("Python version:", sys.version)
print("Shared data:", os.environ.get("KOREAN_VOICE_DATA_DIR", "not configured"))
print("Numba cache:", os.environ.get("NUMBA_CACHE_DIR", "not configured"))
print("Matplotlib cache:", os.environ.get("MPLCONFIGDIR", "not configured"))

failed: list[str] = []
for name in ["streamlit", "librosa", "imageio_ffmpeg", "numpy", "pandas", "matplotlib", "scipy", "tabulate"]:
    try:
        module = __import__(name)
        print(f"{name}: {getattr(module, '__version__', 'installed')}")
    except Exception as exc:
        failed.append(name)
        print(f"{name}: import failed -> {exc}")

if failed:
    print("Failed packages:", ", ".join(failed))
    raise SystemExit(1)

print("All required packages imported successfully.")
