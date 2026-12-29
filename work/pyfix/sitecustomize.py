"""Make `import torch` work on this machine without changing the system.

torch 2.12 needs a newer Visual C++ runtime than the 14.36 one in System32; with the old one,
loading c10.dll fails with WinError 1114. Loading a newer msvcp140 family by full path first
makes Windows reuse it for torch. The copies in ./vcrt are version 14.44.

Python imports this file automatically when this directory is on PYTHONPATH (the sub-agent
launchers set it). It does nothing if the copies are missing.
"""
import ctypes
import glob
import os

_here = os.path.dirname(os.path.abspath(__file__))
for _path in sorted(glob.glob(os.path.join(_here, "vcrt", "msvcp140*.dll"))):
    try:
        ctypes.WinDLL(_path)
    except OSError:
        pass
