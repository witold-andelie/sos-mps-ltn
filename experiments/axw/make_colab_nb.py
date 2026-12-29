"""Write axw_colab.ipynb (run from experiments/axw: python make_colab_nb.py)."""
import json

REPO = "witold-andelie/sos-mps-ltn"
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(True)})


md("""
# AXW: exact vs sampled training of guarded p = 2 axioms on the AML walk domain

Run the cells from top to bottom. Before the first run: Runtime -> Change runtime type -> **A100 GPU**
(or L4). Data: `MyDrive/ltn_axw/prep/aml.npz`. All results go to `MyDrive/ltn_axw/runs/`.
If the session disconnects, run cells 1 to 4 again and then the cell you were in: finished runs are
skipped and an unfinished run continues from its last checkpoint.
""")

md("## 1. GPU and versions")
code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
import sys, torch, numpy, scipy, sklearn
print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda,
      "| numpy", numpy.__version__, "| scipy", scipy.__version__, "| sklearn", sklearn.__version__)
assert torch.cuda.is_available(), "No GPU: Runtime -> Change runtime type -> A100 GPU"
""")

md("## 2. Google Drive")
code("""
from google.colab import drive
drive.mount('/content/drive')
import os
BASE = '/content/drive/MyDrive/ltn_axw'
DATA = f'{BASE}/prep/aml.npz'
RUNS = f'{BASE}/runs'
os.makedirs(RUNS, exist_ok=True)
print('data file:', DATA, os.path.getsize(DATA), 'bytes (expected 213296510)')
""")

md("""
## 3. Code from GitHub

Needs a Colab secret `GH_TOKEN` (key icon on the left): a fine-grained GitHub token for this one
repository, Contents read-only. The token is not printed and is removed from the clone afterwards.
`COMMIT` is the code version to run (given by the coordinator).
""")
code(f"""
COMMIT = 'PUT_COMMIT_HASH_HERE'
import subprocess
from google.colab import userdata
REPO_DIR = '/content/sos-mps-ltn'
if not os.path.isdir(REPO_DIR):
    tok = userdata.get('GH_TOKEN')
    r = subprocess.run(['git', 'clone', '--quiet', f'https://x-access-token:{{tok}}@github.com/{REPO}.git', REPO_DIR],
                       capture_output=True, text=True)
    del tok
    print('clone exit', r.returncode, r.stderr.replace('x-access-token', '***')[-300:])
    subprocess.run(['git', '-C', REPO_DIR, 'remote', 'set-url', 'origin', 'https://github.com/{REPO}.git'])
subprocess.run(['git', '-C', REPO_DIR, 'checkout', '--quiet', COMMIT], check=True)
HEAD = subprocess.run(['git', '-C', REPO_DIR, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
print('code version', HEAD)
assert HEAD.startswith(COMMIT), 'wrong code version'
""")

md("## 4. Work folder and data link")
code("""
W = f'{REPO_DIR}/experiments/axw'
os.makedirs(f'{W}/prep', exist_ok=True)
if not os.path.exists(f'{W}/prep/aml.npz'):
    os.symlink(DATA, f'{W}/prep/aml.npz')
os.chdir(W)
print(os.getcwd(), os.listdir('.'))
""")

md("## 5. Correctness tests (about 1 minute; expected: 19 checks, all PASS)")
code("""
!python axw_test.py 2>&1 | tail -25
""")

md("""
## 6. Timing (about 5 to 15 minutes)

Times 3 exact steps on the full training graph (3,047,007 edges, chi = 4, with gradients).
**Send the printed s/step, peak memory and GPU name to the coordinator before running cell 7.**
""")
code("""
!python axw_time.py 2>&1 | tail -15
""")

md("""
## 7. The runs

Edit `SEEDS` and `STEPS` only as the coordinator says. Sampled runs (minutes each) come first, the exact
runs (hours each) last. Each run writes `result.json`, `curve.csv`, `log.txt` and `ckpt.pt` to
`MyDrive/ltn_axw/runs/<run>/`; a run whose `result.json` exists is skipped.
""")
code("""
SEEDS = [0]
STEPS = 300
JOBS = [('uniform', 1024), ('uniform', 8192), ('stratified', 1024), ('exact', 0)]
import json, time
for method, B in JOBS:
    for s in SEEDS:
        name = f'{method}_s{s}' if method == 'exact' else f'{method}_B{B}_s{s}'
        out = f'{RUNS}/{name}'
        if os.path.exists(f'{out}/result.json'):
            print('skip', name); continue
        os.makedirs(out, exist_ok=True)
        with open(f'{out}/commit.txt', 'w') as f:
            f.write(HEAD + '\\n')
        print('===', name, time.strftime('%H:%M:%S'), flush=True)
        cmd = f'python axw_train.py --method {method} --B {max(B, 1)} --seed {s} --steps {STEPS} --out {out}'
        rc = os.system(f'{cmd} > {out}/stdout.txt 2>&1')
        print('   exit', rc, time.strftime('%H:%M:%S'), flush=True)
        if rc != 0:
            print(open(f'{out}/stdout.txt').read()[-2000:]); break
""")

md("## 8. Overview of finished runs")
code("""
for name in sorted(os.listdir(RUNS)):
    p = f'{RUNS}/{name}/result.json'
    if os.path.exists(p):
        r = json.load(open(p))
        keys = [k for k in r if any(t in k.lower() for t in ('sat', 'a1', 'a2', 'pr_auc', 'roc', 'median', 'gpu'))]
        print(name, {k: r[k] for k in keys})
    else:
        print(name, '(not finished)')
""")

md("""
## 9. When everything is finished

Runtime -> Disconnect and delete runtime (stops the use of compute units). Then download the folder
`MyDrive/ltn_axw/runs` (right click -> Download) and give the zip to the coordinator.
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
with open("axw_colab.ipynb", "w", encoding="utf-8", newline="\n") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote axw_colab.ipynb with", len(cells), "cells")
