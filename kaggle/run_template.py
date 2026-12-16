"""Kaggle runner: unclipped Laplace defence, five budgets, for the households in KEYS."""
import glob, os, shutil, subprocess, sys, zipfile
KEYS = __KEYS__
CHECK = __CHECK__
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scikit-learn==1.9.0",
                "pandas==3.0.5", "numpy==2.5.2", "openpyxl"], check=True)
hits = glob.glob("/kaggle/input/**/src/defense.py", recursive=True)
if hits:
    inp = os.path.dirname(os.path.dirname(hits[0]))
else:  # directories still zipped
    inp = "/tmp/inp"
    for z in glob.glob("/kaggle/input/**/*.zip", recursive=True):
        name = os.path.splitext(os.path.basename(z))[0]
        zipfile.ZipFile(z).extractall(os.path.join(inp, name))
    print(os.listdir(inp))
print("input:", inp, os.listdir(inp), flush=True)
proj = "/tmp/proj"
os.makedirs(proj, exist_ok=True)
shutil.copytree(f"{inp}/src", f"{proj}/src", dirs_exist_ok=True)
for d in ("data", "electricity"):
    os.symlink(f"{inp}/{d}", f"{proj}/{d}")
res = "/kaggle/working/results"
os.makedirs(f"{res}/defense_noclip", exist_ok=True)
os.symlink(res, f"{proj}/results")
if CHECK:
    for f in glob.glob(f"{inp}/check_seed/*.csv"):
        shutil.copy(f, f"{res}/defense_noclip/")
subprocess.run([sys.executable, "-c", "import sys,sklearn,pandas,numpy;"
                "print(sys.version.split()[0],sklearn.__version__,pandas.__version__,numpy.__version__)"])
subprocess.run([sys.executable, "-u", "defense.py", "--eps=10,3,1,0.3,0.1", "--noclip", *KEYS],
               cwd=f"{proj}/src", check=True)
if CHECK:
    import pandas as pd
    a = pd.read_csv(f"{res}/defense_noclip/refit-h12__alpha1__eps10.csv")
    b = pd.read_csv(f"{inp}/check_ref/refit-h12__alpha1__eps10.csv")
    num = a.select_dtypes("number").columns
    same = a.shape == b.shape and (a[num] - b[num]).abs().max().max() < 1e-9
    msg = f"REPRO CHECK refit-h12 alpha1 eps10: {'IDENTICAL' if same else 'DIFFERENT'}"
    if not same and a.shape == b.shape:
        msg += f" max abs diff {(a[num] - b[num]).abs().max().max():.3g}"
    print(msg, flush=True)
    open("/kaggle/working/repro_check.txt", "w").write(msg + "\n")
print("ALL DONE", flush=True)
