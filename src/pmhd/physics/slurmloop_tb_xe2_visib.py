"""
SLURM driver for the helium Tb (baryon-heating) cross-corr / xe2 /
visibility stage, for a specific set of (bind, epsind) pairs -- not a full
cross product. Per bind, one job looping that bind's requested epsind list:

    cross_corr_and_source_funcs_Tb   (positional argv: bind epsind)
    xe2_Tb
    visib_integ_Tb

Prerequisites (must already exist, from the OTHER two drivers):
  - angle_avging_TLA_Tb (all 69 k)      <- slurmloop_ang_avg_downstream.py
  - cont_source + opt_depth          <- slurmloop_xe2_visib.py
  for the same (bind, epsind) pairs.

Default pairs (per user request):
    epsind=9,  binds 0,10,20,30,40,50,60
    bind=10,   epsind 0,4,8,12,16,20

Usage (from anywhere):
    python slurmloop_tb_xe2_visib.py             # default pairs above
"""
import subprocess
import os
from pathlib import Path
import sys
import time
from collections import defaultdict

# repository root (this file is <repo>/src/pmhd/physics/); override with PMHD_REPO
REPO = os.environ.get("PMHD_REPO", str(Path(__file__).resolve().parents[3]))
# interpreter for the jobs: PMHD_PYTHON, else the repo's .conda environment if present, else the one running this driver
PY = os.environ.get("PMHD_PYTHON") or (f"{REPO}/.conda/bin/python" if os.path.exists(f"{REPO}/.conda/bin/python") else sys.executable)
OUTDIR = os.environ.get("PMHD_OUTDIR", f"{REPO}/paper_data_plots/data")
# logs live with the run they belong to
LOGDIR = os.environ.get("PMHD_LOGDIR", os.path.join(OUTDIR, "logs"))
# moment tables to read (pmhd.data.tables) and whether the Doppler/aberration second-order terms are on
TABLES_DIR = os.environ.get("PMHD_TABLES_DIR", f"{REPO}/src/pmhd/data/pre_stored_data")
DOPPLER_TERMS = os.environ.get("PMHD_DOPPLER_TERMS", "1")

# union of: {(b, 9) for b in [0,10,20,30,40,50,60]} and {(10, e) for e in [0,4,8,12,16,20]}
DEFAULT_PAIRS = sorted(set(
    [(b, 9) for b in (0, 10, 20, 30, 40, 50, 60)]
    + [(10, e) for e in (0, 4, 8, 12, 16, 20)]
))

slurm_template = """#!/bin/bash
#SBATCH --job-name=TbXe2VisHe_b{bind}
#SBATCH --output={logdir}/tbxe2vis_b{bind}.out
#SBATCH --error={logdir}/tbxe2vis_b{bind}.err
#SBATCH -p batch
#SBATCH -t 24:00:00
#SBATCH --cpus-per-task=1

export PYTHONPATH={repo}/src
export PMHD_OUTDIR={outdir}
export PMHD_TABLES_DIR={tables}
export PMHD_DOPPLER_TERMS={dop}
cd {repo}/src/pmhd/physics

for k in $(seq 0 68); do {py} angle_avging_opt_depth.py --bind {bind} --kind $k --tb > /dev/null || echo "FAILED los_tb bind={bind} k=$k"; done
{py} opt_depth.py --bind {bind} --tb || echo "FAILED opt_depth_tb bind={bind}"
for epsind in {epsind_list}; do
    {py} cont_source.py --bind {bind} --epsind $epsind --tb && \\
    {py} cross_corr_and_source_funcs_Tb.py {bind} $epsind && \\
    {py} xe2_Tb.py --bind {bind} --epsind $epsind && \\
    {py} visib_integ_Tb.py --bind {bind} --epsind $epsind \\
    || echo "FAILED bind={bind} epsind=$epsind"
done
echo "BIND {bind} DONE"
"""


def pairs_by_bind(pairs):
    d = defaultdict(list)
    for b, e in pairs:
        d[b].append(e)
    return d


if __name__ == "__main__":
    os.makedirs(LOGDIR, exist_ok=True)
    pairs = DEFAULT_PAIRS
    if os.environ.get("PMHD_TB_BINDS"):   # optional subset, e.g. PMHD_TB_BINDS=10,30,50 for a test run
        keep = {int(b) for b in os.environ["PMHD_TB_BINDS"].split(",")}
        pairs = [(b, e) for b, e in DEFAULT_PAIRS if b in keep]
    by_bind = pairs_by_bind(pairs)
    n = 0
    for bind, epsinds in sorted(by_bind.items()):
        epsind_list_str = " ".join(str(e) for e in sorted(epsinds))
        job_script = slurm_template.format(bind=bind, epsind_list=epsind_list_str,
                                           repo=REPO, py=PY, outdir=OUTDIR, logdir=LOGDIR, tables=TABLES_DIR, dop=DOPPLER_TERMS)
        job_filename = f"{LOGDIR}/jobtbxe2vis_b{bind}.slurm"
        with open(job_filename, "w") as f:
            f.write(job_script)
        subprocess.run(["sbatch", job_filename])
        os.remove(job_filename)
        n += 1
        time.sleep(0.5)
    print(f"submitted {n} Tb-xe2-visib jobs, pairs: {sorted(pairs)}")
