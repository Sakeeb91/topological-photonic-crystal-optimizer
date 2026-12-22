"""Bootstrap MEEP/MPB MPI env on a Colab High-RAM CPU VM and launch a Reviewer #2 worker."""
import os
import subprocess

worker = os.environ["WORKER"]
script = f"""
set -euo pipefail
export MPLBACKEND=Agg
if [ ! -x /content/mamba/envs/pmpi/bin/python ]; then
  mkdir -p /content/mamba && cd /content/mamba
  curl -sSL https://conda.anaconda.org/conda-forge/linux-64/micromamba-2.10.0-0.tar.bz2 -o mm.tar.bz2
  tar -xjf mm.tar.bz2 bin/micromamba && rm mm.tar.bz2
  export MAMBA_ROOT_PREFIX=/content/mamba/root
  ./bin/micromamba create -y -p /content/mamba/envs/pmpi -c conda-forge \
      python=3.11 "pymeep=*=mpi_mpich*" mpb numpy scipy pyyaml > /content/install.log 2>&1
  rm -rf /content/mamba/root/pkgs
fi
cd /content
if [ ! -d /content/repo/.git ]; then
  rm -rf /content/repo
  git clone --depth 1 -b claude/modal-experiments https://github.com/Sakeeb91/topological-photonic-crystal-optimizer.git /content/repo
else
  cd /content/repo && git pull --ff-only origin claude/modal-experiments
fi
/content/mamba/envs/pmpi/bin/python -c "import os, meep as mp, meep.mpb as mpb, scipy; print('MEEP:', mp.__version__, 'vCPUs:', os.cpu_count())"
nohup /content/mamba/envs/pmpi/bin/python /content/repo/research/modal/run_r2_closure.py \
    --worker {worker} --out /content/r2_out \
    --python /content/mamba/envs/pmpi/bin/python \
    --mpirun /content/mamba/envs/pmpi/bin/mpirun --np 4 \
    > /content/worker_{worker}.log 2>&1 < /dev/null &
echo "STARTED_PID=$!"
sleep 15
cat /content/worker_{worker}.log || true
"""
r = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
print("RC:", r.returncode)
print(r.stdout[-3500:])
if r.stderr:
    print("STDERR:", r.stderr[-1500:])
