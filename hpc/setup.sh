#!/bin/bash
set -e
mkdir -p logs                    # the PBS scripts write their logs here (run from the repository folder)
module avail python 2>&1 | head -20
module load Python/3.11.5-GCCcore-13.2.0
python3 -m venv ~/venv-rewards
source ~/venv-rewards/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -c "import numpy, scipy, matplotlib; print('ok')"
