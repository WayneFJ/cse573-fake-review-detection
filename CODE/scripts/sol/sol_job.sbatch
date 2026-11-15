#!/bin/bash
# Submit from the repo root:  sbatch CODE/scripts/sol/sol_job.sbatch
#SBATCH -J cse573_distilbert
#SBATCH -p public
#SBATCH -q public
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -G a100:1
#SBATCH -t 0-03:00:00
#SBATCH -o slurm_%j.out
cd "$SLURM_SUBMIT_DIR"
bash CODE/scripts/sol/run_all.sh
