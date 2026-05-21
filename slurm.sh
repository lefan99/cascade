#!/usr/bin/zsh

#SBATCH --job-name=findiff_test

#SBATCH --comment="findiff test with inhom. spacing"
#SBATCH --ntasks=8


#SBATCH --nodes=1

#SBATCH --account=rwth1881

#SBATCH --array=0-35

### Ask for less than four GB per task. Note that SLURM requests memory PER CPU
### which might not necessarily be the memory PER TASK!

#SBATCH --mem-per-cpu=2000M

### Set account and partition (theophysc) and maximal wall clock time. 1d is the
### the limit on theophysc.

#SBATCH --time=04:25:00
#SBATCH --error=error.txt

#SBATCH --output=../out_files/%a.out
#SBATCH --error=../out_files/%a.err
#SBATCH --partition=c23mm

module purge
module load intel
ml switch intel foss
ml load GCCcore
ml load mpi4py
ml load CMake
ml load Python



python setup.py ${SLURM_ARRAY_TASK_ID}

