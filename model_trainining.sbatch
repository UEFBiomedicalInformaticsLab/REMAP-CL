#!/bin/bash
#SBATCH --job-name gs_classify	# Name for your job
#SBATCH --ntasks 20		# Number of tasks
#SBATCH --time 10000		# Runtime in minutes.
#SBATCH --mem 110000		# Reserve 2 GB RAM for the job
#SBATCH --partition longrun	# Partition to submit
#SBATCH --output scripts/sg_test.out	# Standard out goes to this file
#SBATCH --error scripts/gs_test.err		# Standard err goes to this file
#SBATCH --mail-user	# this is the email you wish to be notified at
#SBATCH --mail-type FAIL		# ALL will alert you of job beginning, completion, failure etc

export levels=$1
export folds=$2
export models=$3

apptainer run -B /scratch cell_line_project.sif python3 scripts/model_training.py