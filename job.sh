#!/bin/bash
#
#$ -cwd
#$ -S /bin/bash
#$ -j n
#$ -N yolo_train_02                       ### change name
#$ -M sneha.bhansali97@gmail.com
#$ -q medium.q                              ### chnage if needed

#$ -o .
#$ -e .


module load anaconda3/2022.05
conda activate torch

python3 detect_z.py
