cd $PBS_O_WORKDIR

# Load conda
source /home/soft/anaconda3/etc/profile.d/conda.sh

# Activate your environment
conda activate vsalenv

# Load CUDA if required by cluster
module load cuda

# Restrict to one GPU (avoid cuda:5 vs cuda:6 mismatch)
export CUDA_VISIBLE_DEVICES=0

# Run training
python train_pretext.py