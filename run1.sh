#!/bin/bash -l
#
#SBATCH --output=r1.out
#
#SBATCH --nodes=1               # Number of nodes
#SBATCH --ntasks-per-node=64      # guarantees 32×2 = 64 ranks
#SBATCH --cpus-per-task=1       # Number of CPU cores per MPI task
#SBATCH --mem=128G                # Total memory per node (adjust as needed)
#SBATCH --time=30-00:00:00       # Time limit (D-HH:MM:SS) this case: 10 days
#SBATCH --mail-user=hsang012@ucr.edu
#SBATCH --mail-type=ALL
#SBATCH --job-name="r1v67g4"
#SBATCH -p epyc                 # Partition (change to epyc, intel, batch, etc.)

module load fftw/2.1.5
module load hdf5/1.12.1

# 2) Print some diagnostic info
echo "Starting Gadget4 job on ${HOSTNAME}"
echo "Date: $(date)"
echo "Directory: $(pwd)"

# === Work-around for Slurm 23.02.2 PMIx bug ===
#export PMIX_MCA_gds=^ds12

# 3) Run your program
# If the executable and .param file are in the current directory:
export OMP_NUM_THREADS=1
mpirun -np $SLURM_NTASKS ./your_execution_name param1.txt

# 4) Print completion time
echo "Finished at: $(date)"