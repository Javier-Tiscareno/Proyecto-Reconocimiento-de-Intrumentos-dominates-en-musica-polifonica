#!/bin/bash
# Script de prueba rápida con GPU (50 arquitecturas)
#SBATCH --job-name=natsbench_test
#SBATCH --output=natsbench_test_%j.out
#SBATCH --error=natsbench_test_%j.err
#SBATCH --time=00:10:00          # 10 minutos (suficiente para prueba)
# No se especifica --gres, la partición GPU asigna automáticamente
#SBATCH --mem=8G                 # 8 GB RAM
#SBATCH --cpus-per-task=2        # 2 CPUs
#SBATCH --partition=GPU          # Partición GPU

echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "=========================================="

# Verificar GPU
nvidia-smi

# Cambiar al directorio
cd /home/est_posgrado_estefany.moreno/MIR/NAS_project

# Ejecutar prueba con 50 arquitecturas
python3 evaluate_natsbench.py \
    --n_samples 50 \
    --device cuda:0 \
    --output natsbench_test_results.csv

echo "Prueba completada!"

