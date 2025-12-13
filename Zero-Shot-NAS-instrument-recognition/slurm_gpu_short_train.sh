#!/bin/bash
#SBATCH --job-name=short_train
#SBATCH --output=short_train_%j.out
#SBATCH --error=short_train_%j.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --partition=GPU

# Configurar variables de entorno CUDA
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/targets/x86_64-linux/lib:$LD_LIBRARY_PATH
export CUDA_HOME=/usr/local/cuda

# Información del job
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_NODELIST"
echo "Fecha: $(date)"
echo "=========================================="

# Verificar GPU
echo "Verificando GPU..."
nvidia-smi || echo "nvidia-smi no disponible"
echo ""

# Verificar PyTorch y CUDA
echo "Verificando PyTorch..."
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPUs: {torch.cuda.device_count()}')" || echo "Error verificando PyTorch"
echo ""

# Cambiar al directorio del proyecto
cd /home/est_posgrado_estefany.moreno/MIR/NAS_project

# Ejecutar short_train.py
echo "Iniciando short-train sobre las 5 arquitecturas reales..."
python3 short_train.py \
    --data_dir /home/est_posgrado_estefany.moreno/MIR/Codigos/IRMAS/IRMAS_data/preprocessed_spectrograms/train \
    --epochs 10 \
    --batch_size 32 \
    --val_split 0.2 \
    --lr 0.001 \
    --device cuda:1 \
    --output short_results.csv \
    --seed 42

echo ""
echo "=========================================="
echo "Short-train completado: $(date)"
echo "=========================================="

