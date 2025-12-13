#!/bin/bash
#SBATCH --job-name=natsbench_eval
#SBATCH --output=natsbench_%j.out
#SBATCH --error=natsbench_%j.err
#SBATCH --time=01:00:00          # Tiempo máximo: 1 hora (suficiente para 400 arquitecturas)
#SBATCH --nodes=1                # 1 nodo
#SBATCH --ntasks=1               # 1 tarea
#SBATCH --cpus-per-task=4        # 4 CPUs (para operaciones auxiliares)
#SBATCH --mem=16G                # 16 GB de RAM (suficiente para los modelos)
#SBATCH --partition=GPU          # Partición GPU (asigna GPU automáticamente)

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

# Ejecutar el script de evaluación
echo "Iniciando evaluación de NATS-Bench..."
python3 evaluate_natsbench.py \
    --n_samples 400 \
    --proxy_batch proxy_batch.npy \
    --nats_path /home/est_posgrado_estefany.moreno/MIR/NAS_project/NATS/NATS-tss-v1_0-3ffb9-simple \
    --output natsbench_proxies_results.csv \
    --device cuda:1 \
    --seed 42 \
    --dataset cifar10 \
    --hp 200

echo ""
echo "=========================================="
echo "Evaluación completada: $(date)"
echo "=========================================="

