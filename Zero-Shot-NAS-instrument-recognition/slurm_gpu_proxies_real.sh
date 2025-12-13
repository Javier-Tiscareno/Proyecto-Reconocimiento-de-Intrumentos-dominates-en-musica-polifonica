#!/bin/bash
#SBATCH --job-name=proxies_real
#SBATCH --output=proxies_real_%j.out
#SBATCH --error=proxies_real_%j.err
#SBATCH --time=00:30:00          # Tiempo máximo: 30 minutos (suficiente para 5 arquitecturas)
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

# Ejecutar el script de cálculo de proxies reales
echo "Iniciando cálculo de proxies para arquitecturas reales..."
python3 compute_proxies_real.py \
    --proxy_batch proxy_batch.npy \
    --output proxies_real.csv \
    --device cuda:1 \
    --seed 42

echo ""
echo "=========================================="
echo "Cálculo de proxies completado: $(date)"
echo "=========================================="

