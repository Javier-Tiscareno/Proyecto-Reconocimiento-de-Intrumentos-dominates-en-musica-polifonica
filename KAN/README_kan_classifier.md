# KAN Classifier

Script para entrenar el clasificador KAN (Modelo B) usando embeddings extraídos del Modelo A (Han16HalfClass).

## Descripción

Este script implementa y entrena una red Kolmogorov-Arnold Network (KAN) como clasificador final. La KAN recibe embeddings de 256 dimensiones extraídos del modelo Han16HalfClass preentrenado y los clasifica en 11 clases de instrumentos musicales.

## Arquitectura KAN

La arquitectura implementada es:

```
Linear(256 → 160)
KAN activation (elementwise B-spline)
Dropout(0.1)
Linear(160 → 80)
KAN activation
Linear(80 → 11)
```

### Componentes KAN

- **B-spline basis functions**: Funciones base B-spline de grado 3 con 8 knots
- **KANLayer**: Combina SiLU(base) + B-spline(x) + ruido
- **Parámetros**:
  - `num_grids`: 8 (número de knots)
  - `spline_order`: 3 (grado del spline)
  - `scale_noise`: 0.1 (escala del ruido para regularización)
  - `dropout`: 0.1 (probabilidad de dropout)

## Requisitos

- PyTorch con soporte CUDA (para ejecución en GPU)
- Embeddings extraídos del Modelo A (archivos `.npz` en el directorio `embeddings/`)
- NumPy, Pandas, scikit-learn

## Uso

### Ejecución local

```bash
python3 kan_classifier.py \
    --train_embeddings /ruta/a/train_embeddings.npz \
    --val_embeddings /ruta/a/val_embeddings.npz \
    --test_embeddings /ruta/a/test_embeddings.npz \
    --epochs 50 \
    --batch_size 64 \
    --lr 0.001 \
    --weight_decay 1e-4 \
    --hidden_dim1 160 \
    --hidden_dim2 80 \
    --num_grids 8 \
    --spline_order 3 \
    --dropout 0.1 \
    --scale_noise 0.1 \
    --device cuda:0 \
    --output_dir results/kan_classifier \
    --seed 42
```

### Ejecución en SLURM

```bash
sbatch slurm_gpu_train_kan.sh
```

## Parámetros

### Datos
- `--train_embeddings`: Ruta a embeddings de entrenamiento (.npz)
- `--val_embeddings`: Ruta a embeddings de validación (.npz)
- `--test_embeddings`: Ruta a embeddings de test (.npz)

### Entrenamiento
- `--epochs`: Número de épocas (default: 50)
- `--batch_size`: Tamaño del batch (default: 64)
- `--lr`: Learning rate (default: 0.001)
- `--weight_decay`: Weight decay para regularización L2 (default: 1e-4)
- `--scheduler_factor`: Factor de reducción del LR scheduler (default: 0.5)
- `--scheduler_patience`: Patience del LR scheduler (default: 5)

### Arquitectura
- `--hidden_dim1`: Dimensión de la primera capa oculta (default: 160)
- `--hidden_dim2`: Dimensión de la segunda capa oculta (default: 80)
- `--num_grids`: Número de knots para B-spline (default: 8)
- `--spline_order`: Grado del spline (default: 3)
- `--dropout`: Probabilidad de dropout (default: 0.1)
- `--scale_noise`: Escala del ruido en B-spline (default: 0.1)

### Otros
- `--device`: Dispositivo (cuda:0, cpu, etc.) (default: cuda:0)
- `--output_dir`: Directorio para guardar resultados (default: results/kan_classifier)
- `--seed`: Semilla para reproducibilidad (default: 42)

## Salida

El script genera los siguientes archivos en el directorio de salida:

- `kan_best.ckpt`: Checkpoint completo con estado del modelo, optimizer, métricas e historial
- `kan_best.pt`: Pesos del mejor modelo (formato .pt)
- `test_metrics.csv`: Métricas finales en formato CSV
- `test_metrics.json`: Métricas finales en formato JSON

### Métricas evaluadas

**Validación (single-label)**:
- Accuracy
- F1-score (macro)
- Mean Average Precision (MAP)

**Test (multi-label)**:
- Exact Match (subset accuracy)
- F1-score (macro y micro)
- Precision (macro)
- Recall (macro)

## Implementación de KAN

### B-spline

La implementación de B-spline usa funciones base recursivas. Los knots están uniformemente distribuidos en el rango [-1, 1]. Los coeficientes del spline son parámetros aprendibles.

### KANLayer

Cada capa KAN combina:
1. **Base transformation**: `SiLU(Linear(x))` - transformación base con activación SiLU
2. **Spline transformation**: `B-spline(x)` - transformación no lineal aprendida con splines
3. **Noise**: Ruido aleatorio durante entrenamiento para regularización

La salida es: `scale_base * SiLU(Linear(x)) + scale_spline * B-spline(x)`

## Notas

- Los embeddings están congelados (no se recalculan ni modifican durante el entrenamiento)
- Solo se entrenan los parámetros del modelo KAN
- El modelo guarda el mejor estado basado en validation accuracy
- Se usa ReduceLROnPlateau scheduler para ajustar el learning rate
- El test set se evalúa con multi-label classification (promedio de ventanas por archivo)

## Tiempo Estimado

- 50 épocas: ~30-60 minutos en GPU (dependiendo del tamaño del dataset de embeddings)

## Estructura del Código

- `BSpline`: Implementación de funciones base B-spline
- `KANLayer`: Capa KAN que combina SiLU + B-spline + ruido
- `KANClassifier`: Modelo completo con la arquitectura especificada
- `EmbeddingDataset`: Dataset para train/val (single-label)
- `TestEmbeddingDataset`: Dataset para test (multi-label)
- `train_epoch()`: Función de entrenamiento por época
- `evaluate_val()`: Evaluación en validación
- `evaluate_test_multi_label()`: Evaluación en test (multi-label)

