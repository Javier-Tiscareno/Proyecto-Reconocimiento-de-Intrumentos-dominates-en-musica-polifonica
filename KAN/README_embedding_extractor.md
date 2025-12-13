# Embedding Extractor

Script para extraer embeddings del modelo Han16HalfClass preentrenado para su uso con el clasificador KAN (Modelo B).

## Descripción

Este script procesa los espectrogramas preprocesados del dataset IRMAS y extrae embeddings de 256 dimensiones usando el modelo Han16HalfClass con parámetros congelados. Los embeddings se extraen en el punto específico después de `Linear(256→256) + LeakyReLU(0.33)`, antes de `Dropout(0.5)` y `Linear(256→11)`.

## Requisitos

- PyTorch con soporte CUDA (para ejecución en GPU)
- Modelo Han16HalfClass entrenado (archivo `.pt`)
- Datos preprocesados en formato `.npz` en los directorios train y test

## Uso

### Ejecución local

```bash
python3 embedding_extractor.py \
    --train_dir /ruta/a/preprocessed_spectrograms/train \
    --test_dir /ruta/a/preprocessed_spectrograms/test \
    --weights_path /ruta/a/han16halfclass_best.pt \
    --output_dir /ruta/a/embeddings \
    --batch_size 32 \
    --normalize l2 \
    --device cuda:0 \
    --split_train \
    --val_split 0.2 \
    --seed 42
```

### Ejecución en SLURM

```bash
sbatch slurm_gpu_extract_embeddings.sh
```

## Parámetros

- `--train_dir`: Directorio con archivos `.npz` del conjunto de entrenamiento
- `--test_dir`: Directorio con archivos `.npz` del conjunto de test
- `--weights_path`: Ruta al archivo `.pt` con los pesos entrenados del modelo Han16HalfClass
- `--output_dir`: Directorio donde se guardarán los embeddings extraídos
- `--batch_size`: Tamaño del batch para procesamiento (default: 32)
- `--normalize`: Método de normalización: `l2` o `standard` (default: `l2`)
- `--device`: Dispositivo a usar: `cuda:0`, `cuda:1`, `cpu` (default: `cuda:0`)
- `--split_train`: Si se activa, divide el train en train/val para embeddings
- `--val_split`: Proporción de datos para validación si `split_train=True` (default: 0.2)
- `--seed`: Semilla para reproducibilidad (default: 42)

## Salida

El script genera archivos `.npz` en el directorio de salida:

- `train_embeddings.npz`: Embeddings del conjunto de entrenamiento
- `val_embeddings.npz`: Embeddings del conjunto de validación (si `--split_train` está activado)
- `test_embeddings.npz`: Embeddings del conjunto de test

Cada archivo contiene:
- `embeddings`: Array numpy de forma (N, 256) con los embeddings normalizados
- `labels`: Array con las etiquetas correspondientes
- `file_paths`: Array con las rutas de los archivos originales

## Punto de Extracción del Embedding

El embedding se extrae después de la capa `Linear(256→256) + LeakyReLU(0.33)`, antes de `Dropout(0.5)` y `Linear(256→11)`. Esto garantiza:

- Embeddings deterministas (sin ruido de Dropout)
- Representación latente estable
- Reproducibilidad (mismo input produce mismo embedding)
- Dimensión fija: 256

## Normalización

Los embeddings se normalizan antes de guardarse. Dos métodos disponibles:

- **L2**: Normalización por norma L2 de cada vector
- **Standard**: Normalización estándar (x - mean) / std

Por defecto se usa normalización L2.

## Notas

- El modelo se carga con parámetros congelados (no se actualizan durante la extracción)
- El modelo se ejecuta en modo evaluación (`model.eval()`)
- Para el test set, se procesan todas las ventanas de cada archivo (multi-label)
- El procesamiento se realiza en GPU si está disponible para mayor velocidad

## Tiempo Estimado

- Train set: ~5-10 minutos (dependiendo del tamaño del dataset)
- Test set: ~2-5 minutos
- Total: ~10-15 minutos en GPU

## Estructura del Código

- `PreprocessedIRMASDataset`: Dataset para cargar espectrogramas de train/val
- `PreprocessedIRMASTestDataset`: Dataset para cargar espectrogramas de test (multi-label)
- `extract_embedding()`: Función para extraer embedding de un batch
- `normalize_embeddings()`: Función para normalizar embeddings
- `extract_embeddings_from_dataset()`: Función para procesar dataset completo (train/val)
- `extract_test_embeddings()`: Función para procesar test set (multi-label)
- `save_embeddings()`: Función para guardar embeddings en formato .npz

