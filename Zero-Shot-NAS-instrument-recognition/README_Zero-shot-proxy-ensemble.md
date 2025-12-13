# Zero-Shot Neural Architecture Search para Reconocimiento de Instrumentos Musicales

**Autor:** Estefany Haideé Moreno Alcalá

## Resumen Ejecutivo

Este proyecto implementa un sistema completo de **Zero-Shot Neural Architecture Search (NAS)** para identificar la mejor arquitectura de deep learning para la tarea de reconocimiento de instrumentos musicales predominantes utilizando el dataset IRMAS (Instrument Recognition in Musical Audio Signals).

El sistema utiliza técnicas de Zero-Shot NAS que permiten estimar el desempeño de arquitecturas sin necesidad de entrenarlas completamente, mediante el uso de proxies zero-shot. Estos proxies se evalúan tanto individualmente como en combinación a través de un ensemble (modelo meta) entrenado sobre NATS-Bench, un benchmark de arquitecturas con resultados reales.

## Objetivos

### Objetivo General
Desarrollar y evaluar un sistema Zero-Shot NAS para identificar la mejor arquitectura para clasificación de instrumentos en la base de datos IRMAS, utilizando proxies zero-shot individuales y un ensemble validado mediante NATS-Bench.

### Objetivos Específicos

1. Calcular proxies zero-shot sobre las arquitecturas del proyecto base y arquitecturas adicionales
2. Evaluar los proxies zero-shot en un conjunto grande de arquitecturas de NATS-Bench para determinar su correlación real
3. Construir un ensemble lineal o no lineal de proxies zero-shot entrenado sobre NATS-Bench
4. Aplicar este ensemble a las arquitecturas del dominio MIR
5. Validar si los proxies predicen el rendimiento real mediante un entrenamiento ligero de un subconjunto de arquitecturas
6. Determinar la arquitectura más competente para el reconocimiento de instrumentos predominantes

## Estructura del Notebook

El notebook está organizado en 14 secciones principales que implementan un flujo de trabajo completo desde la preparación de datos hasta la validación final:

### Fase 1: Verificación y Preparación (Secciones 1-9)

#### Sección 1: Verificación de Archivos Creados
**Propósito:** Verificar que los archivos necesarios para el cálculo de proxies estén presentes.

**Archivos verificados:**
- `proxy_batch.npy`: Batch completo con 512 muestras de espectrogramas
- `proxy_batch_small.npy`: Batch pequeño con 64 muestras (para proxies rápidos)
- `proxy_batch_meta.json`: Metadatos del batch (distribución de clases, estadísticas, configuración)
- `proxy_batch.py`: Script utilizado para crear el batch

**Salida esperada:** Confirmación de que todos los archivos existen y sus tamaños en MB.

#### Sección 2: Carga y Verificación del Proxy Batch
**Propósito:** Cargar el batch completo y verificar sus propiedades.

**Verificaciones realizadas:**
- Shape del batch: debe ser `(512, 1, 128, 43)`
  - 512 muestras
  - 1 canal (mono)
  - 128 bandas de frecuencia Mel
  - 43 frames temporales
- Tipo de datos: `float32`
- Tamaño en memoria
- Estadísticas básicas: min, max, mean, std, median
- Normalización: verificar que mean ≈ 0 y std ≈ 1

**Resultado:** Confirmación de que el batch tiene la forma correcta y está normalizado.

#### Sección 3: Carga de Metadatos
**Propósito:** Cargar y visualizar los metadatos del proxy batch.

**Información mostrada:**
- Fecha y hora de generación
- Semilla utilizada
- Número de muestras solicitadas vs guardadas
- Tipo de normalización aplicada (z-score per-sample)
- Uso de muestreo estratificado
- Distribución de clases (11 clases de instrumentos IRMAS)

**Clases de instrumentos IRMAS:**
- `cel`: Cello
- `cla`: Clarinet
- `flu`: Flute
- `gac`: Acoustic Guitar
- `gel`: Electric Guitar
- `org`: Organ
- `pia`: Piano
- `sax`: Saxophone
- `tru`: Trumpet
- `vio`: Violin
- `voi`: Voice

#### Sección 4: Visualización de las Primeras 5 Muestras
**Propósito:** Visualizar espectrogramas del batch para inspección visual.

**Visualizaciones generadas:**
- Gráficos de espectrogramas (5 muestras)
- Estadísticas individuales de cada muestra
- Verificación de normalización por muestra

#### Sección 5: Verificación del Batch Pequeño
**Propósito:** Verificar que el batch pequeño es un subconjunto correcto del batch completo.

**Verificación:** Confirmar que `proxy_batch_small.npy` contiene exactamente las primeras 64 muestras de `proxy_batch.npy`.

#### Sección 6: Resumen Final de Verificación del Proxy Batch
**Propósito:** Checklist completo de verificación del proxy batch.

**Checks realizados:**
- Existencia de archivos
- Shape correcto
- Tipo de datos correcto
- Normalización aplicada (mean ≈ 0, std ≈ 1)
- Muestreo estratificado usado
- 11 clases representadas
- Batch pequeño es subconjunto del completo

#### Sección 7: Verificación de Funciones de Proxies Zero-Shot
**Propósito:** Verificar que el módulo `compute_proxies.py` existe y contiene todas las funciones necesarias.

**Funciones verificadas:**
- `compute_naswot`: NASWOT proxy
- `compute_synflow`: SynFlow proxy
- `compute_jacobian_norm`: Jacobian Norm proxy
- `compute_fisher`: Fisher Information proxy
- `compute_gradnorm`: Gradient Norm proxy
- `compute_zenscore`: ZenScore proxy
- `compute_te_nas_score`: TE-NAS Score proxy
- `compute_all_proxies`: Función que calcula todos los proxies
- Funciones auxiliares: `get_device`, `set_seed`, `prepare_batch`

**Resultado:** Confirmación de que todas las funciones están disponibles y el módulo se importa correctamente.

#### Sección 8: Resumen de Verificación de Proxies
**Propósito:** Resumen final de la verificación del módulo de proxies.

**Confirmaciones:**
- Módulo existe y se importa correctamente
- Todas las funciones de proxies están disponibles
- Funciones auxiliares disponibles

#### Sección 9: Verificación de Integración con NATS-Bench
**Propósito:** Verificar que la integración con NATS-Bench funciona correctamente.

**Verificaciones realizadas:**
1. NATS-Bench API se carga correctamente
   - Ruta: `NATS/NATS-tss-v1_0-3ffb9-simple`
   - Modo rápido activado
   - Total de arquitecturas disponibles: 15,625
2. Se puede obtener un modelo desde NATS-Bench
   - Índice de arquitectura: 0
   - Dataset: CIFAR-10
   - Tipo de modelo: TinyNetwork
3. El modelo se adapta correctamente para espectrogramas
   - Adaptación del stem (primera capa) para 1 canal
   - Verificación de la estructura adaptada
4. El modelo puede procesar el proxy batch
   - Forward pass exitoso
   - Shape de salida correcta

**Módulos utilizados:**
- `nats_bench`: API de NATS-Bench
- `natsbench_utils`: Utilidades para trabajar con NATS-Bench
  - `load_natsbench_api`: Carga la API
  - `get_model_from_nats_api`: Obtiene modelo PyTorch
  - `adapt_model_for_spectrograms`: Adapta modelo para espectrogramas
  - `get_accuracy_from_nats_api`: Obtiene accuracies reales

### Fase 2: Evaluación en NATS-Bench (Sección 10)

#### Sección 10: Muestreo de Arquitecturas y Cálculo de Proxies Zero-Shot
**Propósito:** Muestrear arquitecturas de NATS-Bench y calcular proxies zero-shot sobre ellas.

**Proceso implementado:**
1. Muestreo de N arquitecturas aleatorias de NATS-Bench (Topology Search Space)
2. Para cada arquitectura:
   - Obtener el modelo PyTorch desde NATS-Bench
   - Adaptar el modelo para entrada de espectrogramas (1, 128, 43)
   - Calcular todos los proxies zero-shot usando el proxy batch fijo
   - Obtener el accuracy real de NATS-Bench (CIFAR-10, CIFAR-100, ImageNet16-120)
   - Guardar resultados

**Configuración por defecto:**
- Número de muestras: 400 arquitecturas
- Dataset para configuración: CIFAR-10
- Hiperparámetro de entrenamiento: 200 épocas
- Semilla: 42

**Ejecución:**
- Se ejecuta mediante SLURM en GPU
- Script: `evaluate_natsbench.py`
- Script SLURM: `slurm_gpu_job.sh`
- Tiempo estimado: ~38 minutos para 400 arquitecturas (~5.79 segundos por arquitectura)

**Resultados generados:**
- Archivo CSV: `natsbench_proxies_results.csv`
- Columnas: `arch_id`, `arch_string`, `naswot`, `synflow`, `jacobian`, `fisher`, `gradnorm`, `zenscore`, `te_nas`, `n_params`, `flops`, `real_acc_cifar10`, `real_acc_cifar100`, `real_acc_imagenet`

**Monitoreo:**
- Ver estado del trabajo: `squeue -u $USER`
- Ver salida: `tail -f natsbench_*.out`
- Ver errores: `tail -f natsbench_*.err`

**Visualización de resultados:**
- Carga de resultados desde CSV
- Resumen estadístico
- Gráficos de correlación entre proxies y accuracy real
- Heatmap de correlaciones
- Distribuciones de proxies
- Análisis de top arquitecturas

### Fase 3: Construcción del Meta-Modelo (Sección 11)

#### Sección 11: Paso 4 - Construcción del Meta-Dataset y Paso 5 - Aplicación a Arquitecturas Reales
**Propósito:** Construir el meta-dataset, entrenar el ensemble de proxies, y aplicarlo a arquitecturas reales.

**11.1 Construcción del Meta-Dataset (Paso 4):**

**Proceso:**
1. Carga de resultados de NATS-Bench
2. Limpieza de datos (eliminar valores faltantes, outliers)
3. Construcción de features:
   - 7 proxies zero-shot: `naswot`, `synflow`, `jacobian`, `fisher`, `gradnorm`, `zenscore`, `te_nas`
   - `log_params`: `log(n_params + 1)`
   - `log_flops`: `log(flops + 1)`
4. Preprocesamiento:
   - Proxies: normalización z-score
   - Parámetros y FLOPs: `log(x+1)` seguido de z-score
5. Selección de target: `real_acc_cifar100` (accuracy real en CIFAR-100)
6. Entrenamiento de modelos meta:
   - Ridge Regression: modelo lineal robusto a multicolinealidad
   - Random Forest: modelo basado en árboles que captura no linealidades
   - MLP: red neuronal pequeña (64 unidades ocultas, ReLU, regularización L2)
7. Validación: Cross-Validation 5-fold
8. Selección del mejor modelo según Spearman ρ

**Métricas evaluadas:**
- Spearman ρ (correlación de rangos): métrica principal
- Kendall τ (correlación de rangos alternativa)
- RMSE (Root Mean Squared Error)

**Resultados del mejor modelo (Random Forest):**
- Spearman ρ: 0.9380 ± 0.0166
- Kendall τ: 0.8035 ± 0.0270
- RMSE: 4.4997 ± 0.8858

**Archivos generados:**
- `meta_dataset.csv`: Dataset con features normalizadas y targets
- `meta_model.pkl`: Mejor modelo entrenado (Random Forest) guardado con pickle
  - Incluye el modelo, información del scaler y nombres de features
- `meta_eval.json`: Métricas de evaluación
  - Resultados de todos los modelos (promedio y desviación estándar)
  - Identificación del mejor modelo
  - Número de muestras y features

**11.2 Aplicación a Arquitecturas Reales (Paso 5):**

**Proceso:**
1. Verificación de archivos necesarios
2. Calcular proxies zero-shot para arquitecturas reales
3. Cargar y visualizar proxies calculados
4. Predecir rendimiento usando el meta-modelo
5. Visualizar predicciones y ranking
6. Comparación de proxies entre arquitecturas

**Arquitecturas evaluadas (6 totales):**
1. `han16`: Arquitectura base del proyecto
2. `han16halfclass`: Variante con FC reducida
3. `resnet18`: ResNet18 adaptado para espectrogramas
4. `resnet10`: ResNet10 adaptado
5. `cnn_small`: CNN pequeña con 3 capas convolucionales
6. `vit_tiny`: Vision Transformer pequeño adaptado

**Ejecución:**
- Script para proxies: `compute_proxies_real.py`
- Script para predicción: `predict_real.py`
- Script SLURM: `slurm_gpu_proxies_real.sh`
- Ejecuta en GPU para cálculo eficiente de proxies

**Resultados generados:**
- `proxies_real.csv`: Proxies calculados para las 6 arquitecturas
  - Columnas: `arch_id`, `arch_name`, `arch_string`, `naswot`, `synflow`, `jacobian`, `fisher`, `gradnorm`, `zenscore`, `te_nas`, `n_params`, `flops`
- `predicted_real.csv`: Predicciones y ranking
  - Columnas: `arch_id`, `arch_name`, `pred_acc`, `pred_rank`

**Ranking predicho** (según `pred_acc`):
1. ResNet18: 93.72%
2. ResNet10: 93.14%
3. ViT-tiny: 87.32%
4. CNN-small: 16.74%
5. Han16: 7.16%
6. Han16HalfClass: 7.16%

**Visualizaciones:**
- Gráfico de barras horizontales con predicciones
- Comparación de proxies entre arquitecturas
- Heatmap de proxies normalizados

### Fase 4: Validación Preliminar (Sección 12)

#### Sección 12: Paso 6 - Realizar Short-Train sobre las Arquitecturas Reales
**Propósito:** Realizar un entrenamiento corto (10 épocas) sobre las arquitecturas reales para obtener una aproximación del rendimiento real.

**Proceso:**
1. Verificación de archivos necesarios
2. Enviar trabajo a SLURM para short-train
3. Monitorear estado del trabajo
4. Cargar y visualizar resultados

**Configuración del entrenamiento:**
- Épocas: 10
- Batch size: 32
- Learning rate: 0.001
- Validación: 20% del conjunto de entrenamiento
- Dataset: IRMAS preprocesado
- Métricas calculadas: `val_acc`, `val_f1` (macro), `val_map` (Mean Average Precision)

**Ejecución:**
- Script: `short_train.py`
- Script SLURM: `slurm_gpu_short_train.sh`
- Tiempo estimado: ~5 minutos por arquitectura

**Resultados generados:**
- `short_results.csv`: Resultados del short-train
  - Columnas: `arch_id`, `arch_name`, `val_acc`, `val_f1`, `val_map`, `train_time`

**Ranking real preliminar** (según `val_acc`):
1. ResNet10: 0.6851
2. ResNet18: 0.6696
3. Han16HalfClass: 0.5384
4. CNN-small: 0.4529
5. ViT-tiny: 0.3072
6. Han16: 0.2667

**Visualizaciones:**
- Gráficos de barras horizontales para `val_acc`, `val_f1`, `val_map`
- Comparación entre arquitecturas

### Fase 5: Comparación y Análisis (Sección 13)

#### Sección 13: Paso 7 - Comparar Ranking Predicho vs Ranking Real
**Propósito:** Comparar el ranking predicho por el meta-modelo con el ranking real obtenido del short-train.

**Proceso:**
1. Cargar rankings predicho y real
2. Calcular métricas de correlación de rangos
3. Visualización: Scatter Plot Predicción vs Realidad
4. Visualización: Comparación de Rankings
5. Análisis de top-1 y top-3 accuracy

**Métricas calculadas:**
- Spearman ρ: Correlación de rangos (valores entre -1 y 1, más cercano a 1 = mejor)
- Kendall τ: Correlación de rangos alternativa (más robusta a outliers)
- Top-1 accuracy: ¿El mejor modelo predicho es el mejor modelo real?
- Top-3 accuracy: ¿Los top-3 predichos están en los top-3 reales?

**Archivos necesarios:**
- `predicted_real.csv`: Ranking predicho del meta-modelo (`pred_acc`, `pred_rank`)
- `short_results.csv`: Ranking real del short-train (`val_acc`, `val_f1`, `val_map`)

**Visualizaciones:**
- Scatter plot: `pred_acc` vs `val_acc`
- Línea de regresión
- Comparación lado a lado de rankings
- Análisis de coincidencias en top-1 y top-3

**Resultados esperados:**
- Correlación positiva entre predicciones y realidad
- Validación de la efectividad del meta-modelo
- Identificación de arquitecturas prometedoras para full-train

### Fase 6: Entrenamiento Completo (Sección 14)

#### Sección 14: Paso 8 - Entrenar FULL solo los Top-3 Modelos
**Propósito:** Realizar el entrenamiento completo (80 épocas) sobre los top-3 arquitecturas según la predicción del meta-modelo.

**Proceso:**
1. Verificación de archivos necesarios
2. Enviar trabajo a SLURM para full-train
3. Monitorear estado del trabajo
4. Cargar y visualizar resultados
5. Comparación: Predicción vs Resultados Finales

**Arquitecturas a entrenar** (top-3 según predicción):
1. ResNet18
2. ResNet10
3. ViT-tiny

**Configuración del entrenamiento:**
- Épocas: 80
- Batch size: 32
- Learning rate: 0.001 (con scheduler)
- Validación: 20% del conjunto de entrenamiento
- Dataset: IRMAS preprocesado
- Early stopping: basado en `val_acc`
- Checkpointing: guardar mejor modelo según `val_acc`

**Métricas calculadas:**
- Validación: `val_acc`, `val_f1` (macro), `val_map`
- Test set: `exact_match`, `f1_macro`, `f1_micro`, `precision`, `recall`
- Tiempo de entrenamiento por modelo

**Ejecución:**
- Script: `full_train.py`
- Script SLURM: `slurm_gpu_full_train.sh`
- Tiempo estimado: ~2-5 horas por modelo (dependiendo de la arquitectura)

**Resultados generados:**
- `results/final/{arch_id}_best.ckpt`: Checkpoints del mejor modelo de cada arquitectura
- `results/final/test_metrics.csv`: Métricas finales en formato CSV
- `results/final/test_metrics.json`: Métricas finales en formato JSON

**Resultados finales** (ejemplo):
- ResNet10:
  - `val_acc`: 0.6870
  - `test_predominant_acc`: [valor calculado]
  - `test_f1_macro`: 0.5151
  - `test_f1_micro`: 0.6179
- ResNet18:
  - `val_acc`: 0.7079
  - `test_predominant_acc`: [valor calculado]
  - `test_f1_macro`: 0.4994
  - `test_f1_micro`: 0.5985
- ViT-tiny:
  - `val_acc`: 0.4208
  - `test_predominant_acc`: [valor calculado]
  - `test_f1_macro`: 0.4211
  - `test_f1_micro`: 0.5253

**Visualizaciones:**
- Gráficos de barras horizontales para métricas de validación
- Gráficos de barras horizontales para métricas de test set
- Comparación lado a lado: Predicción vs Validación Real
- Comparación de métricas de test set

**Análisis:**
- Comparación entre predicciones del meta-modelo y resultados reales
- Evaluación de la efectividad del meta-modelo
- Identificación de la arquitectura más competente

## Proxies Zero-Shot Implementados

### 1. NASWOT (Neural Architecture Search Without Training)
- **Función:** `compute_naswot(model, proxy_batch, device)`
- **Descripción:** Mide la diversidad de activaciones usando el determinante de la matriz kernel de activaciones ReLU
- **Coste computacional:** 1 forward pass
- **Velocidad:** Rápido
- **Rango típico:** Miles a decenas de miles

### 2. SynFlow (Synthetic Gradient Flow)
- **Función:** `compute_synflow(model, proxy_batch, device)`
- **Descripción:** Mide la importancia de parámetros usando backward pass con entrada/salida de unos
- **Coste computacional:** 1 forward + 1 backward pass
- **Velocidad:** Medio
- **Rango típico:** Decenas a miles

### 3. Jacobian Norm
- **Función:** `compute_jacobian_norm(model, proxy_batch, device, n_samples=64)`
- **Descripción:** Mide la sensibilidad del modelo calculando la norma de Frobenius del Jacobiano
- **Coste computacional:** Forward + backward con gradientes en entrada
- **Velocidad:** Lento (usa sub-batch de 64 muestras por defecto)
- **Rango típico:** 0.001 a 10

### 4. Fisher Information (Diagonal)
- **Función:** `compute_fisher(model, proxy_batch, device, n_classes=11)`
- **Descripción:** Aproximación de la información de Fisher usando pseudo-etiquetas
- **Coste computacional:** Forward + backward con pérdida
- **Velocidad:** Medio
- **Rango típico:** 0.01 a 100

### 5. GradNorm (Gradient Norm)
- **Función:** `compute_gradnorm(model, proxy_batch, device, n_classes=11)`
- **Descripción:** Norma de los gradientes respecto a pérdida con pseudo-etiquetas
- **Coste computacional:** Forward + backward
- **Velocidad:** Medio
- **Rango típico:** 0.1 a 10

### 6. ZenScore (Zen Score Approximation)
- **Función:** `compute_zenscore(model, proxy_batch, device, n_samples=64, noise_std=0.01)`
- **Descripción:** Mide sensibilidad añadiendo ruido gaussiano y midiendo varianza de salidas
- **Coste computacional:** Múltiples forward passes con ruido
- **Velocidad:** Medio-Lento
- **Rango típico:** 1e-12 a 1e-6

### 7. TE-NAS Score
- **Función:** `compute_te_nas_score(model, proxy_batch, device)`
- **Descripción:** Score basado en teoría de estimación
- **Coste computacional:** Forward + backward
- **Velocidad:** Medio
- **Rango típico:** 0.0001 a 1

## Arquitecturas Evaluadas

### Arquitecturas del Proyecto Base

#### 1. Han16
- **Tipo:** CNN personalizada
- **Estructura:** 4 bloques convolucionales (32, 64, 128, 256 canales) + FC grande (1024 unidades)
- **Activación:** LeakyReLU(0.33)
- **Parámetros:** ~1.5M
- **Características:** Arquitectura base del proyecto original

#### 2. Han16HalfClass
- **Tipo:** CNN personalizada (variante de Han16)
- **Estructura:** Misma estructura convolucional que Han16 + FC reducida (256 unidades)
- **Parámetros:** ~1.2M
- **Características:** Más ligera que Han16

### Arquitecturas Adicionales

#### 3. ResNet18
- **Tipo:** ResNet adaptado para espectrogramas
- **Estructura:** ResNet18 estándar con primera capa adaptada para 1 canal
- **Parámetros:** ~11M
- **Características:** Bloques residuales, arquitectura profunda

#### 4. ResNet10
- **Tipo:** ResNet adaptado (versión reducida)
- **Estructura:** ResNet10 con primera capa adaptada para 1 canal
- **Parámetros:** ~5M
- **Características:** Más ligera que ResNet18

#### 5. CNN-small
- **Tipo:** CNN pequeña
- **Estructura:** 3 capas convolucionales
- **Parámetros:** ~129K
- **Características:** Arquitectura muy ligera

#### 6. ViT-tiny
- **Tipo:** Vision Transformer pequeño adaptado
- **Estructura:** Transformer con patches adaptados para espectrogramas
- **Parámetros:** ~5.4M
- **Características:** Arquitectura basada en atención

## Archivos Requeridos

### Archivos de Entrada (Deben Existir Antes de Ejecutar)

#### Datos
- `proxy_batch.npy`: Batch fijo de 512 espectrogramas normalizados
- `proxy_batch_small.npy`: Batch pequeño de 64 espectrogramas
- `proxy_batch_meta.json`: Metadatos del proxy batch

#### Scripts y Módulos
- `proxy_batch.py`: Script para crear el proxy batch
- `compute_proxies.py`: Módulo con funciones de cálculo de proxies
- `base_modelsIC.py`: Módulo con arquitecturas adaptadas
- `natsbench_utils.py`: Utilidades para trabajar con NATS-Bench
- `evaluate_natsbench.py`: Script para evaluar arquitecturas de NATS-Bench
- `build_meta_dataset.py`: Script para construir el meta-dataset
- `compute_proxies_real.py`: Script para calcular proxies de arquitecturas reales
- `predict_real.py`: Script para predecir rendimiento con meta-modelo
- `short_train.py`: Script para short-train
- `full_train.py`: Script para full-train

#### Scripts SLURM
- `slurm_gpu_job.sh`: Para evaluación en NATS-Bench
- `slurm_gpu_proxies_real.sh`: Para cálculo de proxies reales
- `slurm_gpu_short_train.sh`: Para short-train
- `slurm_gpu_full_train.sh`: Para full-train

#### NATS-Bench
- `NATS/NATS-tss-v1_0-3ffb9-simple/`: Directorio con datos de NATS-Bench Topology Search Space

#### Dataset IRMAS
- Directorio con datos preprocesados de IRMAS (espectrogramas .npz)

### Archivos Generados (Resultados)

#### Resultados de NATS-Bench
- `natsbench_proxies_results.csv`: Proxies y accuracies reales de 400 arquitecturas de NATS-Bench

#### Meta-Dataset y Meta-Modelo
- `meta_dataset.csv`: Dataset con features normalizadas y targets
- `meta_model.pkl`: Meta-modelo entrenado (Random Forest)
- `meta_eval.json`: Métricas de evaluación del meta-modelo

#### Resultados de Arquitecturas Reales
- `proxies_real.csv`: Proxies calculados para las 6 arquitecturas reales
- `predicted_real.csv`: Predicciones del meta-modelo y ranking
- `short_results.csv`: Resultados del short-train (10 épocas)
- `results/final/test_metrics.csv`: Métricas finales del full-train (top-3)
- `results/final/{arch_id}_best.ckpt`: Checkpoints de los mejores modelos (top-3)

## Dependencias

### Librerías Python Principales
- `numpy`: Manipulación de arrays y operaciones numéricas
- `pandas`: Manipulación de datos tabulares
- `torch` (PyTorch): Framework de deep learning
- `torchvision`: Utilidades de visión (opcional, para algunas arquitecturas)
- `scikit-learn`: Machine learning (modelos meta, preprocesamiento)
- `scipy`: Estadísticas (correlaciones de Spearman, Kendall)
- `matplotlib`: Visualizaciones
- `tqdm`: Barras de progreso
- `json`: Manejo de archivos JSON
- `pathlib`: Manejo de rutas

### Librerías Especializadas
- `nats_bench`: API de NATS-Bench (instalado desde `NATS/`)
- `xautodl`: Requerido para crear modelos desde NATS-Bench
  - Instalación: `pip install git+https://github.com/D-X-Y/AutoDL-Projects.git`

### Sistema
- Python 3.10 o superior
- CUDA (para ejecución en GPU)
- SLURM (para ejecución en cluster)

## Flujo de Trabajo Completo

### Fase 1: Preparación (Secciones 1-9)
1. Verificar que el proxy batch existe y está correctamente formado
2. Verificar que las funciones de proxies están disponibles
3. Verificar que la integración con NATS-Bench funciona

### Fase 2: Evaluación en NATS-Bench (Sección 10)
1. Muestrear 400 arquitecturas aleatorias de NATS-Bench
2. Calcular proxies zero-shot para cada arquitectura
3. Obtener accuracies reales de NATS-Bench
4. Guardar resultados en CSV

### Fase 3: Construcción del Meta-Modelo (Sección 11)
1. Cargar resultados de NATS-Bench
2. Limpiar y preprocesar datos
3. Construir meta-dataset con features normalizadas
4. Entrenar modelos meta (Ridge, Random Forest, MLP)
5. Seleccionar mejor modelo según Spearman ρ
6. Guardar meta-modelo entrenado
7. Aplicar meta-modelo a arquitecturas reales
8. Generar predicciones y ranking

### Fase 4: Validación Preliminar (Sección 12)
1. Realizar short-train (10 épocas) sobre las 6 arquitecturas
2. Calcular métricas de validación
3. Generar ranking real preliminar

### Fase 5: Comparación y Análisis (Sección 13)
1. Comparar ranking predicho vs ranking real
2. Calcular métricas de correlación (Spearman ρ, Kendall τ)
3. Analizar top-1 y top-3 accuracy
4. Visualizar resultados

### Fase 6: Entrenamiento Completo (Sección 14)
1. Identificar top-3 arquitecturas según predicción
2. Realizar full-train (80 épocas) sobre top-3
3. Calcular métricas finales (validación y test)
4. Guardar checkpoints de mejores modelos
5. Comparar predicciones vs resultados finales

## Resultados Esperados

### Resultados del Meta-Modelo
- **Mejor modelo:** Random Forest
- **Spearman ρ:** ~0.94 (correlación muy alta)
- **Kendall τ:** ~0.80 (correlación alta)
- **RMSE:** ~4.5 (error bajo)

### Ranking Predicho (Meta-Modelo)
1. ResNet18: ~93.7%
2. ResNet10: ~93.1%
3. ViT-tiny: ~87.3%
4. CNN-small: ~16.7%
5. Han16/Han16HalfClass: ~7.2%

### Ranking Real (Short-Train)
1. ResNet10: ~68.5%
2. ResNet18: ~67.0%
3. Han16HalfClass: ~53.8%
4. CNN-small: ~45.3%
5. ViT-tiny: ~30.7%
6. Han16: ~26.7%

### Resultados Finales (Full-Train - Top-3)
- **ResNet18:** Mejor `val_acc` (~70.8%)
- **ResNet10:** Mejor `test_f1_macro` (~51.5%) y `test_f1_micro` (~61.8%)
- **ViT-tiny:** Rendimiento inferior (~42.1% `val_acc`)

**Nota:** Las métricas de test incluyen tanto métricas de instrumento predominante (multiclase) como métricas multi-label para una evaluación completa.

### Arquitectura Más Competente
Según los resultados del full-train:
- **ResNet18:** Mejor accuracy de validación
- **ResNet10:** Mejores métricas de test set (F1 macro y micro)

## Notas Importantes

### Sobre el Proxy Batch
- El proxy batch es fijo y se usa consistentemente para todas las evaluaciones
- Está normalizado usando z-score per-sample
- Usa muestreo estratificado para representar las 11 clases de IRMAS
- Debe tener exactamente 512 muestras con shape `(512, 1, 128, 43)`

### Sobre NATS-Bench
- NATS-Bench contiene 15,625 arquitecturas en el Topology Search Space
- Se muestrean 400 arquitecturas aleatorias para construir el meta-dataset
- Las accuracies reales provienen de entrenamientos completos en CIFAR-10, CIFAR-100 e ImageNet16-120
- El target del meta-modelo es `real_acc_cifar100`

### Sobre el Meta-Modelo
- El meta-modelo se entrena sobre arquitecturas de NATS-Bench (dominio de imágenes)
- Se aplica a arquitecturas del dominio MIR (audio/espectrogramas)
- Esto es una transferencia de dominio, por lo que las predicciones pueden tener cierto error
- Sin embargo, el meta-modelo captura patrones generales que son útiles para ranking

### Sobre la Validación
- El short-train (10 épocas) proporciona una aproximación del rendimiento real
- El full-train (80 épocas) proporciona el rendimiento final real
- La correlación entre predicciones y realidad valida la efectividad del meta-modelo
- Top-1 y top-3 accuracy miden qué tan bien el meta-modelo identifica las mejores arquitecturas

### Sobre la Ejecución en SLURM
- Todos los trabajos pesados se ejecutan en GPU mediante SLURM
- Los trabajos pueden tomar desde minutos (short-train) hasta horas (full-train)
- Es importante monitorear el estado de los trabajos usando `squeue -u $USER`
- Los archivos de salida (.out) y error (.err) contienen información detallada

### Sobre los Checkpoints
- Los checkpoints se guardan en `results/final/` para top-3 modelos
- Cada checkpoint contiene el estado completo del modelo (pesos, optimizador, etc.)
- Los checkpoints se pueden cargar para evaluación posterior o fine-tuning

## Troubleshooting

### Error: Proxy batch no encontrado
- Verificar que `proxy_batch.npy` existe en el directorio del proyecto
- Ejecutar `proxy_batch.py` para crear el batch si no existe

### Error: NATS-Bench no se puede cargar
- Verificar que el directorio `NATS/NATS-tss-v1_0-3ffb9-simple/` existe
- Verificar que `nats_bench` está instalado: `pip install -e NATS/`
- Verificar que `xautodl` está instalado

### Error: Modelo no se puede adaptar para espectrogramas
- Verificar que `natsbench_utils.py` contiene la función `adapt_model_for_spectrograms`
- Verificar que el modelo tiene un atributo `stem` o primera capa convolucional

### Error: Proxies no se pueden calcular
- Verificar que el proxy batch tiene la forma correcta `(512, 1, 128, 43)`
- Verificar que el modelo está en modo eval: `model.eval()`
- Verificar que hay suficiente memoria GPU disponible

### Error: Meta-modelo no se puede cargar
- Verificar que `meta_model.pkl` existe
- Verificar que las features en `proxies_real.csv` coinciden con las del meta-dataset
- Verificar que el scaler se guardó correctamente en el pickle

### Error: Trabajo SLURM falla
- Revisar archivo .err para ver el error específico
- Verificar que los paths en los scripts son correctos
- Verificar que hay recursos GPU disponibles: `squeue -u $USER`
- Verificar que las dependencias están instaladas en el entorno del cluster

## Referencias

### Papers y Benchmarks
- NATS-Bench: Benchmark for Neural Architecture Search
- Zero-Shot NAS: Técnicas de estimación de rendimiento sin entrenamiento
- IRMAS Dataset: Instrument Recognition in Musical Audio Signals

### Código Base
- Proyecto base de la materia Análisis Multimodal para MIR
- Implementación de modelos basados en CNNs con distintas arquitecturas

## Contacto y Soporte

Para preguntas o problemas relacionados con este notebook, consultar:
- Documentación de cada paso en los archivos `README_PASO*.md`
- Scripts individuales para entender la implementación
- Archivos de salida (.out) y error (.err) de trabajos SLURM
