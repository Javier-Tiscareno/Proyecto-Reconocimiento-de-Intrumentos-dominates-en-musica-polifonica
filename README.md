# Reconocimiento de Instrumentos Predominantes en Música Polifónica

**Autor:** Estefany Haideé Moreno Alcalá, María del Rayo Hernandez Delgado, Franciso Javier Tiscareño Alcantar

## Resumen Ejecutivo

Este proyecto presenta tres enfoques distintos para abordar la tarea de reconocimiento de instrumentos musicales predominantes en música polifónica utilizando el dataset IRMAS (Instrument Recognition in Musical Audio Signals). Cada enfoque explora diferentes estrategias arquitecturales y metodológicas, desde clasificadores híbridos basados en embeddings y redes Kolmogorov-Arnold (KAN), hasta técnicas avanzadas de Neural Architecture Search (NAS) con proxies zero-shot, y arquitecturas CNN tradicionales entrenadas end-to-end.

## Dataset

**IRMAS (Instrument Recognition in Musical Audio Signals)**
- **11 clases de instrumentos:** Cello (cel), Clarinet (cla), Flute (flu), Acoustic Guitar (gac), Electric Guitar (gel), Organ (org), Piano (pia), Saxophone (sax), Trumpet (tru), Violin (vio), Human Singing Voice (voi)
- **Formato de entrada:** Espectrogramas Mel con forma `(1, 128, 43)`
  - 1 canal (mono)
  - 128 bandas de frecuencia Mel
  - 43 frames temporales
- **Características:** Dataset desbalanceado con ratio máximo/mínimo de ~3.65
- **Evaluación:** Single-label para entrenamiento/validación, multi-label para test set

## Enfoques Implementados

### Enfoque 1: Clasificador Híbrido con Embeddings y KAN

**Descripción:** Este enfoque utiliza una arquitectura de dos etapas que combina un extractor de características pre-entrenado (Modelo A) con un clasificador basado en Kolmogorov-Arnold Networks (Modelo B).

#### Arquitectura

**Etapa 1 - Extracción de Embeddings (Modelo A):**
- **Modelo base:** Han16HalfClass pre-entrenado
- **Punto de extracción:** Después de `Linear(256→256) + LeakyReLU(0.33)`, antes de `Dropout(0.5)` y `Linear(256→11)`
- **Dimensión de embeddings:** 256
- **Normalización:** L2 o estándar (por defecto L2)
- **Características:** 
  - Modelo congelado durante la extracción
  - Embeddings deterministas y reproducibles
  - Sin ruido de Dropout

**Etapa 2 - Clasificador KAN (Modelo B):**
- **Arquitectura:**
  ```
  Linear(256 → 160)
  KAN activation (elementwise B-spline)
  Dropout(0.1)
  Linear(160 → 80)
  KAN activation
  Linear(80 → 11)
  ```
- **Componentes KAN:**
  - B-spline basis functions de grado 3 con 8 knots
  - KANLayer combina: SiLU(base) + B-spline(x) + ruido
  - Parámetros: `num_grids=8`, `spline_order=3`, `scale_noise=0.1`, `dropout=0.1`

#### Ventajas
- Separación clara entre extracción de características y clasificación
- Embeddings reutilizables para otros clasificadores
- KAN permite modelar relaciones no lineales complejas
- Entrenamiento eficiente (solo se entrena el clasificador KAN)

#### Desventajas
- Requiere dos etapas de entrenamiento
- Dependencia del modelo base pre-entrenado
- Mayor complejidad en el pipeline

#### Archivos Principales
- `embedding_extractor.py`: Script para extraer embeddings del modelo Han16HalfClass
- `kan_classifier.py`: Script para entrenar el clasificador KAN
- `slurm_gpu_extract_embeddings.sh`: Script SLURM para extracción de embeddings
- `slurm_gpu_train_kan.sh`: Script SLURM para entrenamiento del clasificador

#### Resultados Esperados
- **Validación (single-label):** Accuracy, F1-score (macro), Mean Average Precision (MAP)
- **Test (multi-label):** Exact Match, F1-score (macro y micro), Precision, Recall
- **Tiempo de entrenamiento:** ~30-60 minutos en GPU para 50 épocas

#### Documentación
- `Codigos_IRMAS/codigos_oficiales/README_embedding_extractor.md`
- `Codigos_IRMAS/codigos_oficiales/README_kan_classifier.md`

---

### Enfoque 2: Zero-Shot Neural Architecture Search (NAS)

**Descripción:** Este enfoque utiliza técnicas de Zero-Shot NAS para identificar la mejor arquitectura de deep learning sin necesidad de entrenar completamente cada modelo. Utiliza proxies zero-shot que estiman el desempeño de arquitecturas y un ensemble (meta-modelo) entrenado sobre NATS-Bench para predecir el rendimiento.

#### Metodología

**Fase 1: Evaluación en NATS-Bench**
- Muestreo de 400 arquitecturas aleatorias del Topology Search Space de NATS-Bench
- Cálculo de 7 proxies zero-shot para cada arquitectura:
  - NASWOT (Neural Architecture Search Without Training)
  - SynFlow (Synthetic Gradient Flow)
  - Jacobian Norm
  - Fisher Information
  - GradNorm (Gradient Norm)
  - ZenScore
  - TE-NAS Score
- Obtención de accuracies reales de NATS-Bench (CIFAR-10, CIFAR-100, ImageNet16-120)

**Fase 2: Construcción del Meta-Modelo**
- Construcción de meta-dataset con features normalizadas:
  - 7 proxies zero-shot (normalización z-score)
  - `log_params` y `log_flops` (log(x+1) seguido de z-score)
- Entrenamiento de modelos meta:
  - Ridge Regression
  - Random Forest (mejor modelo seleccionado)
  - MLP (64 unidades ocultas)
- Validación mediante Cross-Validation 5-fold
- Selección según Spearman ρ (correlación de rangos)

**Fase 3: Aplicación a Arquitecturas Reales**
- Cálculo de proxies zero-shot para 6 arquitecturas del dominio MIR:
  - Han16, Han16HalfClass, ResNet18, ResNet10, CNN-small, ViT-tiny
- Predicción de rendimiento usando el meta-modelo
- Generación de ranking de arquitecturas

**Fase 4: Validación**
- Short-train (10 épocas) sobre todas las arquitecturas
- Full-train (80 épocas) sobre top-3 arquitecturas según predicción
- Comparación entre ranking predicho y ranking real

#### Proxies Zero-Shot Implementados

1. **NASWOT:** Mide diversidad de activaciones usando determinante de matriz kernel
2. **SynFlow:** Mide importancia de parámetros usando backward pass sintético
3. **Jacobian Norm:** Mide sensibilidad calculando norma de Frobenius del Jacobiano
4. **Fisher Information:** Aproximación usando pseudo-etiquetas
5. **GradNorm:** Norma de gradientes respecto a pérdida con pseudo-etiquetas
6. **ZenScore:** Mide sensibilidad añadiendo ruido gaussiano
7. **TE-NAS Score:** Score basado en teoría de estimación

#### Arquitecturas Evaluadas

- **Han16:** CNN personalizada con 4 bloques convolucionales (~1.5M parámetros)
- **Han16HalfClass:** Variante con FC reducida (~1.2M parámetros)
- **ResNet18:** ResNet adaptado para espectrogramas (~11M parámetros)
- **ResNet10:** ResNet reducido (~5M parámetros)
- **CNN-small:** CNN pequeña con 3 capas (~129K parámetros)
- **ViT-tiny:** Vision Transformer pequeño adaptado (~5.4M parámetros)

#### Ventajas
- Identifica arquitecturas prometedoras sin entrenamiento completo
- Reduce significativamente el tiempo y recursos computacionales
- Permite explorar un espacio amplio de arquitecturas
- Meta-modelo transferible entre dominios (imágenes → audio)

#### Desventajas
- Requiere validación con entrenamiento real para confirmar predicciones
- Transferencia de dominio puede introducir errores
- Dependencia de la calidad de los proxies zero-shot

#### Archivos Principales
- `Zero-shot-proxy-ensemble.ipynb`: Notebook principal con todo el flujo
- `evaluate_natsbench.py`: Evaluación de arquitecturas en NATS-Bench
- `build_meta_dataset.py`: Construcción del meta-dataset y entrenamiento del meta-modelo
- `compute_proxies_real.py`: Cálculo de proxies para arquitecturas reales
- `predict_real.py`: Predicción de rendimiento con meta-modelo
- `short_train.py`: Entrenamiento corto para validación
- `full_train.py`: Entrenamiento completo de top-3 arquitecturas
- `base_modelsIC.py`: Módulo con arquitecturas adaptadas
- `compute_proxies.py`: Módulo con funciones de cálculo de proxies
- `natsbench_utils.py`: Utilidades para trabajar con NATS-Bench

#### Resultados Esperados
- **Meta-modelo:** Spearman ρ ~0.94, Kendall τ ~0.80, RMSE ~4.5
- **Ranking predicho:** ResNet18 > ResNet10 > ViT-tiny > CNN-small > Han16/Han16HalfClass
- **Ranking real (short-train):** ResNet10 > ResNet18 > Han16HalfClass > CNN-small > ViT-tiny > Han16
- **Resultados finales (full-train):** ResNet18 y ResNet10 muestran mejor rendimiento

#### Documentación
- `Proyecto_NAS/Entregables/Zero-Shot-NAS-instrument-recognition/README_Zero-shot-proxy-ensemble.md`

---

### Enfoque 3: CNN Tradicional End-to-End

**Descripción:** Este enfoque utiliza arquitecturas CNN tradicionales entrenadas de forma end-to-end directamente sobre espectrogramas, sin etapas intermedias ni técnicas de NAS.

#### Arquitecturas Disponibles

**1. Han16 (Arquitectura Base)**
- 4 bloques convolucionales (32, 64, 128, 256 canales)
- LeakyReLU(0.33) como activación
- MaxPool2d y AdaptiveMaxPool2d
- Dropout para regularización
- Capa fully-connected grande (1024 unidades)
- **Parámetros:** ~1.5M

**2. Han16HalfClass**
- Misma estructura convolucional que Han16
- Capa fully-connected reducida (256 unidades)
- **Parámetros:** ~1.2M

**3. ResNet18Spectrogram**
- ResNet18 adaptado para espectrogramas
- Primera capa adaptada para 1 canal
- Bloques residuales
- **Parámetros:** ~11M

**4. ResNet10Spectrogram**
- ResNet10 adaptado (versión reducida)
- **Parámetros:** ~5M

**5. CNNSmall**
- 3 capas convolucionales (32, 64, 128 canales)
- BatchNorm para estabilización
- ReLU como activación
- **Parámetros:** ~129K

**6. VisionTransformerTiny**
- Arquitectura basada en Transformers
- Divide espectrograma en patches de 8x8
- 12 bloques Transformer, 3 cabezas de atención
- **Parámetros:** ~5.4M

#### Proceso de Entrenamiento

1. **Preprocesamiento:**
   - Conversión de audio a espectrogramas Mel
   - Normalización z-score per-sample
   - División train/val (80/20)

2. **Entrenamiento:**
   - Optimizador: Adam
   - Learning rate: 0.001 (con scheduler)
   - Loss: CrossEntropyLoss (con balanceo de clases opcional)
   - Batch size: 32
   - Épocas: 20-80 (dependiendo del modelo)

3. **Evaluación:**
   - Validación: Accuracy, F1-score (macro), MAP
   - Test: Métricas multi-label (Exact Match, F1 macro/micro, Precision, Recall)

#### Ventajas
- Implementación directa y sencilla
- Entrenamiento end-to-end optimizado para la tarea
- Sin dependencias externas (NATS-Bench, modelos pre-entrenados)
- Fácil de interpretar y depurar

#### Desventajas
- Requiere entrenamiento completo de cada arquitectura
- No explora automáticamente el espacio de arquitecturas
- Mayor tiempo computacional para evaluar múltiples arquitecturas
- Puede requerir más experimentación manual

#### Archivos Principales
- `base_modelsIC.py`: Módulo con todas las arquitecturas adaptadas
- `short_train.py`: Entrenamiento corto para evaluación rápida
- `full_train.py`: Entrenamiento completo
- `train_han_full.py`: Entrenamiento específico de modelos Han
- Scripts SLURM para ejecución en GPU

#### Resultados Esperados
- **Han16HalfClass:** Mejor rendimiento que Han16 (~70% val_acc)
- **ResNet18/ResNet10:** Mejores métricas generales (~70% val_acc, ~60% test_f1_micro)
- **CNN-small:** Rendimiento moderado pero eficiente
- **ViT-tiny:** Rendimiento variable dependiendo de la configuración

#### Documentación
- `Proyecto_NAS/Entregables/Zero-Shot-NAS-instrument-recognition/README_base_modelsIC.md`
- `Proyecto_NAS/Entregables/Zero-Shot-NAS-instrument-recognition/README_train_han.md`

---

## Comparación de Enfoques

| Característica | Enfoque 1: Embeddings + KAN | Enfoque 2: Zero-Shot NAS | Enfoque 3: CNN End-to-End |
|----------------|---------------------------|--------------------------|---------------------------|
| **Complejidad** | Media (2 etapas) | Alta (múltiples fases) | Baja (directo) |
| **Tiempo de desarrollo** | Medio | Alto | Bajo |
| **Tiempo de entrenamiento** | Bajo (solo clasificador) | Medio (validación requerida) | Alto (cada arquitectura) |
| **Exploración de arquitecturas** | No | Sí (automática) | No (manual) |
| **Dependencias externas** | Modelo base pre-entrenado | NATS-Bench | Ninguna |
| **Interpretabilidad** | Media | Baja | Alta |
| **Escalabilidad** | Media | Alta | Baja |
| **Mejor para** | Clasificación refinada | Selección de arquitectura | Entrenamiento directo |

## Requisitos del Sistema

### Software
- Python 3.10 o superior
- PyTorch (>= 1.8.0)
- NumPy, Pandas, scikit-learn
- matplotlib, seaborn (visualizaciones)
- tqdm (barras de progreso)

### Hardware
- GPU NVIDIA (recomendado para entrenamiento)
- CUDA (para ejecución en GPU)
- SLURM (para ejecución en cluster)

### Dependencias Especializadas
- `nats_bench`: API de NATS-Bench (solo Enfoque 2)
- `xautodl`: Requerido para crear modelos desde NATS-Bench (solo Enfoque 2)
  - Instalación: `pip install git+https://github.com/D-X-Y/AutoDL-Projects.git`
- `timm` o `torchvision`: Para algunas arquitecturas (opcional)

## Estructura del Proyecto

```
Proyecto_MIR/
├── Codigos_IRMAS/
│   ├── codigos_oficiales/
│   │   ├── embedding_extractor.py          # Enfoque 1
│   │   ├── kan_classifier.py               # Enfoque 1
│   │   ├── README_embedding_extractor.md
│   │   └── README_kan_classifier.md
│   └── ...
├── Proyecto_NAS/
│   └── Entregables/
│       └── Zero-Shot-NAS-instrument-recognition/
│           ├── Zero-shot-proxy-ensemble.ipynb  # Enfoque 2
│           ├── evaluate_natsbench.py
│           ├── build_meta_dataset.py
│           ├── compute_proxies_real.py
│           ├── predict_real.py
│           ├── short_train.py
│           ├── full_train.py
│           ├── base_modelsIC.py            # Enfoque 3
│           ├── compute_proxies.py
│           ├── natsbench_utils.py
│           └── README_*.md
└── README.md                               # Este archivo
```

## Flujo de Trabajo Recomendado

### Para Nuevos Usuarios
1. **Empezar con Enfoque 3:** Implementación más directa y fácil de entender
2. **Explorar Enfoque 1:** Si se necesita refinamiento o clasificación especializada
3. **Aplicar Enfoque 2:** Si se requiere selección automática de arquitectura

### Para Investigación
1. **Comparar los tres enfoques** en el mismo dataset y métricas
2. **Analizar trade-offs** entre complejidad, tiempo y rendimiento
3. **Combinar técnicas** de diferentes enfoques (ej: usar NAS para seleccionar arquitectura base, luego aplicar KAN)

## Métricas de Evaluación

### Validación (Single-Label)
- **Accuracy:** Precisión global
- **F1-score (macro):** F1 promedio sobre todas las clases
- **Mean Average Precision (MAP):** Precisión promedio media

### Test Set (Multi-Label)
- **Exact Match:** Proporción de predicciones exactas
- **F1-score (macro):** F1 promedio por clase
- **F1-score (micro):** F1 global (micro-average)
- **Precision (macro):** Precisión promedio
- **Recall (macro):** Recall promedio
- **Predominant Accuracy:** Accuracy del instrumento predominante

## Notas Importantes

### Sobre el Dataset IRMAS
- El dataset está desbalanceado (ratio ~3.65)
- Se recomienda usar balanceo de clases (Weighted CrossEntropyLoss o Focal Loss)
- El test set es multi-label, mientras que train/val son single-label
- Cada archivo de test puede tener múltiples instrumentos

### Sobre la Reproducibilidad
- Todos los scripts usan semilla fija (42) por defecto
- Los resultados pueden variar ligeramente dependiendo del hardware
- Se recomienda documentar la versión de PyTorch y CUDA utilizada

### Sobre la Ejecución en SLURM
- Todos los trabajos pesados están configurados para ejecutarse en GPU
- Monitorear trabajos con: `squeue -u $USER`
- Revisar logs en archivos `.out` y `.err`

## Troubleshooting

### Error: CUDA out of memory
- Reducir `batch_size` (ej: de 32 a 16)
- Usar `gradient_checkpointing` si está disponible
- Procesar en batches más pequeños

### Error: Modelo no se puede cargar
- Verificar que los pesos están en el formato correcto (`.pt` o `.ckpt`)
- Verificar que la arquitectura coincide con los pesos guardados
- Revisar la versión de PyTorch

### Error: NATS-Bench no se puede cargar (Enfoque 2)
- Verificar que el directorio `NATS/NATS-tss-v1_0-3ffb9-simple/` existe
- Instalar `nats_bench`: `pip install -e NATS/`
- Instalar `xautodl`: `pip install git+https://github.com/D-X-Y/AutoDL-Projects.git`

### Error: Embeddings no encontrados (Enfoque 1)
- Ejecutar `embedding_extractor.py` primero
- Verificar que el modelo base pre-entrenado existe
- Revisar las rutas en los scripts

## Referencias

### Papers y Benchmarks
- **IRMAS Dataset:** Bosch, J. J., et al. "A Comparison of Sound Segregation Techniques for Predominant Instrument Recognition in Musical Audio Signals", ISMIR 2012
- **NATS-Bench:** Benchmark for Neural Architecture Search
- **Zero-Shot NAS:** Técnicas de estimación de rendimiento sin entrenamiento
- **Kolmogorov-Arnold Networks:** Liu, Z., et al. "KAN: Kolmogorov-Arnold Networks", 2024

### Código Base
- Proyecto base de la materia Análisis Multimodal para MIR
- Implementación de modelos basados en CNNs con distintas arquitecturas

## Contacto y Soporte

Para preguntas o problemas relacionados con este proyecto:
- Consultar la documentación específica de cada enfoque en los archivos `README_*.md`
- Revisar los scripts individuales para entender la implementación
- Verificar archivos de salida (`.out`) y error (`.err`) de trabajos SLURM

## Licencia

Este proyecto es parte de un trabajo académico. Por favor, consultar con el autor antes de usar o distribuir.

---

**Última actualización:** Diciembre 2024
