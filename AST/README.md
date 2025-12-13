# AST_IRMAS — Audio Spectrogram Transformer para reconocimiento de instrumentos

Este notebook implementa y evalúa el modelo **Audio Spectrogram Transformer (AST)** aplicado al **reconocimiento automático de instrumentos musicales** utilizando el conjunto de datos **IRMAS**.

El enfoque se centra en la **clasificación del instrumento predominante (single-label)** durante el entrenamiento y validación, y en la evaluación sobre el conjunto de prueba que contiene **anotaciones multi-etiqueta**, lo que permite analizar la capacidad de generalización del modelo en escenarios más realistas.

---

## Objetivo del notebook

- Adaptar el modelo **AST** al problema de reconocimiento de instrumentos musicales.
- Entrenar el modelo bajo un esquema **single-label** usando IRMAS Train.
- Evaluar el desempeño en **IRMAS Test**, considerando métricas apropiadas para datos multi-etiqueta.
- Analizar el impacto del desbalance de clases y de la diferencia entre esquemas de anotación.

---

## Dataset: IRMAS

El conjunto de datos **IRMAS (Instrument Recognition in Musical Audio Signals)** está compuesto por fragmentos de audio etiquetados por instrumento.

### Clases (11 instrumentos)
```
cel, cla, flu, gac, gel, org, pia, sax, tru, vio, voi
```

### Particiones
- **Entrenamiento**  
  - ~6705 fragmentos de audio  
  - Duración aproximada: 3 segundos  
  - Etiqueta única (instrumento predominante)

- **Prueba**  
  - ~2874 fragmentos de audio  
  - Duración variable (5–20 s)  
  - Anotaciones **multi-etiqueta** (más de un instrumento posible)

---

## Modelo: Audio Spectrogram Transformer (AST)

AST es un modelo basado en **Transformers** que procesa espectrogramas de audio como secuencias de parches, de forma análoga a Vision Transformers.

### Características principales
- Entrada: **espectrogramas log-Mel**
- Tokenización en parches espectro-temporales
- Atención multi-cabeza para capturar dependencias globales
- Capa final adaptada a **11 clases (IRMAS)**

---

## Requisitos

- Python 3.9 o superior
- torch
- torchaudio
- librosa
- numpy
- pandas
- scikit-learn
- matplotlib
- tqdm

Se recomienda GPU con CUDA para acelerar el entrenamiento.

---

## Flujo del notebook

1. Carga y preprocesamiento del audio  
2. Configuración del modelo AST  
3. Entrenamiento supervisado  
4. Evaluación single-label y multi-label  
5. Análisis de resultados  

---

## Resultados principales (referencia)

- **Validación (single-label)**  
  - Accuracy > 0.75  
  - F1 macro ≈ 0.80  
  - mAP macro ≈ 0.80  

- **Prueba (multi-label)**  
  - mAP macro ≈ 0.49  
  - F1 macro ≈ 0.43  

---

## Observaciones

- La diferencia entre esquemas single-label y multi-label afecta el desempeño.
- AST captura patrones espectro-temporales relevantes de manera efectiva.
- El desbalance de clases sigue siendo un reto importante.

---

## Autor

Proyecto desarrollado como parte del curso **Music Information Retrieval (MIR)**.  
Notebook principal: `AST_IRMAS.ipynb`
