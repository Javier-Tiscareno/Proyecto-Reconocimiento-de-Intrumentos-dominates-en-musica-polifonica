## **📌 Objetivo general**

Evaluar si una **Kolmogorov–Arnold Network (KAN)** puede funcionar como **clasificador final (Modelo B)** cuando recibe **embeddings congelados** producidos por un modelo convolucional preentrenado (Modelo A), específicamente **Han16HalfClass**, entrenado previamente con el dataset IRMAS.

---

# ⭐ **1. Modelo A — Han16HalfClass (CNN preentrenada)**

### ✔ Arquitectura

Es una red convolucional profunda tipo Han16 (reducción a la mitad de canales), compuesta por:

- Bloques conv–LeakyReLU–conv–LeakyReLU
- MaxPool cada dos convoluciones
- Dropout regularizado
- Bloque final de reducción espacial (AdaptiveMaxPool2d → Flatten)
- Capas fully-connected finales:
  ```
  ... → AdaptiveMaxPool2d(1)
       → Flatten()
       → Linear(256 → 256)
       → LeakyReLU(0.33)
       → Dropout(0.5)
       → Linear(256 → 11)  # Clasificador final
  ```

### ✔ Papel en el experimento

- Cargar **los pesos .pt ya entrenados**.
- **Congelar todos los parámetros** (no se actualiza nada).
- **Extraer embeddings** en un punto específico (ver sección 2).
- **Ignorar** las capas `Dropout(0.5)` y `Linear(256 → 11)` (clasificador final).

### 🔍 Punto exacto de extracción del embedding

El embedding se extrae **justo después de** `Linear(256 → 256) + LeakyReLU(0.33)`, **antes de** `Dropout(0.5)` y **antes de** `Linear(256 → 11)`.

```
... → Linear(256, 256)
      ↓
    LeakyReLU(0.33)
      ↓
  [ EMBEDDING 256D ] ← Extracción aquí
      ↓
   Dropout(0.5)      ← IGNORADO
      ↓
Linear(256, 11)      ← IGNORADO
```

**Razones:**
- ✅ **Determinista**: No incluye Dropout (ruido aleatorio).
- ✅ **Estable**: Representación latente aprendida, no afectada por técnicas de regularización del clasificador.
- ✅ **Reproducible**: El mismo input siempre produce el mismo embedding.
- ✅ **Dimensión**: 256 (vector de características comprimido).

### ✔ Datos utilizados

Datos preprocesados guardados en: /home/est_posgrado_estefany.moreno/MIR/Codigos/IRMAS/IRMAS_data/preprocessed_spectrograms

Para entender mas sobre estos datos, leer: README_preprocessIRMAS.txt
/home/est_posgrado_estefany.moreno/MIR/Codigos/IRMAS/README_preprocessIRMAS.txt

---

# ⭐ **2. Extracción de embeddings**

Para cada ejemplo (mel-spectrograma de 1 segundo):

1. **Pasar el espectrograma por Modelo A** (con parámetros congelados).
2. **Extraer el embedding** en el punto especificado:
   - Salida de `LeakyReLU( Linear(256 → 256) )`
   - Dimensión: **256**
   - **NO incluye** Dropout ni la capa de clasificación final.
3. **Normalizar embeddings** (L2 o estándar) para estabilidad numérica.
4. **Almacenar** estos vectores como dataset para Modelo B.

👉 Los embeddings representan **información tímbrica comprimida**, ideal para clasificación.

### ⚠️ Importante

- **NO usar** la salida después de Dropout (introduce ruido aleatorio).
- **NO usar** la salida de `Linear(256 → 11)` (está sesgada hacia el clasificador original).
- El embedding debe ser **determinista** y **estable** para garantizar reproducibilidad.

---

# ⭐ **3. Modelo B — KAN (clasificador final)**

### ✔ Arquitectura propuesta

Una red de forma:

```
Linear(256 → 160)
KAN activation (elementwise B-spline)
Dropout(0.1)
Linear(160 → 80)
KAN activation
Linear(80 → 11)

```

Donde:

- knot_count ≈ 8
- degree = 3
- activación = combinación de SiLU + spline + ruido
- loss = CrossEntropy
- se entrenan **solo los parámetros del modelo B**.

### ✔ Rol

Evaluar si la KAN puede aprender fronteras de decisión complejas en el espacio latente generado por el modelo A.

---

# ⭐ **4. Entrenamiento del modelo B**

- Entrenar solo el clasificador KAN.
- Embeddings están **congelados**, no se recalculan ni se modifican.
- Se evalúa con las siguientes métricas:
  - **Accuracy**
  - **F1-score** (Macro y Micro)
  - **Exact Match** (para clasificación multi-label)
  - **Mean Average Precision (MAP)**
  - **Matriz de confusión**