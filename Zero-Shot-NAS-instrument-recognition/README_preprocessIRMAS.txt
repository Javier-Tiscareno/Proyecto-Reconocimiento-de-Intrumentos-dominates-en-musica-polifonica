================================================================================
README - MÓDULO DE PREPROCESAMIENTO IRMAS
================================================================================

DESCRIPCIÓN GENERAL
================================================================================

Este módulo (preprocess_IRMAS.py) proporciona clases Dataset de PyTorch para 
cargar y preprocesar el dataset IRMAS (Instrument Recognition in Musical Audio 
Signals). El módulo implementa:

- Carga de archivos de audio WAV del dataset IRMAS
- Transformaciones de audio (resample, espectrogramas Mel)
- División de audios en ventanas para aumentar el dataset (data augmentation)
- Soporte para múltiples estrategias de selección de canal estéreo
- Gestión automática de etiquetas multi-label para archivos de prueba

Adaptado de data3.py del autor Paul Tiemeijer (Towards Music Instrument 
Classification Using Convolutional Neural Networks).


ESTRUCTURA DE ARCHIVOS CREADOS
================================================================================

El módulo genera automáticamente archivos de etiquetas para el conjunto de 
prueba cuando se inicializa IrmasTestset. Estos archivos se guardan en el 
directorio raíz del dataset (data_root) o en un directorio especificado.

ARCHIVOS GENERADOS:
-------------------

1. test_labels_part1.npy
   - Formato: Array de NumPy (dtype=object)
   - Contenido: Array de arrays, donde cada elemento es una lista de índices 
     de clases (multi-label) para cada archivo de prueba de la Parte 1
   - Uso: Carga rápida de etiquetas para procesamiento numérico
   - Estructura: np.array([np.array([0, 3]), np.array([1]), ...])

2. test_labels_part1.json
   - Formato: JSON legible
   - Contenido:
     {
       "metadata": {
         "total_files": <número>,
         "part": 1,
         "class_indices": {"cel": 0, "cla": 1, ...},
         "format": "multi-label (list of class indices per file)",
         "file_order": ["archivo1", "archivo2", ...]
       },
       "labels": {
         "archivo1": [0, 3],
         "archivo2": [1],
         ...
       }
     }
   - Uso: Inspección manual, verificación, y acceso por nombre de archivo

3. test_labels_part2.npy / test_labels_part2.json
   - Mismo formato que Part1, pero para la Parte 2 del test set

4. test_labels_part3.npy / test_labels_part3.json
   - Mismo formato que Part1, pero para la Parte 3 del test set

5. test_labels_all.npy / test_labels_all.json
   - Mismo formato, pero contiene todas las partes combinadas (part=None)

NOTAS IMPORTANTES:
- Los archivos .npy y .json se generan automáticamente la primera vez que se 
  inicializa IrmasTestset con save_labels=True (por defecto).
- Si los archivos ya existen, se cargan automáticamente (load_saved_labels=True 
  por defecto).
- El orden de los archivos en labels_list corresponde al orden en testing_names.
- Las etiquetas son multi-label: cada archivo puede tener múltiples instrumentos.


CLASES PRINCIPALES
================================================================================

1. IRMASDATASET (Dataset de Entrenamiento)
-------------------------------------------

Propósito: Cargar y preprocesar datos de entrenamiento de IRMAS.

Características:
- Cada archivo de entrenamiento tiene ~3 segundos de audio
- Divide cada archivo en múltiples ventanas (windowing)
- Soporta múltiples estrategias de selección de canal estéreo
- Retorna una muestra individual por índice

Inicialización:
    dataset = IrmasDataset(
        data_root="/ruta/al/dataset/IRMAS",
        channel_selectors=[averaged_channel],  # Opcional
        window_size=22000  # Opcional, frames después del resample
    )

Parámetros:
- data_root (str): Ruta al directorio raíz del dataset IRMAS
- channel_selectors (list): Lista de funciones para seleccionar canales.
  Opciones disponibles:
    * averaged_channel: Promedio de ambos canales (por defecto)
    * left_channel: Solo canal izquierdo
    * right_channel: Solo canal derecho
    * middle_channel: Canal medio (L + R) / 2
    * side_channel: Canal lateral (L - R)
- window_size (int): Tamaño de cada ventana en frames (después del resample).
  Por defecto: 22000 frames = 1 segundo a 22050 Hz

Cálculo del tamaño del dataset:
- Cada archivo tiene 66000 frames (después del resample)
- Se divide en: 66000 // window_size ventanas
- Cada ventana se puede procesar con cada channel_selector
- Total: num_archivos × num_canales × num_ventanas

Ejemplo:
    # Dataset básico (1 canal, 3 ventanas por archivo)
    dataset = IrmasDataset(data_root="/path/to/IRMAS")
    # Tamaño: num_archivos × 1 × 3

    # Dataset con múltiples canales (aumenta el tamaño)
    dataset = IrmasDataset(
        data_root="/path/to/IRMAS",
        channel_selectors=[averaged_channel, left_channel, right_channel]
    )
    # Tamaño: num_archivos × 3 × 3

    # Dataset con ventanas más pequeñas (más muestras)
    dataset = IrmasDataset(
        data_root="/path/to/IRMAS",
        window_size=11000  # 6 ventanas por archivo
    )

Formato de salida (__getitem__):
- spec (torch.Tensor): Espectrograma Mel con forma (1, n_mels, time_frames)
  donde n_mels=128 y time_frames depende de window_size
- label (int): Índice de la clase del instrumento (0-10)


2. IRMASTESTSET (Dataset de Prueba)
------------------------------------

Propósito: Cargar y preprocesar datos de prueba de IRMAS.

Características:
- Los archivos de prueba pueden tener múltiples instrumentos (multi-label)
- Los archivos de prueba son más largos (duración variable)
- Genera múltiples espectrogramas por archivo usando ventanas deslizantes
- Retorna TODOS los espectrogramas de un archivo a la vez
- Gestión automática de etiquetas (guarda/carga desde archivos)

Inicialización:
    testset = IrmasTestset(
        data_root="/ruta/al/dataset/IRMAS",
        window_size=22000,  # Opcional
        part=None,  # Opcional: 1, 2, 3, o None (todas)
        labels_dir=None,  # Opcional: directorio para guardar etiquetas
        save_labels=True,  # Opcional: guardar etiquetas si no existen
        load_saved_labels=True  # Opcional: cargar etiquetas guardadas
    )

Parámetros:
- data_root (str): Ruta al directorio raíz del dataset IRMAS
- window_size (int): Tamaño de cada ventana en frames. Por defecto: 22000
- part (int, optional): Parte específica a cargar (1, 2, 3). Si es None, 
  carga todas las partes
- labels_dir (str, optional): Directorio donde guardar/cargar etiquetas.
  Si es None, usa data_root
- save_labels (bool): Si True, guarda las etiquetas en archivos .npy y .json
  si no existen. Por defecto: True
- load_saved_labels (bool): Si True, intenta cargar etiquetas desde archivos
  guardados. Por defecto: True

Estrategia de ventanas deslizantes:
- Usa overlap del 50% (window_size // 2)
- Ventana 0: [0:22000]
- Ventana 1: [11000:33000]  (50% overlap)
- Ventana 2: [22000:44000]  (50% overlap)
- etc.

Formato de salida (__getitem__):
- spectrograms (torch.Tensor): Stack de espectrogramas con forma
  (num_windows, 1, n_mels, time_frames)
- labels (list): Lista de índices de clases presentes (multi-label)

Ejemplo de uso:
    testset = IrmasTestset(data_root="/path/to/IRMAS", part=1)
    spectrograms, true_labels = testset[0]
    # spectrograms.shape = (num_windows, 1, 128, time_frames)
    # true_labels = [0, 3, 7]  # Múltiples instrumentos

    # Evaluación con agregación
    predictions = []
    for spec in spectrograms:
        pred = model(spec.unsqueeze(0))  # Agregar dimensión de batch
        predictions.append(pred)
    # Agregar predicciones (promedio, votación, etc.)


CONFIGURACIÓN DE PARÁMETROS DE AUDIO
================================================================================

Parámetros globales (definidos en el módulo):

1. Frecuencias de muestreo:
   - sample_rate = 44100 Hz (frecuencia original de los archivos IRMAS)
   - resample_rate = 22050 Hz (frecuencia objetivo después del resample)
   - Reducir a la mitad reduce el tamaño de los datos y acelera el 
     procesamiento sin perder información crítica

2. Frames por muestra:
   - frames_per_sample = 66000 frames (22000 * 3 segundos)
   - Cada archivo de entrenamiento tiene ~3 segundos de audio

3. Transformaciones de audio:
   - Resampler: Reduce de 44100 Hz a 22050 Hz
   - MelSpectrogram:
     * n_fft = 1024 (tamaño de la ventana FFT)
     * n_mels = 128 (número de bandas de frecuencia Mel)
     * hop_length = 512 (50% overlap con n_fft=1024)
     * power = 2.0 (magnitud al cuadrado)
   - AmplitudeToDB: Conversión a escala logarítmica (decibeles)
     * top_db = 80

4. Mapa de clases IRMAS:
   - 11 clases de instrumentos:
     'cel' -> cello (índice 0)
     'cla' -> clarinet (índice 1)
     'flu' -> flute (índice 2)
     'gac' -> acoustic_guitar (índice 3)
     'gel' -> electric_guitar (índice 4)
     'org' -> organ (índice 5)
     'pia' -> piano (índice 6)
     'sax' -> saxophone (índice 7)
     'tru' -> trumpet (índice 8)
     'vio' -> violin (índice 9)
     'voi' -> human_singing_voice (índice 10)


ESTRUCTURA ESPERADA DEL DATASET IRMAS
================================================================================

El módulo espera la siguiente estructura de directorios:

IRMAS/
├── IRMAS-TrainingData/
│   ├── cel/
│   │   ├── archivo1.wav
│   │   ├── archivo2.wav
│   │   └── ...
│   ├── cla/
│   ├── flu/
│   └── ... (11 carpetas, una por clase)
│
├── IRMAS-TestingData-Part1/
│   └── Part1/
│       ├── archivo1.wav
│       ├── archivo1.txt  (etiquetas)
│       ├── archivo2.wav
│       ├── archivo2.txt
│       └── ...
│
├── IRMAS-TestingData-Part2/
│   └── IRTestingData-Part2/
│       ├── archivo1.wav
│       ├── archivo1.txt
│       └── ...
│
└── IRMAS-TestingData-Part3/
    └── Part3/
        ├── archivo1.wav
        ├── archivo1.txt
        └── ...

NOTAS:
- Los archivos de entrenamiento están organizados por clase en carpetas
- Los archivos de prueba tienen archivos .txt asociados con las etiquetas
- Los archivos .txt contienen una línea por instrumento presente (multi-label)


EJEMPLOS DE USO
================================================================================

Ejemplo 1: Dataset de entrenamiento básico
-------------------------------------------
    from preprocess_IRMAS import IrmasDataset
    from torch.utils.data import DataLoader

    # Crear dataset
    dataset = IrmasDataset(data_root="/path/to/IRMAS")
    
    # Crear DataLoader
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # Iterar sobre los datos
    for spectrogram, label in dataloader:
        # spectrogram.shape = (batch_size, 1, 128, time_frames)
        # label.shape = (batch_size,)
        # ... entrenar modelo ...


Ejemplo 2: Dataset de entrenamiento con data augmentation
---------------------------------------------------------
    from preprocess_IRMAS import IrmasDataset, averaged_channel, left_channel, right_channel

    # Dataset con múltiples canales (aumenta el tamaño 3x)
    dataset = IrmasDataset(
        data_root="/path/to/IRMAS",
        channel_selectors=[averaged_channel, left_channel, right_channel],
        window_size=22000
    )
    print(f"Tamaño del dataset: {len(dataset)}")


Ejemplo 3: Dataset de prueba con una parte específica
-----------------------------------------------------
    from preprocess_IRMAS import IrmasTestset

    # Cargar solo la Parte 1 del test set
    testset = IrmasTestset(
        data_root="/path/to/IRMAS",
        part=1,
        window_size=22000
    )
    
    # Obtener todos los espectrogramas del primer archivo
    spectrograms, labels = testset[0]
    print(f"Espectrogramas: {spectrograms.shape}")
    print(f"Etiquetas: {labels}")


Ejemplo 4: Dataset de prueba con todas las partes
--------------------------------------------------
    from preprocess_IRMAS import IrmasTestset

    # Cargar todas las partes del test set
    testset = IrmasTestset(
        data_root="/path/to/IRMAS",
        part=None,  # Carga todas las partes
        window_size=22000
    )
    
    # Evaluar sobre todo el test set
    for i in range(len(testset)):
        spectrograms, true_labels = testset[i]
        # ... hacer predicciones y agregar ...


Ejemplo 5: Cargar etiquetas manualmente
----------------------------------------
    from preprocess_IRMAS import load_test_labels

    # Cargar etiquetas de la Parte 1
    labels_list, labels_dict = load_test_labels(
        data_root="/path/to/IRMAS",
        part=1
    )
    
    # labels_list: Lista ordenada de listas de índices
    # labels_dict: Diccionario {nombre_archivo: lista_indices}


FUNCIONES AUXILIARES
================================================================================

1. get_training_entries(data_root)
   - Obtiene todas las entradas de entrenamiento con sus etiquetas
   - Retorna: (training_entries, class_names, class_indices)

2. get_testing_names(data_root, part=None)
   - Obtiene los nombres de archivos de prueba
   - Retorna: (testing_names, testing_dirs)

3. save_test_labels(...)
   - Guarda todas las etiquetas de test en archivos .npy y .json
   - Se llama automáticamente por IrmasTestset si save_labels=True

4. load_test_labels(...)
   - Carga las etiquetas de test desde archivos guardados
   - Se llama automáticamente por IrmasTestset si load_saved_labels=True

5. Selectores de canal:
   - left_channel(waves): Extrae canal izquierdo
   - right_channel(waves): Extrae canal derecho
   - middle_channel(waves): Calcula (L + R) / 2
   - side_channel(waves): Calcula L - R
   - averaged_channel(waves): Promedio de ambos canales (recomendado)


NOTAS IMPORTANTES
================================================================================

1. Formato de datos:
   - Los espectrogramas están en escala logarítmica (decibeles)
   - Formato: (1, n_mels, time_frames) para entrenamiento
   - Formato: (num_windows, 1, n_mels, time_frames) para prueba

2. Multi-label en test:
   - Los archivos de prueba pueden tener múltiples instrumentos
   - Las etiquetas son listas de índices: [0, 3, 7]
   - Para evaluación, considerar métricas multi-label apropiadas

3. Gestión de memoria:
   - IrmasDataset carga archivos bajo demanda (lazy loading)
   - IrmasTestset también carga bajo demanda
   - Los archivos de etiquetas (.npy, .json) se cargan en memoria

4. Rendimiento:
   - Guardar etiquetas en archivos acelera la carga posterior
   - Usar DataLoader con num_workers > 0 para paralelizar la carga
   - El resample a 22050 Hz reduce el tiempo de procesamiento

5. Compatibilidad:
   - Requiere PyTorch y torchaudio
   - Compatible con DataLoader de PyTorch
   - Los tensores están en formato float32


DEPENDENCIAS
================================================================================

- Python 3.x
- PyTorch
- torchaudio
- NumPy
- pathlib (estándar)
- json (estándar)
- glob (estándar)
- os (estándar)


AUTOR Y REFERENCIAS
================================================================================

Adaptado de data3.py del autor Paul Tiemeijer:
"Towards Music Instrument Classification Using Convolutional Neural Networks"

Dataset IRMAS:
Instrument Recognition in Musical Audio Signals
https://www.upf.edu/web/mtg/irmas


VERSIÓN
================================================================================

Versión del módulo: Basado en preprocess_IRMAS.py
Última actualización: Ver fecha del archivo

