"""
Módulo para preprocesar el dataset IRMAS (Instrument Recognition in Musical Audio Signals).

Este módulo proporciona clases Dataset para entrenamiento y prueba que:
- Cargan archivos de audio WAV del dataset IRMAS
- Aplican transformaciones de audio (resample, espectrogramas Mel)
- Dividen los audios en ventanas para aumentar el dataset
- Soportan múltiples estrategias de selección de canal estéreo

Adaptado de data3.py del autor Paul Tiemeijer (Towards Music Instrument Classification Using Convolutional Neural Networks).
con rutas configurables como en load_IRMAS_dataset.py
"""

import os
import os.path as path
from torch.utils.data import Dataset, DataLoader
import torchaudio
from torchaudio import transforms, functional
import torch
import numpy as np
from pathlib import Path
from typing import Optional, List, Tuple, Dict
import glob
import json


# ============================================================================
# CONFIGURACIÓN DE PARÁMETROS DE AUDIO
# ============================================================================

# Parámetros de audio
sample_rate = 44100      # Frecuencia de muestreo original de los archivos IRMAS (Hz)
resample_rate = 22050    # Frecuencia de muestreo objetivo después del resample (Hz)
                        # Reducir a la mitad reduce el tamaño de los datos y acelera el procesamiento

# Cada archivo de entrenamiento tiene aproximadamente 3 segundos de audio
# Después del resample a 22050 Hz: 22050 * 3 = 66000 frames por archivo
frames_per_sample = 22000 * 3  # 66000 frames totales por muestra de audio

# Mapa de clases IRMAS: código corto -> nombre completo
IRMAS_CLASS_MAP = {
    'cel': 'cello',
    'cla': 'clarinet',
    'flu': 'flute',
    'gac': 'acoustic_guitar',
    'gel': 'electric_guitar',
    'org': 'organ',
    'pia': 'piano',
    'sax': 'saxophone',
    'tru': 'trumpet',
    'vio': 'violin',
    'voi': 'human_singing_voice'
}


# ============================================================================
# TRANSFORMACIONES DE AUDIO
# ============================================================================

# Resampler: Reduce la frecuencia de muestreo de 44100 Hz a 22050 Hz
# Esto reduce el tamaño de los datos y acelera el procesamiento
# sin perder información crítica para reconocimiento de instrumentos
resampler = transforms.Resample(orig_freq=sample_rate,
                                new_freq=resample_rate)

# Transformación a Espectrograma Mel (MelSpectrogram)
# Los espectrogramas Mel son representaciones tiempo-frecuencia que:
# - Aplican una escala de frecuencia logarítmica (escala Mel) que se aproxima
#   a la percepción humana del tono
# - Son ideales para reconocimiento de instrumentos musicales
toSpectogram = transforms.MelSpectrogram(
    sample_rate=resample_rate,    # Frecuencia de muestreo después del resample
    normalized=False,              # No normalizar (se normaliza manualmente después)
    n_fft=1024,                    # Tamaño de la ventana FFT (1024 muestras)
    n_mels=128,                    # Número de bandas de frecuencia Mel (128 bins)
    hop_length=512,                # Desplazamiento entre ventanas (50% overlap con n_fft=1024)
    pad_mode="constant",          # Rellenar con ceros en los bordes
    power=2.0                      # Potencia del espectrograma (magnitud al cuadrado)
)

# Conversión a escala logarítmica (decibeles)
# Esto comprime el rango dinámico y hace que el espectrograma sea más robusto
toDB = transforms.AmplitudeToDB(stype="amplitude", top_db=80)


# ============================================================================
# SELECTORES DE CANAL ESTÉREO
# ============================================================================
# Estas funciones extraen diferentes representaciones de audio estéreo
# para aumentar la variabilidad del dataset o probar diferentes estrategias

def left_channel(waves):
    """
    Extrae solo el canal izquierdo del audio estéreo.
    
    Args:
        waves (torch.Tensor): Tensor de forma (2, n_samples) con canales L y R
    
    Returns:
        torch.Tensor: Tensor de forma (n_samples,) con solo el canal izquierdo
    """
    return waves[0]

def right_channel(waves):
    """
    Extrae solo el canal derecho del audio estéreo.
    
    Args:
        waves (torch.Tensor): Tensor de forma (2, n_samples) con canales L y R
    
    Returns:
        torch.Tensor: Tensor de forma (n_samples,) con solo el canal derecho
    """
    return waves[1]

def middle_channel(waves):
    """
    Calcula el canal medio (M) = (L + R) / 2.
    Representa información que está en el centro (mono).
    
    Args:
        waves (torch.Tensor): Tensor de forma (2, n_samples) con canales L y R
    
    Returns:
        torch.Tensor: Tensor de forma (n_samples,) con el canal medio
    """
    return waves[0] + waves[1]

def side_channel(waves):
    """
    Calcula el canal lateral (S) = L - R.
    Representa información de diferencias entre canales (estéreo).
    
    Args:
        waves (torch.Tensor): Tensor de forma (2, n_samples) con canales L y R
    
    Returns:
        torch.Tensor: Tensor de forma (n_samples,) con el canal lateral
    """
    return waves[0] - waves[1]

def averaged_channel(waves):
    """
    Calcula el promedio de ambos canales.
    Similar a middle_channel pero usando mean() que es más numéricamente estable.
    
    Args:
        waves (torch.Tensor): Tensor de forma (2, n_samples) con canales L y R
    
    Returns:
        torch.Tensor: Tensor de forma (n_samples,) con el promedio de canales
    """
    return waves.mean(axis=0)


# ============================================================================
# FUNCIONES AUXILIARES PARA CARGAR DATOS
# ============================================================================

def get_training_entries(data_root: str) -> List[Tuple[str, int]]:
    """
    Obtiene todas las entradas de entrenamiento con sus etiquetas.
    
    Args:
        data_root (str): Ruta al directorio raíz del dataset IRMAS
    
    Returns:
        list: Lista de tuplas (ruta_archivo, índice_clase)
    """
    training_dir = os.path.join(data_root, 'IRMAS-TrainingData')
    
    if not os.path.exists(training_dir):
        raise FileNotFoundError(f'No se encontró el directorio: {training_dir}')
    
    class_names = sorted(IRMAS_CLASS_MAP.keys())
    class_indices = {name: i for i, name in enumerate(class_names)}
    
    training_entries = []
    
    for class_name in class_names:
        class_dir = os.path.join(training_dir, class_name)
        if not os.path.exists(class_dir):
            print(f'Advertencia: No se encontró la carpeta {class_dir}')
            continue
        
        wav_files = glob.glob(os.path.join(class_dir, '*.wav'))
        for wav_file in wav_files:
            training_entries.append((wav_file, class_indices[class_name]))
    
    return training_entries, class_names, class_indices


def get_testing_names(data_root: str, part: Optional[int] = None) -> Tuple[List[str], any]:
    """
    Obtiene los nombres de archivos de prueba.
    
    Args:
        data_root (str): Ruta al directorio raíz del dataset IRMAS
        part (int, optional): Parte específica a cargar (1, 2, 3). Si es None, carga todas.
    
    Returns:
        tuple: (testing_names, testing_dirs)
            - testing_names: Lista de nombres de archivos (sin extensión)
            - testing_dirs: Si part es None, lista de directorios. Si part es específico, un solo directorio.
    """
    part_folders = {
        1: ('IRMAS-TestingData-Part1', 'Part1'),
        2: ('IRMAS-TestingData-Part2', 'IRTestingData-Part2'),
        3: ('IRMAS-TestingData-Part3', 'Part3')
    }
    
    if part is not None:
        if part not in [1, 2, 3]:
            raise ValueError(f'La parte debe ser 1, 2 o 3, se recibió: {part}')
        
        part_dir_name, subfolder_name = part_folders[part]
        part_dir = os.path.join(data_root, part_dir_name, subfolder_name)
        
        if not os.path.exists(part_dir):
            raise FileNotFoundError(f'No se encontró el directorio: {part_dir}')
        
        wav_files = glob.glob(os.path.join(part_dir, '*.wav'))
        testing_names = [os.path.splitext(os.path.basename(f))[0] for f in wav_files]
        return testing_names, part_dir
    else:
        # Cargar todas las partes
        all_names = []
        all_dirs = []
        for p in [1, 2, 3]:
            part_dir_name, subfolder_name = part_folders[p]
            part_dir = os.path.join(data_root, part_dir_name, subfolder_name)
            
            if not os.path.exists(part_dir):
                print(f'Advertencia: No se encontró el directorio: {part_dir}')
                continue
            
            wav_files = glob.glob(os.path.join(part_dir, '*.wav'))
            names = [os.path.splitext(os.path.basename(f))[0] for f in wav_files]
            all_names.extend(names)
            all_dirs.append(part_dir)
        return all_names, all_dirs


def get_test_file_name(data_root: str, name: str, part_dir: str) -> str:
    """
    Construye la ruta completa al archivo de audio de prueba.
    
    Args:
        data_root (str): Ruta al directorio raíz del dataset IRMAS
        name (str): Nombre del archivo sin extensión
        part_dir (str): Directorio de la parte del test set
    
    Returns:
        str: Ruta completa al archivo .wav
    """
    return os.path.join(part_dir, name + ".wav")


def get_test_labels(data_root: str, name: str, part_dir: str, class_indices: dict) -> List[int]:
    """
    Lee las etiquetas de un archivo de prueba desde su archivo .txt asociado.
    
    Los archivos de prueba pueden tener múltiples instrumentos (multi-label),
    por lo que cada archivo tiene un .txt con las clases presentes.
    
    Args:
        data_root (str): Ruta al directorio raíz del dataset IRMAS
        name (str): Nombre del archivo sin extensión
        part_dir (str): Directorio de la parte del test set
        class_indices (dict): Diccionario que mapea nombre de clase -> índice
    
    Returns:
        list: Lista de índices de clases presentes en el audio
    """
    annotation_file = os.path.join(part_dir, name + ".txt")
    labels = []
    if os.path.exists(annotation_file):
        with open(annotation_file, 'r') as f:
            label_names = [line.strip() for line in f.readlines() if line.strip()]
            labels = [class_indices[label] for label in label_names if label in class_indices]
    return labels


def save_test_labels(data_root: str, 
                     testing_names: List[str],
                     name_to_dir: Dict[str, str],
                     class_indices: dict,
                     output_dir: Optional[str] = None,
                     part: Optional[int] = None) -> Tuple[str, str]:
    """
    Guarda todas las etiquetas de test en archivos .npy y .json.
    
    Args:
        data_root (str): Ruta al directorio raíz del dataset IRMAS
        testing_names (List[str]): Lista de nombres de archivos de prueba
        name_to_dir (Dict[str, str]): Mapeo de nombres a directorios
        class_indices (dict): Diccionario que mapea nombre de clase -> índice
        output_dir (str, optional): Directorio donde guardar los archivos. 
                                   Si es None, usa data_root
        part (int, optional): Parte del test set (1, 2, 3). Si es None, usa "all"
    
    Returns:
        tuple: (path_npy, path_json) - Rutas a los archivos guardados
    """
    if output_dir is None:
        output_dir = data_root
    
    # Crear directorio si no existe
    os.makedirs(output_dir, exist_ok=True)
    
    # Determinar nombre de archivo según la parte
    if part is not None:
        suffix = f"_part{part}"
    else:
        suffix = "_all"
    
    npy_path = os.path.join(output_dir, f"test_labels{suffix}.npy")
    json_path = os.path.join(output_dir, f"test_labels{suffix}.json")
    
    # Leer todas las etiquetas
    all_labels = []
    labels_dict = {}
    
    print(f"Leyendo etiquetas de {len(testing_names)} archivos de prueba...")
    for i, name in enumerate(testing_names):
        part_dir = name_to_dir[name]
        labels = get_test_labels(data_root, name, part_dir, class_indices)
        all_labels.append(labels)
        labels_dict[name] = labels
        
        if (i + 1) % 500 == 0:
            print(f"  Procesados {i + 1}/{len(testing_names)} archivos...")
    
    # Guardar como .npy (array de arrays)
    # Convertir a lista de arrays numpy para guardar
    labels_array = np.array([np.array(labels, dtype=np.int32) for labels in all_labels], dtype=object)
    np.save(npy_path, labels_array)
    print(f"✓ Etiquetas guardadas en: {npy_path}")
    
    # Guardar como .json (más legible y con nombres de archivos)
    json_data = {
        'metadata': {
            'total_files': len(testing_names),
            'part': part if part is not None else 'all',
            'class_indices': class_indices,
            'format': 'multi-label (list of class indices per file)',
            'file_order': testing_names  # Guardar el orden de archivos para verificación
        },
        'labels': labels_dict
    }
    
    with open(json_path, 'w') as f:
        json.dump(json_data, f, indent=2)
    print(f"✓ Etiquetas guardadas en: {json_path}")
    
    return npy_path, json_path


def load_test_labels(npy_path: Optional[str] = None,
                     json_path: Optional[str] = None,
                     data_root: Optional[str] = None,
                     part: Optional[int] = None) -> Tuple[List[List[int]], Dict[str, List[int]]]:
    """
    Carga las etiquetas de test desde archivos guardados.
    
    Args:
        npy_path (str, optional): Ruta al archivo .npy. Si es None, intenta construirla.
        json_path (str, optional): Ruta al archivo .json. Si es None, intenta construirla.
        data_root (str, optional): Directorio raíz. Necesario si npy_path o json_path son None.
        part (int, optional): Parte del test set. Necesario si npy_path o json_path son None.
    
    Returns:
        tuple: (labels_list, labels_dict)
            - labels_list: Lista de listas de índices (ordenada según testing_names)
            - labels_dict: Diccionario {nombre_archivo: lista_indices}
    
    Raises:
        FileNotFoundError: Si los archivos no existen
    """
    # Construir rutas si no se proporcionaron
    if npy_path is None or json_path is None:
        if data_root is None:
            raise ValueError("data_root debe proporcionarse si npy_path o json_path son None")
        
        if part is not None:
            suffix = f"_part{part}"
        else:
            suffix = "_all"
        
        if npy_path is None:
            npy_path = os.path.join(data_root, f"test_labels{suffix}.npy")
        if json_path is None:
            json_path = os.path.join(data_root, f"test_labels{suffix}.json")
    
    # Verificar que los archivos existan
    if not os.path.exists(npy_path):
        raise FileNotFoundError(f"No se encontró el archivo: {npy_path}")
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"No se encontró el archivo: {json_path}")
    
    # Cargar desde .npy
    labels_array = np.load(npy_path, allow_pickle=True)
    labels_list = [labels.tolist() if isinstance(labels, np.ndarray) else labels 
                   for labels in labels_array]
    
    # Cargar desde .json (para obtener el diccionario con nombres)
    with open(json_path, 'r') as f:
        json_data = json.load(f)
        labels_dict = json_data['labels']
    
    print(f"✓ Etiquetas cargadas desde: {npy_path}")
    print(f"  Total de archivos: {len(labels_list)}")
    
    return labels_list, labels_dict


# ============================================================================
# CLASE IRMASDATASET - Dataset de Entrenamiento
# ============================================================================

class IrmasDataset(Dataset):
    """
    Dataset de PyTorch para cargar y preprocesar datos de entrenamiento de IRMAS.
    
    Este dataset implementa una estrategia de data augmentation mediante:
    1. División de cada archivo de audio en múltiples ventanas (windowing)
    2. Soporte para múltiples estrategias de selección de canal estéreo
    
    Ejemplo de uso:
        # Dataset básico con canal promediado
        dataset = IrmasDataset(data_root="/path/to/IRMAS")
        
        # Dataset con múltiples canales (aumenta el tamaño del dataset)
        dataset = IrmasDataset(
            data_root="/path/to/IRMAS",
            channel_selectors=[averaged_channel, left_channel, right_channel]
        )
        
        # Dataset con ventanas más pequeñas (más muestras por archivo)
        dataset = IrmasDataset(
            data_root="/path/to/IRMAS",
            window_size=11000
        )  # 6 ventanas por archivo en lugar de 3
    """
    
    def __init__(self,
                data_root: str,
                channel_selectors: List = None,
                window_size: int = 22000):
        """
        Inicializa el dataset de entrenamiento.
        
        Args:
            data_root (str): Ruta al directorio raíz del dataset IRMAS
            channel_selectors (list): Lista de funciones para seleccionar canales.
                                     Cada función toma un tensor (2, n) y retorna (n,).
                                     Por defecto usa [averaged_channel].
            window_size (int): Tamaño de cada ventana de audio en frames (después del resample).
                              Por defecto 22000 frames = 1 segundo a 22050 Hz.
        
        Cálculo del tamaño del dataset:
            - Cada archivo tiene frames_per_sample frames (66000)
            - Se divide en windows_per_sample ventanas (66000 // window_size)
            - Cada ventana se puede procesar con cada channel_selector
            - Total: num_archivos × num_canales × num_ventanas
        """
        self.data_root = data_root
        
        if channel_selectors is None:
            channel_selectors = [averaged_channel]
        
        self.channel_selectors = channel_selectors
        self.window_size = window_size
        self.channels_per_sample = len(channel_selectors)  # Número de estrategias de canal
        self.windows_per_sample = frames_per_sample // window_size  # Ventanas por archivo
        
        # Cargar entradas de entrenamiento
        self.training_entries, self.class_names, self.class_indices = get_training_entries(data_root)
        
        # Total de muestras = archivos × canales × ventanas
        self.sample_count = len(self.training_entries) * self.channels_per_sample * self.windows_per_sample

    def __len__(self):
        """
        Retorna el número total de muestras en el dataset.
        
        Returns:
            int: Número total de muestras (archivos × canales × ventanas)
        """
        return self.sample_count

    def unpack_index(self, index):
        """
        Convierte un índice lineal en índices multidimensionales.
        
        Esta es la operación inversa de pack_index. Descompone un índice único
        en sus componentes: archivo, canal y ventana.
        
        Args:
            index (int): Índice lineal único (0 a sample_count-1)
        
        Returns:
            tuple: (sample_index, channel_index, window_index)
                - sample_index: qué archivo de audio usar
                - channel_index: qué selector de canal aplicar
                - window_index: qué ventana extraer del archivo
        
        Ejemplo:
            Con 100 archivos, 2 canales, 3 ventanas:
            unpack_index(35) = (5, 1, 2)
        """
        # Calcular qué archivo corresponde a este índice
        samples_per_file = self.channels_per_sample * self.windows_per_sample
        sample_index = index // samples_per_file
        
        # Calcular el offset dentro de este archivo
        offset = index - sample_index * samples_per_file
        
        # Calcular qué canal y ventana dentro del archivo
        channel_index = offset // self.windows_per_sample
        window_index = offset % self.windows_per_sample
        
        return sample_index, channel_index, window_index

    def get_labeled_audio(self, index):
        """
        Carga y preprocesa una ventana de audio con su etiqueta.
        
        Pipeline de procesamiento:
        1. Determina qué archivo, canal y ventana usar
        2. Carga el archivo de audio
        3. Selecciona el canal apropiado (L, R, promedio, etc.)
        4. Normaliza el audio dividiendo por el máximo
        5. Resamplea a 22050 Hz
        6. Extrae la ventana específica
        
        Args:
            index (int): Índice de la muestra en el dataset
        
        Returns:
            tuple: (wave, label)
                - wave (torch.Tensor): Tensor 1D con la ventana de audio preprocesada
                - label (int): Índice de la clase del instrumento
        """
        # Descomponer el índice en sus componentes
        sample_index, channel_index, window_index = self.unpack_index(index)

        # Obtener la ruta del archivo y su etiqueta
        file, label = self.training_entries[sample_index]

        # Cargar el archivo de audio (retorna tensor de forma (canales, muestras))
        channels, sr = torchaudio.load(file)

        # Aplicar el selector de canal apropiado (ej: promedio, izquierdo, etc.)
        wave = self.channel_selectors[channel_index](channels)
        
        # Normalización: dividir por el máximo para que esté en [-1, 1]
        wave = wave / wave.max()
        
        # Resamplear de 44100 Hz a 22050 Hz
        wave = resampler(wave)
        
        # Extraer la ventana específica del audio
        # Ejemplo con window_size=22000: ventana 0 = [0:22000], ventana 1 = [22000:44000], etc.
        wave = wave[window_index*self.window_size : (window_index+1)*self.window_size]

        return wave, label

    def get_labeled_spectogram(self, index):
        """
        Genera un espectrograma Mel con su etiqueta.
        
        Args:
            index (int): Índice de la muestra en el dataset
        
        Returns:
            tuple: (spec, label)
                - spec (torch.Tensor): Espectrograma Mel en escala logarítmica (dB)
                - label (int): Índice de la clase del instrumento
        """
        # Obtener el audio preprocesado
        wave, label = self.get_labeled_audio(index)
        
        # Convertir a espectrograma Mel y luego a escala logarítmica (dB)
        spec = toDB(toSpectogram(wave))  # normalize? - La normalización se hace en el modelo
        
        return spec, label

    def __getitem__(self, index):
        """
        Método requerido por PyTorch Dataset. Retorna una muestra lista para el modelo.
        
        El formato de salida es compatible con modelos CNN que esperan:
        - Input: (batch, channels, height, width) = (1, 1, n_mels, time_frames)
        - Output: etiqueta de clase (int)
        
        Args:
            index (int): Índice de la muestra
        
        Returns:
            tuple: (spec, label)
                - spec (torch.Tensor): Espectrograma con forma (1, n_mels, time_frames)
                - label (int): Índice de la clase del instrumento
        """
        # Obtener el espectrograma
        spec, label = self.get_labeled_spectogram(index)
        
        # Redimensionar para que tenga el formato correcto para CNN
        # De (n_mels, time_frames) a (1, n_mels, time_frames)
        # El 1 es el canal (como RGB tiene 3 canales, aquí tenemos 1 canal de frecuencia)
        w, h = spec.shape
        spec = spec.reshape(1, w, h)
        
        return spec, label


# ============================================================================
# CLASE IRMASTESTSET - Dataset de Prueba
# ============================================================================

class IrmasTestset(Dataset):
    """
    Dataset de PyTorch para cargar y preprocesar datos de prueba de IRMAS.
    
    Diferencias clave con IrmasDataset:
    1. Los archivos de prueba pueden tener múltiples instrumentos (multi-label)
    2. Los archivos de prueba son más largos (no tienen una duración fija de 3 segundos)
    3. Se generan múltiples espectrogramas por archivo usando ventanas deslizantes con overlap
    4. Retorna todos los espectrogramas de un archivo a la vez (no uno por uno)
    
    Estrategia de ventanas deslizantes:
    - Usa overlap del 50% (window_size // 2) para capturar mejor la información
    - Esto asegura que no se pierdan características importantes en los bordes
    
    Ejemplo de uso:
        testset = IrmasTestset(data_root="/path/to/IRMAS", window_size=22000)
        spectrograms, labels = testset[0]  # Retorna todos los espectrogramas del primer archivo
        # spectrograms.shape = (num_windows, 1, n_mels, time_frames)
        # labels = [0, 3, 7]  # Lista de índices de clases presentes
    """
    
    def __init__(self, 
                 data_root: str, 
                 window_size: int = 22000, 
                 part: Optional[int] = None,
                 labels_dir: Optional[str] = None,
                 save_labels: bool = True,
                 load_saved_labels: bool = True):
        """
        Inicializa el dataset de prueba.
        
        Args:
            data_root (str): Ruta al directorio raíz del dataset IRMAS
            window_size (int): Tamaño de cada ventana de audio en frames (después del resample).
                             Por defecto 22000 frames = 1 segundo a 22050 Hz.
            part (int, optional): Parte específica a cargar (1, 2, 3). Si es None, carga todas.
            labels_dir (str, optional): Directorio donde guardar/cargar etiquetas. 
                                       Si es None, usa data_root.
            save_labels (bool): Si True, guarda las etiquetas en archivos .npy y .json
                               si no existen. Por defecto True.
            load_saved_labels (bool): Si True, intenta cargar etiquetas desde archivos guardados
                                     en lugar de leer los .txt cada vez. Por defecto True.
        """
        self.data_root = data_root
        self.window_size = window_size
        self.part = part
        self.labels_dir = labels_dir if labels_dir is not None else data_root
        self.save_labels = save_labels
        self.load_saved_labels = load_saved_labels
        
        # Cargar nombres de archivos de prueba
        self.testing_names, self.testing_dirs = get_testing_names(data_root, part=part)
        
        # Obtener class_indices
        class_names = sorted(IRMAS_CLASS_MAP.keys())
        self.class_indices = {name: i for i, name in enumerate(class_names)}
        
        # Crear mapeo de nombres a directorios
        self.name_to_dir = {}
        if part is None:
            # Si part es None, testing_dirs es una lista de directorios
            for test_dir in self.testing_dirs:
                wav_files = glob.glob(os.path.join(test_dir, '*.wav'))
                for wav_file in wav_files:
                    name = os.path.splitext(os.path.basename(wav_file))[0]
                    self.name_to_dir[name] = test_dir
        else:
            # Si es una parte específica, testing_dirs es un solo directorio
            for name in self.testing_names:
                self.name_to_dir[name] = self.testing_dirs
        
        # Cargar o generar etiquetas
        self.labels_list = None
        self.labels_dict = None
        
        if self.load_saved_labels:
            try:
                # Intentar cargar etiquetas guardadas
                self.labels_list, self.labels_dict = load_test_labels(
                    data_root=self.labels_dir,
                    part=part
                )
                # Verificar que el número de etiquetas coincida con el número de archivos
                if len(self.labels_list) != len(self.testing_names):
                    print(f"⚠ Advertencia: Número de etiquetas ({len(self.labels_list)}) "
                          f"no coincide con número de archivos ({len(self.testing_names)}). "
                          f"Regenerando etiquetas...")
                    self.labels_list = None
                    self.labels_dict = None
                else:
                    # Verificar orden de archivos (opcional, solo si está en metadata)
                    # Nota: El orden debe coincidir con testing_names para que labels_list[i] 
                    # corresponda a testing_names[i]
                    print(f"✓ {len(self.labels_list)} etiquetas cargadas correctamente")
            except FileNotFoundError:
                # Si no existen, generarlas y guardarlas
                if self.save_labels:
                    print("Archivos de etiquetas no encontrados. Generando y guardando...")
                    save_test_labels(
                        data_root=data_root,
                        testing_names=self.testing_names,
                        name_to_dir=self.name_to_dir,
                        class_indices=self.class_indices,
                        output_dir=self.labels_dir,
                        part=part
                    )
                    # Cargar las etiquetas recién guardadas
                    self.labels_list, self.labels_dict = load_test_labels(
                        data_root=self.labels_dir,
                        part=part
                    )
                else:
                    print("⚠ Archivos de etiquetas no encontrados y save_labels=False. "
                          "Las etiquetas se leerán desde .txt en cada acceso.")

    def __len__(self):
        """
        Retorna el número de archivos de prueba en el dataset.
        
        Nota: Esto es diferente a IrmasDataset.__len__() que retorna el número
        de muestras individuales. Aquí cada "muestra" es un archivo completo.
        
        Returns:
            int: Número de archivos de prueba
        """
        return len(self.testing_names)

    def get_labeled_audio(self, index):
        """
        Carga y preprocesa un archivo de audio completo con sus etiquetas.
        
        Pipeline de procesamiento:
        1. Carga el archivo de audio completo
        2. Usa el canal promediado (no hay opción de múltiples canales en test)
        3. Normaliza el audio
        4. Resamplea a 22050 Hz
        
        Args:
            index (int): Índice del archivo de prueba
        
        Returns:
            tuple: (wave, labels)
                - wave (torch.Tensor): Tensor 1D con todo el audio preprocesado
                - labels (list): Lista de índices de clases presentes en el audio (multi-label)
        """
        # Obtener el nombre del archivo (sin extensión)
        name = self.testing_names[index]
        
        # Obtener el directorio correspondiente
        part_dir = self.name_to_dir[name]
        
        # Construir la ruta completa al archivo .wav
        filename = get_test_file_name(self.data_root, name, part_dir)
        
        # Obtener las etiquetas
        if self.labels_list is not None:
            # Usar etiquetas cargadas desde archivos guardados
            labels = self.labels_list[index]
        else:
            # Leer las etiquetas desde el archivo .txt asociado (fallback)
            # Los archivos de prueba pueden tener múltiples instrumentos
            labels = get_test_labels(self.data_root, name, part_dir, self.class_indices)
        
        # Cargar el archivo de audio completo
        waves, sr = torchaudio.load(filename)
        
        # Usar el canal promediado (estrategia estándar para test)
        wave = averaged_channel(waves)
        
        # Normalizar
        wave = wave / wave.max()
        
        # Resamplear
        wave = resampler(wave)

        return wave, labels

    def get_labeled_spectograms(self, index):
        """
        Genera múltiples espectrogramas de un archivo usando ventanas deslizantes.
        
        Estrategia de ventanas deslizantes con 50% de overlap:
        - Ventana 0: [0:22000]
        - Ventana 1: [11000:33000]  (50% overlap)
        - Ventana 2: [22000:44000]   (50% overlap)
        - etc.
        
        Esto asegura que características importantes no se pierdan en los bordes
        de las ventanas y proporciona más contexto para la clasificación.
        
        Args:
            index (int): Índice del archivo de prueba
        
        Returns:
            tuple: (spectrograms, labels)
                - spectrograms (torch.Tensor): Stack de espectrogramas con forma
                  (num_windows, 1, n_mels, time_frames)
                - labels (list): Lista de índices de clases presentes (multi-label)
        
        Ejemplo:
            Si un archivo tiene 66000 frames y window_size=22000:
            - Se generan aproximadamente 5 ventanas (con overlap)
            - spectrograms.shape = (5, 1, 128, ~43)
        """
        # Obtener el audio completo preprocesado y sus etiquetas
        audio, labels = self.get_labeled_audio(index)
        
        # Lista para almacenar todos los espectrogramas del archivo
        spectograms = []
        
        # Inicializar índices para la ventana deslizante
        first_frame = 0
        last_frame = self.window_size
        
        # Generar ventanas mientras quepa al menos una ventana completa
        while last_frame < len(audio):
            # Extraer el clip de audio para esta ventana
            clip = audio[first_frame:last_frame]
            
            # Convertir a espectrograma Mel y luego a escala logarítmica (dB)
            spec = toDB(toSpectogram(clip))
            
            # Redimensionar para formato CNN: (1, n_mels, time_frames)
            spec = spec.reshape(1, spec.shape[0], spec.shape[1])
            
            # Agregar a la lista
            spectograms.append(spec)
            
            # Avanzar la ventana con 50% de overlap
            first_frame += self.window_size // 2  # Avanzar la mitad del tamaño de ventana
            last_frame += self.window_size // 2   # Avanzar la mitad del tamaño de ventana

        # Apilar todos los espectrogramas en un tensor
        # Resultado: (num_windows, 1, n_mels, time_frames)
        return torch.stack(spectograms), labels

    def __getitem__(self, index):
        """
        Método requerido por PyTorch Dataset. Retorna todos los espectrogramas de un archivo.
        
        A diferencia de IrmasDataset que retorna una muestra individual,
        este método retorna TODOS los espectrogramas de un archivo a la vez.
        Esto es útil para hacer predicciones sobre múltiples ventanas y luego
        agregar los resultados (ej: promedio o votación mayoritaria).
        
        Args:
            index (int): Índice del archivo de prueba
        
        Returns:
            tuple: (spectrograms, labels)
                - spectrograms (torch.Tensor): Stack de espectrogramas con forma
                  (num_windows, 1, n_mels, time_frames)
                - labels (list): Lista de índices de clases presentes (multi-label)
        
        Ejemplo de uso en evaluación:
            spectrograms, true_labels = testset[0]
            predictions = []
            for spec in spectrograms:
                pred = model(spec.unsqueeze(0))  # Agregar dimensión de batch
                predictions.append(pred)
            # Agregar predicciones (promedio, votación, etc.)
        """
        return self.get_labeled_spectograms(index)

