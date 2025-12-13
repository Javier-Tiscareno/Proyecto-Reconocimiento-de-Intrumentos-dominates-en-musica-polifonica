"""
Script para extraer embeddings del modelo Han16HalfClass preentrenado.

Este script:
1. Carga el modelo Han16HalfClass con pesos entrenados
2. Congela todos los parámetros
3. Procesa espectrogramas preprocesados (train y test)
4. Extrae embeddings en el punto especificado (después de Linear(256→256) + LeakyReLU)
5. Normaliza embeddings (L2 o estándar)
6. Almacena embeddings como dataset para Modelo B (KAN)
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import glob
from tqdm import tqdm

# Agregar ruta al módulo base_modelsIC
sys.path.insert(0, '/home/est_posgrado_estefany.moreno/MIR/NAS_project')
from base_modelsIC import get_model


class PreprocessedIRMASDataset(Dataset):
    """
    Dataset para cargar espectrogramas preprocesados desde archivos .npz (train/val).
    """
    def __init__(self, data_dir: str):
        """
        Args:
            data_dir: Directorio con archivos .npz
        """
        self.data_dir = data_dir
        self.files = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
        
        if len(self.files) == 0:
            raise ValueError(f"No se encontraron archivos .npz en {data_dir}")
        
        print(f"Cargados {len(self.files)} archivos desde {data_dir}")
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        spectrogram = torch.from_numpy(data['spectrogram']).float()
        label = int(data['label'])
        return spectrogram, label, self.files[idx]


class PreprocessedIRMASTestDataset(Dataset):
    """
    Dataset para cargar espectrogramas preprocesados del test set (multi-label).
    """
    def __init__(self, data_dir: str):
        """
        Args:
            data_dir: Directorio con archivos .npz del test set
        """
        self.data_dir = data_dir
        self.files = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
        
        if len(self.files) == 0:
            raise ValueError(f"No se encontraron archivos .npz en {data_dir}")
        
        print(f"Cargados {len(self.files)} archivos de test desde {data_dir}")
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        spectrograms = torch.from_numpy(data['spectrograms']).float()
        labels = data['labels']
        return spectrograms, labels, self.files[idx]


def extract_embedding(model, x, device):
    """
    Extrae el embedding del modelo en el punto especificado.
    
    El embedding se extrae después de Linear(256→256) + LeakyReLU(0.33),
    antes de Dropout(0.5) y Linear(256→11).
    
    Args:
        model: Modelo Han16HalfClass congelado
        x: Tensor de entrada (batch, 1, 128, 43)
        device: Dispositivo (cuda o cpu)
    
    Returns:
        Tensor de embeddings (batch, 256)
    """
    model.eval()
    x = x.to(device)
    
    with torch.no_grad():
        # Procesar hasta la capa Linear(256→256) + LeakyReLU
        # stack[0-23]: capas convolucionales hasta AdaptiveMaxPool2d + Flatten
        # stack[24]: Linear(256, 256)
        # stack[25]: LeakyReLU(0.33) <- Extraer aquí
        # stack[26]: Dropout(0.5) <- IGNORAR
        # stack[27]: Linear(256, 11) <- IGNORAR
        
        # Procesar todas las capas hasta LeakyReLU (índice 25)
        for i in range(26):  # 0-25 inclusive
            x = model.stack[i](x)
        
        # x ahora contiene el embedding de dimensión 256
        return x.cpu()


def normalize_embeddings(embeddings, method='kan', train_stats=None):
    """
    Normaliza embeddings para uso con KAN.
    
    KAN requiere inputs acotados en [-1, 1] porque los knots están en ese rango.
    Usa normalización estándar seguida de tanh para mapear a (-1, 1).
    
    Args:
        embeddings: Array numpy de embeddings (N, 256)
        method: 'kan' para normalización KAN (estándar + tanh), 'l2' para L2, 'standard' para solo estándar
        train_stats: Tupla (mean, std) de estadísticas de entrenamiento (para test). Si None, calcula de embeddings.
    
    Returns:
        Array numpy normalizado en rango aproximadamente [-1, 1]
    """
    if method == 'kan':
        # Normalización estándar: (x - mean) / std
        if train_stats is not None:
            mean, std = train_stats
        else:
            mean = np.mean(embeddings, axis=0)
            std = np.std(embeddings, axis=0)
            std = np.where(std == 0, 1, std)  # Evitar división por cero
        
        # Normalizar
        normalized = (embeddings - mean) / std
        
        # Aplicar tanh para mapear a (-1, 1)
        # Esto asegura que los valores estén acotados en el rango de los knots
        normalized = np.tanh(normalized)
        
        return normalized, (mean, std)
    elif method == 'l2':
        # Normalización L2: dividir por la norma L2 de cada vector
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)  # Evitar división por cero
        return embeddings / norms, None
    elif method == 'standard':
        # Normalización estándar: (x - mean) / std
        if train_stats is not None:
            mean, std = train_stats
        else:
            mean = np.mean(embeddings, axis=0)
            std = np.std(embeddings, axis=0)
            std = np.where(std == 0, 1, std)  # Evitar división por cero
        normalized = (embeddings - mean) / std
        return normalized, (mean, std)
    else:
        raise ValueError(f"Método de normalización '{method}' no reconocido. Use 'kan', 'l2' o 'standard'.")


def extract_embeddings_from_dataset(model, dataset, device, batch_size=32, normalize='kan', train_stats=None):
    """
    Extrae embeddings de un dataset completo.
    
    Args:
        model: Modelo Han16HalfClass congelado
        dataset: Dataset de espectrogramas
        device: Dispositivo (cuda o cpu)
        batch_size: Tamaño del batch
        normalize: Método de normalización ('kan', 'l2' o 'standard')
        train_stats: Tupla (mean, std) de estadísticas de entrenamiento (para val/test). Si None, calcula de embeddings.
    
    Returns:
        embeddings: Array numpy (N, 256) normalizado
        labels: Lista de etiquetas
        file_paths: Lista de rutas de archivos
        stats: Tupla (mean, std) de estadísticas usadas (None si method='l2')
    """
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    all_embeddings = []
    all_labels = []
    all_file_paths = []
    
    model.eval()
    
    for spectrograms, labels, file_paths in tqdm(dataloader, desc="Extrayendo embeddings"):
        # Extraer embeddings
        embeddings_batch = extract_embedding(model, spectrograms, device)
        
        all_embeddings.append(embeddings_batch.numpy())
        
        # Manejar labels (pueden ser tensores o listas)
        if isinstance(labels, torch.Tensor):
            all_labels.extend(labels.cpu().numpy().tolist())
        else:
            all_labels.extend(labels)
        
        # Manejar file_paths
        if isinstance(file_paths, (list, tuple)):
            all_file_paths.extend(file_paths)
        else:
            all_file_paths.extend([file_paths])
    
    # Concatenar todos los embeddings
    embeddings = np.vstack(all_embeddings)
    
    # Normalizar embeddings
    embeddings, stats = normalize_embeddings(embeddings, method=normalize, train_stats=train_stats)
    
    return embeddings, all_labels, all_file_paths, stats


def extract_test_embeddings(model, dataset, device, batch_size=1, normalize='kan', train_stats=None):
    """
    Extrae embeddings del test set (multi-label, múltiples ventanas por archivo).
    
    Args:
        model: Modelo Han16HalfClass congelado
        dataset: Dataset de test (multi-label)
        device: Dispositivo (cuda o cpu)
        batch_size: Tamaño del batch (usualmente 1 para test)
        normalize: Método de normalización ('kan', 'l2' o 'standard')
        train_stats: Tupla (mean, std) de estadísticas de entrenamiento (obligatorio para test si normalize='kan')
    
    Returns:
        embeddings: Array numpy (N, 256) donde N es el número total de ventanas, normalizado
        labels: Lista de listas de etiquetas (multi-label)
        file_paths: Lista de rutas de archivos
    """
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    all_embeddings = []
    all_labels = []
    all_file_paths = []
    
    model.eval()
    
    for spectrograms_list, labels_list, file_paths in tqdm(dataloader, desc="Extrayendo embeddings de test"):
        # spectrograms_list: lista de tensores (cada uno es un archivo con múltiples ventanas)
        # labels_list: lista de listas de índices (multi-label)
        # file_paths: lista de rutas
        
        for spectrograms, labels, file_path in zip(spectrograms_list, labels_list, file_paths):
            # spectrograms: (num_windows, 1, 128, 43)
            if len(spectrograms.shape) == 3:
                spectrograms = spectrograms.unsqueeze(0)
            
            # Extraer embeddings para todas las ventanas del archivo
            embeddings_file = extract_embedding(model, spectrograms, device)
            all_embeddings.append(embeddings_file.numpy())
            
            # Labels y file_path
            if isinstance(labels, (list, np.ndarray)):
                all_labels.append(labels.tolist() if isinstance(labels, np.ndarray) else labels)
            else:
                all_labels.append([labels])
            
            all_file_paths.append(file_path)
    
    # Concatenar todos los embeddings
    embeddings = np.vstack(all_embeddings)
    
    # Normalizar embeddings usando estadísticas de entrenamiento
    embeddings, _ = normalize_embeddings(embeddings, method=normalize, train_stats=train_stats)
    
    return embeddings, all_labels, all_file_paths


def save_embeddings(embeddings, labels, file_paths, output_path):
    """
    Guarda embeddings en formato .npz.
    
    Args:
        embeddings: Array numpy (N, 256)
        labels: Lista de etiquetas
        file_paths: Lista de rutas de archivos originales
        output_path: Ruta donde guardar el archivo .npz
    """
    np.savez(
        output_path,
        embeddings=embeddings,
        labels=np.array(labels, dtype=object),
        file_paths=np.array(file_paths, dtype=object)
    )
    print(f"Embeddings guardados en: {output_path}")
    print(f"  Forma de embeddings: {embeddings.shape}")
    print(f"  Número de muestras: {len(labels)}")


def main():
    parser = argparse.ArgumentParser(description='Extraer embeddings del modelo Han16HalfClass')
    parser.add_argument('--train_dir', type=str,
                       default='/home/est_posgrado_estefany.moreno/MIR/Codigos/IRMAS/IRMAS_data/preprocessed_spectrograms/train',
                       help='Directorio con datos de entrenamiento preprocesados')
    parser.add_argument('--test_dir', type=str,
                       default='/home/est_posgrado_estefany.moreno/MIR/Codigos/IRMAS/IRMAS_data/preprocessed_spectrograms/test',
                       help='Directorio con datos de test preprocesados')
    parser.add_argument('--weights_path', type=str,
                       default='/home/est_posgrado_estefany.moreno/MIR/NAS_project/results/han_models/han16halfclass_best.pt',
                       help='Ruta a los pesos entrenados del modelo')
    parser.add_argument('--output_dir', type=str,
                       default='/home/est_posgrado_estefany.moreno/MIR/Codigos/IRMAS/embeddings',
                       help='Directorio para guardar embeddings extraídos')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Tamaño del batch para procesamiento')
    parser.add_argument('--normalize', type=str, default='kan', choices=['kan', 'l2', 'standard'],
                       help='Método de normalización: kan (estándar+tanh para KAN), l2 o standard')
    parser.add_argument('--device', type=str, default='cuda:0',
                       help='Dispositivo (cuda:0, cpu, etc.)')
    parser.add_argument('--split_train', action='store_true',
                       help='Si se debe dividir train en train/val para embeddings')
    parser.add_argument('--val_split', type=float, default=0.2,
                       help='Proporción de datos para validación (si split_train=True)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Semilla para reproducibilidad')
    
    args = parser.parse_args()
    
    # Configurar dispositivo
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Usando dispositivo: {device}")
    
    # Crear directorio de salida
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Cargar modelo
    print("\n" + "="*80)
    print("CARGANDO MODELO")
    print("="*80)
    model = get_model('han16halfclass', num_classes=11, pretrained=False)
    model.load_state_dict(torch.load(args.weights_path, map_location=device))
    
    # Congelar todos los parámetros
    for param in model.parameters():
        param.requires_grad = False
    
    model = model.to(device)
    model.eval()
    
    print(f"Modelo cargado desde: {args.weights_path}")
    print(f"Parámetros congelados: {sum(1 for p in model.parameters() if not p.requires_grad)}/{sum(1 for p in model.parameters())}")
    
    # Procesar train set
    print("\n" + "="*80)
    print("PROCESANDO TRAIN SET")
    print("="*80)
    train_dataset = PreprocessedIRMASDataset(args.train_dir)
    
    if args.split_train:
        # Dividir train en train/val
        from torch.utils.data import random_split
        val_size = int(len(train_dataset) * args.val_split)
        train_size = len(train_dataset) - val_size
        train_subset, val_subset = random_split(
            train_dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(args.seed)
        )
        
        # Extraer embeddings de train
        print("\nExtrayendo embeddings de train...")
        train_embeddings, train_labels, train_paths, train_stats = extract_embeddings_from_dataset(
            model, train_subset, device, batch_size=args.batch_size, normalize=args.normalize
        )
        save_embeddings(
            train_embeddings, train_labels, train_paths,
            output_dir / 'train_embeddings.npz'
        )
        
        # Guardar estadísticas de entrenamiento para usar en val y test
        if train_stats is not None:
            stats_path = output_dir / 'train_stats.npz'
            np.savez(stats_path, mean=train_stats[0], std=train_stats[1])
            print(f"Estadísticas de entrenamiento guardadas en: {stats_path}")
        
        # Extraer embeddings de val usando estadísticas de train
        print("\nExtrayendo embeddings de val...")
        val_embeddings, val_labels, val_paths, _ = extract_embeddings_from_dataset(
            model, val_subset, device, batch_size=args.batch_size, normalize=args.normalize, train_stats=train_stats
        )
        save_embeddings(
            val_embeddings, val_labels, val_paths,
            output_dir / 'val_embeddings.npz'
        )
    else:
        # Extraer embeddings de todo el train
        train_embeddings, train_labels, train_paths, train_stats = extract_embeddings_from_dataset(
            model, train_dataset, device, batch_size=args.batch_size, normalize=args.normalize
        )
        save_embeddings(
            train_embeddings, train_labels, train_paths,
            output_dir / 'train_embeddings.npz'
        )
        
        # Guardar estadísticas de entrenamiento para usar en test
        if train_stats is not None:
            stats_path = output_dir / 'train_stats.npz'
            np.savez(stats_path, mean=train_stats[0], std=train_stats[1])
            print(f"Estadísticas de entrenamiento guardadas en: {stats_path}")
    
    # Procesar test set
    print("\n" + "="*80)
    print("PROCESANDO TEST SET")
    print("="*80)
    
    # Cargar estadísticas de entrenamiento si existen
    stats_path = output_dir / 'train_stats.npz'
    train_stats = None
    if stats_path.exists() and args.normalize in ['kan', 'standard']:
        stats_data = np.load(stats_path)
        train_stats = (stats_data['mean'], stats_data['std'])
        print(f"Estadísticas de entrenamiento cargadas desde: {stats_path}")
    elif args.normalize in ['kan', 'standard']:
        print("ADVERTENCIA: No se encontraron estadísticas de entrenamiento. Se calcularán del test (no recomendado).")
    
    test_dataset = PreprocessedIRMASTestDataset(args.test_dir)
    
    test_embeddings, test_labels, test_paths = extract_test_embeddings(
        model, test_dataset, device, batch_size=1, normalize=args.normalize, train_stats=train_stats
    )
    save_embeddings(
        test_embeddings, test_labels, test_paths,
        output_dir / 'test_embeddings.npz'
    )
    
    print("\n" + "="*80)
    print("EXTRACCION COMPLETADA")
    print("="*80)
    print(f"Embeddings guardados en: {output_dir}")
    print(f"Método de normalización: {args.normalize}")


if __name__ == '__main__':
    main()

