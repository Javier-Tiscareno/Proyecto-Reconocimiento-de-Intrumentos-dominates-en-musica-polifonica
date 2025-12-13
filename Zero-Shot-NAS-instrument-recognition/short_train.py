"""
Script para realizar short-train (10 épocas) sobre las 5 arquitecturas reales.

Este script:
1. Carga los datos preprocesados de IRMAS
2. Divide en train/val
3. Entrena cada arquitectura por 10 épocas
4. Evalúa en validación (val_acc, val_f1, val_map)
5. Guarda resultados en short_results.csv
"""

import os
import sys
import argparse
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import accuracy_score, f1_score, average_precision_score
from pathlib import Path
import glob

# Importar modelos
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base_modelsIC import get_model


class PreprocessedIRMASDataset(Dataset):
    """
    Dataset para cargar espectrogramas preprocesados desde archivos .npz.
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
        return spectrogram, label


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Entrena el modelo por una época."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for spectrograms, labels in train_loader:
        spectrograms = spectrograms.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(spectrograms)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Estadísticas
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = correct / total
    
    return epoch_loss, epoch_acc


def evaluate(model, val_loader, device):
    """
    Evalúa el modelo en el conjunto de validación.
    
    Returns:
        accuracy, f1_macro, mean_average_precision
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for spectrograms, labels in val_loader:
            spectrograms = spectrograms.to(device)
            labels = labels.to(device)
            
            outputs = model(spectrograms)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Calcular métricas
    accuracy = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    
    # Mean Average Precision (MAP)
    # Para multi-class, calculamos AP por clase y promediamos
    num_classes = all_probs.shape[1]
    aps = []
    for c in range(num_classes):
        y_true_binary = (all_labels == c).astype(int)
        y_score = all_probs[:, c]
        if y_true_binary.sum() > 0:  # Solo si hay ejemplos de esta clase
            ap = average_precision_score(y_true_binary, y_score)
            aps.append(ap)
    
    mean_ap = np.mean(aps) if len(aps) > 0 else 0.0
    
    return accuracy, f1_macro, mean_ap


def train_architecture(
    arch_id: str,
    arch_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int,
    device: str,
    lr: float = 0.001
):
    """
    Entrena una arquitectura por num_epochs épocas.
    
    Returns:
        dict con val_acc, val_f1, val_map, train_time
    """
    print(f"\n{'='*80}")
    print(f"Entrenando {arch_name} ({arch_id})")
    print(f"{'='*80}")
    
    # Crear modelo
    model = get_model(arch_id, num_classes=11, pretrained=False)
    model = model.to(device)
    
    # Loss y optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Entrenar
    start_time = time.time()
    
    for epoch in range(num_epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            val_acc, val_f1, val_map = evaluate(model, val_loader, device)
            print(f"Epoch {epoch+1}/{num_epochs} - "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                  f"Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}, Val MAP: {val_map:.4f}")
    
    train_time = time.time() - start_time
    
    # Evaluación final
    val_acc, val_f1, val_map = evaluate(model, val_loader, device)
    
    print(f"\nResultados finales para {arch_name}:")
    print(f"  Val Accuracy: {val_acc:.4f}")
    print(f"  Val F1 (macro): {val_f1:.4f}")
    print(f"  Val MAP: {val_map:.4f}")
    print(f"  Tiempo de entrenamiento: {train_time:.2f} segundos")
    
    return {
        'arch_id': arch_id,
        'arch_name': arch_name,
        'val_acc': val_acc,
        'val_f1': val_f1,
        'val_map': val_map,
        'train_time': train_time
    }


def main():
    parser = argparse.ArgumentParser(
        description="Short-train (10 épocas) sobre las 5 arquitecturas reales"
    )
    
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/home/est_posgrado_estefany.moreno/MIR/Codigos/IRMAS/IRMAS_data/preprocessed_spectrograms/train",
        help="Directorio con espectrogramas preprocesados (.npz)"
    )
    
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Número de épocas de entrenamiento"
    )
    
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Tamaño del batch"
    )
    
    parser.add_argument(
        "--val_split",
        type=float,
        default=0.2,
        help="Proporción de datos para validación"
    )
    
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="Learning rate"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Dispositivo (cuda:0, cuda:1, cpu)"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="/home/est_posgrado_estefany.moreno/MIR/NAS_project/short_results.csv",
        help="Archivo CSV de salida con resultados"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla para reproducibilidad"
    )
    
    args = parser.parse_args()
    
    # Configurar semilla
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Verificar dispositivo
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        print(f"Advertencia: CUDA no disponible, usando CPU")
        args.device = "cpu"
    
    device = torch.device(args.device)
    print(f"Usando dispositivo: {device}")
    
    # Cargar dataset
    print("\n" + "="*80)
    print("Cargando dataset...")
    print("="*80)
    dataset = PreprocessedIRMASDataset(args.data_dir)
    
    # Dividir en train/val
    val_size = int(len(dataset) * args.val_split)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed)
    )
    
    print(f"Train: {len(train_dataset)} muestras")
    print(f"Val: {len(val_dataset)} muestras")
    
    # Crear DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    # Arquitecturas a entrenar
    architectures = [
        ('han16', 'Han16'),
        ('han16halfclass', 'Han16HalfClass'),
        ('resnet18', 'ResNet18'),
        ('resnet10', 'ResNet10'),
        ('cnn_small', 'CNN-small'),
        ('vit_tiny', 'ViT-tiny')
    ]
    
    # Entrenar cada arquitectura
    results = []
    
    for arch_id, arch_name in architectures:
        try:
            result = train_architecture(
                arch_id=arch_id,
                arch_name=arch_name,
                train_loader=train_loader,
                val_loader=val_loader,
                num_epochs=args.epochs,
                device=device,
                lr=args.lr
            )
            results.append(result)
        except Exception as e:
            print(f"\nERROR entrenando {arch_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Guardar resultados
    print("\n" + "="*80)
    print("Guardando resultados...")
    print("="*80)
    
    df_results = pd.DataFrame(results)
    df_results.to_csv(args.output, index=False)
    
    print(f"\nResultados guardados en: {args.output}")
    print("\nResumen de resultados:")
    print("="*80)
    print(df_results[['arch_id', 'arch_name', 'val_acc', 'val_f1', 'val_map', 'train_time']].to_string(index=False))
    print("="*80)
    
    # Ranking por val_acc
    df_results_sorted = df_results.sort_values('val_acc', ascending=False)
    print("\nRanking por val_acc:")
    for i, row in enumerate(df_results_sorted.itertuples(), 1):
        print(f"  {i}. {row.arch_name}: {row.val_acc:.4f}")


if __name__ == "__main__":
    main()

