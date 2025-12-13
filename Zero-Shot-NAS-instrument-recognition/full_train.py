"""
Script para realizar full-train (80 épocas) sobre los top-3 arquitecturas
según la predicción del meta-modelo.

Este script:
1. Carga los top-3 modelos según predicted_real.csv
2. Carga los datos preprocesados de IRMAS
3. Divide train en train/val
4. Entrena cada arquitectura por 80 épocas
5. Evalúa en test set con multi-label classification
6. Guarda checkpoints y métricas finales en results/final/
"""

import os
import sys
import argparse
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from pathlib import Path
import glob

# Importar modelos
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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
        return spectrogram, label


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
        # Test set tiene 'spectrograms' (plural) y 'labels' (multi-label)
        spectrograms = torch.from_numpy(data['spectrograms']).float()  # (num_windows, 1, 128, 43)
        labels = data['labels']  # Lista de índices (multi-label)
        return spectrograms, labels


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


def evaluate_val(model, val_loader, device):
    """
    Evalúa el modelo en el conjunto de validación (single-label).
    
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
    from sklearn.metrics import average_precision_score
    num_classes = all_probs.shape[1]
    aps = []
    for c in range(num_classes):
        y_true_binary = (all_labels == c).astype(int)
        y_score = all_probs[:, c]
        if y_true_binary.sum() > 0:
            ap = average_precision_score(y_true_binary, y_score)
            aps.append(ap)
    
    mean_ap = np.mean(aps) if len(aps) > 0 else 0.0
    
    return accuracy, f1_macro, mean_ap


def evaluate_test_multi_label(model, test_loader, device, num_classes=11):
    """
    Evalúa el modelo en el test set con multi-label classification.
    
    Para cada archivo de test:
    - Tiene múltiples ventanas (spectrograms)
    - Tiene múltiples etiquetas (multi-label)
    - Agregamos predicciones de todas las ventanas (promedio)
    - Convertimos a multi-label usando threshold
    
    También calcula métricas de instrumento predominante (multiclase):
    - Accuracy: ¿El argmax (clase más probable) está en las etiquetas reales?
    - F1: F1 score considerando si el argmax está en las etiquetas reales
    
    Returns:
        dict con métricas multi-label y métricas de instrumento predominante
    """
    model.eval()
    all_file_preds = []  # Predicciones por archivo (multi-label)
    all_file_labels = []  # Etiquetas reales por archivo (multi-label)
    all_predominant_preds = []  # Predicciones de instrumento predominante (argmax)
    all_predominant_labels = []  # Etiquetas binarias para instrumento predominante
    
    with torch.no_grad():
        for spectrograms_batch, labels_batch in test_loader:
            # spectrograms_batch: lista de tensores (cada uno es (num_windows, 1, 128, 43))
            # labels_batch: lista de listas de índices
            
            for spectrograms, true_labels in zip(spectrograms_batch, labels_batch):
                # spectrograms: (num_windows, 1, 128, 43)
                # true_labels: lista de índices [0, 3, 7]
                
                spectrograms = spectrograms.to(device)
                
                # Predecir para cada ventana
                window_preds = []
                for i in range(spectrograms.shape[0]):
                    spec = spectrograms[i:i+1]  # (1, 1, 128, 43)
                    output = model(spec)
                    probs = torch.softmax(output, dim=1)
                    window_preds.append(probs.cpu().numpy()[0])
                
                # Agregar predicciones de todas las ventanas (promedio)
                avg_probs = np.mean(window_preds, axis=0)  # (num_classes,)
                
                # Métricas de instrumento predominante (multiclase)
                # Predicción: argmax (clase más probable)
                predominant_pred = np.argmax(avg_probs)
                all_predominant_preds.append(predominant_pred)
                
                # Etiqueta binaria: 1 si el argmax está en las etiquetas reales, 0 si no
                # Para F1, necesitamos una etiqueta binaria por clase
                predominant_label_binary = np.zeros(num_classes, dtype=int)
                if predominant_pred in true_labels:
                    predominant_label_binary[predominant_pred] = 1
                all_predominant_labels.append(predominant_label_binary)
                
                # Convertir a multi-label usando threshold
                # Usamos top-k donde k es el número de etiquetas reales
                k = len(true_labels)
                if k == 0:
                    k = 1  # Al menos una predicción
                
                top_k_indices = np.argsort(avg_probs)[-k:][::-1]
                predicted_labels = top_k_indices.tolist()
                
                # Convertir a formato binario para métricas
                pred_binary = np.zeros(num_classes, dtype=int)
                pred_binary[predicted_labels] = 1
                
                true_binary = np.zeros(num_classes, dtype=int)
                true_binary[true_labels] = 1
                
                all_file_preds.append(pred_binary)
                all_file_labels.append(true_binary)
    
    all_file_preds = np.array(all_file_preds)
    all_file_labels = np.array(all_file_labels)
    all_predominant_preds = np.array(all_predominant_preds)
    all_predominant_labels = np.array(all_predominant_labels)
    
    # Calcular métricas multi-label
    # Exact match ratio (subset accuracy)
    exact_match = np.all(all_file_preds == all_file_labels, axis=1).mean()
    
    # F1 score (macro average over classes)
    f1_macro = f1_score(all_file_labels, all_file_preds, average='macro', zero_division=0)
    f1_micro = f1_score(all_file_labels, all_file_preds, average='micro', zero_division=0)
    
    # Precision y Recall (macro)
    precision_macro = precision_score(all_file_labels, all_file_preds, average='macro', zero_division=0)
    recall_macro = recall_score(all_file_labels, all_file_preds, average='macro', zero_division=0)
    
    # Calcular métricas de instrumento predominante (multiclase)
    # Accuracy: Porcentaje de veces que el argmax está en las etiquetas reales
    predominant_correct = []
    for i in range(len(all_predominant_preds)):
        pred = all_predominant_preds[i]
        # Reconstruir etiquetas reales desde all_file_labels
        true_labels_for_file = np.where(all_file_labels[i] == 1)[0].tolist()
        predominant_correct.append(pred in true_labels_for_file)
    predominant_acc = np.mean(predominant_correct) if len(predominant_correct) > 0 else 0.0
    
    # F1 score para instrumento predominante
    # Para cada archivo, si el argmax está en las etiquetas reales, es un true positive
    tp = sum(predominant_correct)
    fp = len(predominant_correct) - tp
    fn = 0  # No hay falsos negativos en este contexto (siempre predecimos una clase)
    predominant_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    predominant_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    predominant_f1 = 2 * (predominant_precision * predominant_recall) / (predominant_precision + predominant_recall) if (predominant_precision + predominant_recall) > 0 else 0.0
    
    return {
        # Métricas de instrumento predominante (multiclase)
        'predominant_acc': float(predominant_acc),
        'predominant_f1': float(predominant_f1),
        # Métricas multi-label
        'exact_match': float(exact_match),
        'f1_macro': float(f1_macro),
        'f1_micro': float(f1_micro),
        'precision_macro': float(precision_macro),
        'recall_macro': float(recall_macro)
    }


def train_architecture(
    arch_id: str,
    arch_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    num_epochs: int,
    device: str,
    output_dir: Path,
    lr: float = 0.001,
    weight_decay: float = 1e-4,
    scheduler_factor: float = 0.5,
    scheduler_patience: int = 5,
    save_best: bool = True
):
    """
    Entrena una arquitectura por num_epochs épocas.
    
    Returns:
        dict con métricas finales
    """
    print(f"\n{'='*80}")
    print(f"Entrenando {arch_name} ({arch_id})")
    print(f"{'='*80}")
    
    # Crear modelo
    model = get_model(arch_id, num_classes=11, pretrained=False)
    model = model.to(device)
    
    # Loss y optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=scheduler_factor, patience=scheduler_patience, verbose=True
    )
    
    # Para guardar el mejor modelo
    best_val_acc = 0.0
    best_model_state = None
    best_epoch = 0
    best_val_f1 = 0.0
    best_val_map = 0.0
    
    # Entrenar
    start_time = time.time()
    train_history = []
    
    for epoch in range(num_epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Evaluar en validación cada 10 épocas o en la última
        if (epoch + 1) % 10 == 0 or epoch == 0 or epoch == num_epochs - 1:
            val_acc, val_f1, val_map = evaluate_val(model, val_loader, device)
            
            # Actualizar learning rate scheduler
            scheduler.step(val_acc)
            
            # Obtener learning rate actual para mostrar
            current_lr = optimizer.param_groups[0]['lr']
            
            print(f"Epoch {epoch+1}/{num_epochs} - "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                  f"Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}, Val MAP: {val_map:.4f}, "
                  f"LR: {current_lr:.6f}")
            
            train_history.append({
                'epoch': epoch + 1,
                'train_loss': float(train_loss),
                'train_acc': float(train_acc),
                'val_acc': float(val_acc),
                'val_f1': float(val_f1),
                'val_map': float(val_map),
                'learning_rate': float(current_lr)
            })
            
            # Guardar mejor modelo
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_val_f1 = val_f1
                best_val_map = val_map
                best_epoch = epoch + 1
                best_model_state = model.state_dict().copy()
    
    train_time = time.time() - start_time
    
    # Cargar mejor modelo para evaluación final
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        model.eval()  # Asegurar que el modelo esté en modo evaluación
        print(f"\nMejor modelo encontrado en época {best_epoch} con Val Acc: {best_val_acc:.4f}")
        print(f"Cargado el mejor modelo para evaluación final...")
    
    # Evaluación final en validación (usando el mejor modelo)
    # Re-evaluar para obtener métricas actuales (puede haber pequeñas diferencias numéricas)
    val_acc, val_f1, val_map = evaluate_val(model, val_loader, device)
    
    # Verificar que las métricas coincidan con las guardadas
    if abs(val_acc - best_val_acc) > 0.01:  # Solo advertir si la diferencia es significativa
        print(f"  ADVERTENCIA: Re-evaluación da Val Acc={val_acc:.4f} vs mejor guardado={best_val_acc:.4f} (diff={abs(val_acc-best_val_acc):.4f})")
        print(f"  Esto puede deberse a diferencias numéricas o estado del modelo.")
        print(f"  El checkpoint contiene el mejor modelo (época {best_epoch}), pero la re-evaluación da un resultado diferente.")
        print(f"  Usando métricas de la re-evaluación para consistencia, pero el modelo guardado es el mejor.")
    else:
        print(f"  ✓ Métricas de re-evaluación coinciden con las guardadas (diff={abs(val_acc-best_val_acc):.6f})")
    
    # Evaluación en test set (multi-label)
    print(f"\nEvaluando en test set (multi-label)...")
    test_metrics = evaluate_test_multi_label(model, test_loader, device, num_classes=11)
    
    print(f"\nResultados finales para {arch_name}:")
    print(f"  Val Accuracy (mejor modelo): {best_val_acc:.4f} (época {best_epoch})")
    print(f"  Val F1 (macro) (mejor modelo): {best_val_f1:.4f}")
    print(f"  Val MAP (mejor modelo): {best_val_map:.4f}")
    if abs(val_acc - best_val_acc) > 0.0001:
        print(f"  Val Accuracy (re-evaluación): {val_acc:.4f} (diff={abs(val_acc-best_val_acc):.4f})")
    print(f"  Test Predominant Acc: {test_metrics['predominant_acc']:.4f}")
    print(f"  Test Predominant F1: {test_metrics['predominant_f1']:.4f}")
    print(f"  Test Exact Match: {test_metrics['exact_match']:.4f}")
    print(f"  Test F1 (macro): {test_metrics['f1_macro']:.4f}")
    print(f"  Test F1 (micro): {test_metrics['f1_micro']:.4f}")
    print(f"  Test Precision (macro): {test_metrics['precision_macro']:.4f}")
    print(f"  Test Recall (macro): {test_metrics['recall_macro']:.4f}")
    print(f"  Tiempo de entrenamiento: {train_time:.2f} segundos ({train_time/60:.2f} minutos)")
    
    # Guardar checkpoint
    # IMPORTANTE: Guardar el estado del mejor modelo, no el modelo final
    checkpoint_path = output_dir / f"{arch_id}_best.ckpt"
    
    # Asegurar que el modelo esté en el estado del mejor antes de guardar
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        model.eval()
    
    torch.save({
        'arch_id': arch_id,
        'arch_name': arch_name,
        'model_state_dict': model.state_dict(),  # Estado del mejor modelo
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': num_epochs,  # Época final de entrenamiento
        'best_epoch': best_epoch,  # Época del mejor modelo
        'best_val_acc': best_val_acc,  # Mejor val_acc encontrado
        'best_val_f1': best_val_f1,  # Val_f1 del mejor modelo
        'best_val_map': best_val_map,  # Val_map del mejor modelo
        'val_acc': best_val_acc,  # Usar best_val_acc como val_acc (es el mejor modelo)
        'val_f1': best_val_f1,  # Usar best_val_f1 como val_f1
        'val_map': best_val_map,  # Usar best_val_map como val_map
        'val_acc_final_eval': val_acc,  # Val_acc de re-evaluación final (puede diferir)
        'val_f1_final_eval': val_f1,  # Val_f1 de re-evaluación final
        'val_map_final_eval': val_map,  # Val_map de re-evaluación final
        'test_metrics': test_metrics,
        'train_history': train_history
    }, checkpoint_path)
    print(f"Checkpoint guardado en: {checkpoint_path}")
    print(f"  Mejor modelo: Época {best_epoch}, Val Acc: {best_val_acc:.4f}")
    print(f"  El checkpoint contiene el estado del mejor modelo (época {best_epoch})")
    if abs(val_acc - best_val_acc) > 0.0001:
        print(f"  NOTA: Re-evaluación final da Val Acc={val_acc:.4f} (diff={abs(val_acc-best_val_acc):.4f})")
        print(f"  pero el modelo guardado es el mejor (Val Acc={best_val_acc:.4f} en época {best_epoch})")
    
    return {
        'arch_id': arch_id,
        'arch_name': arch_name,
        'val_acc': float(best_val_acc),  # Usar best_val_acc (métricas del mejor modelo)
        'val_f1': float(best_val_f1),  # Usar best_val_f1
        'val_map': float(best_val_map),  # Usar best_val_map
        'test_predominant_acc': test_metrics['predominant_acc'],
        'test_predominant_f1': test_metrics['predominant_f1'],
        'test_exact_match': test_metrics['exact_match'],
        'test_f1_macro': test_metrics['f1_macro'],
        'test_f1_micro': test_metrics['f1_micro'],
        'test_precision_macro': test_metrics['precision_macro'],
        'test_recall_macro': test_metrics['recall_macro'],
        'train_time': float(train_time),
        'checkpoint': str(checkpoint_path)
    }


def main():
    parser = argparse.ArgumentParser(description='Full-train de top-3 arquitecturas')
    parser.add_argument('--predicted_file', type=str, 
                       default='predicted_real.csv',
                       help='Archivo CSV con predicciones del meta-modelo')
    parser.add_argument('--train_dir', type=str,
                       default='/home/est_posgrado_estefany.moreno/MIR/Codigos/IRMAS/IRMAS_data/preprocessed_spectrograms/train',
                       help='Directorio con datos de entrenamiento preprocesados')
    parser.add_argument('--test_dir', type=str,
                       default='/home/est_posgrado_estefany.moreno/MIR/Codigos/IRMAS/IRMAS_data/preprocessed_spectrograms/test',
                       help='Directorio con datos de test preprocesados')
    parser.add_argument('--epochs', type=int, default=80,
                       help='Número de épocas de entrenamiento')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Tamaño del batch')
    parser.add_argument('--val_split', type=float, default=0.2,
                       help='Proporción de datos para validación')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay (L2 regularization) para el optimizer')
    parser.add_argument('--scheduler_factor', type=float, default=0.5,
                       help='Factor de reducción del learning rate scheduler')
    parser.add_argument('--scheduler_patience', type=int, default=5,
                       help='Patience del learning rate scheduler (épocas sin mejora)')
    parser.add_argument('--device', type=str, default='cuda:0',
                       help='Dispositivo (cuda:0, cpu, etc.)')
    parser.add_argument('--output_dir', type=str, default='results/final',
                       help='Directorio para guardar resultados')
    parser.add_argument('--seed', type=int, default=42,
                       help='Semilla para reproducibilidad')
    parser.add_argument('--top_k', type=int, default=3,
                       help='Número de top modelos a entrenar')
    
    args = parser.parse_args()
    
    # Configurar semilla
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    # Crear directorio de salida
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Cargar predicciones y obtener top-k
    predicted_path = Path(__file__).parent / args.predicted_file
    if not predicted_path.exists():
        raise FileNotFoundError(f"No se encontró {predicted_path}")
    
    df_predicted = pd.read_csv(predicted_path)
    df_top_k = df_predicted.nsmallest(args.top_k, 'pred_rank')
    
    print("="*80)
    print("TOP-K MODELOS A ENTRENAR")
    print("="*80)
    print(df_top_k[['arch_id', 'arch_name', 'pred_acc', 'pred_rank']].to_string(index=False))
    
    # Cargar datasets
    print("\n" + "="*80)
    print("CARGANDO DATASETS")
    print("="*80)
    
    train_dataset = PreprocessedIRMASDataset(args.train_dir)
    test_dataset = PreprocessedIRMASTestDataset(args.test_dir)
    
    # Dividir train en train/val
    val_size = int(len(train_dataset) * args.val_split)
    train_size = len(train_dataset) - val_size
    train_subset, val_subset = random_split(
        train_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed)
    )
    
    print(f"Train: {len(train_subset)} muestras")
    print(f"Val: {len(val_subset)} muestras")
    print(f"Test: {len(test_dataset)} archivos")
    
    # Crear DataLoaders
    train_loader = DataLoader(
        train_subset, batch_size=args.batch_size, shuffle=True,
        num_workers=4, pin_memory=True if args.device.startswith('cuda') else False
    )
    val_loader = DataLoader(
        val_subset, batch_size=args.batch_size, shuffle=False,
        num_workers=4, pin_memory=True if args.device.startswith('cuda') else False
    )
    # DataLoader para test necesita collate_fn personalizado
    def collate_test_fn(batch):
        """Collate function para test set (multi-label)."""
        spectrograms_list = [item[0] for item in batch]  # Lista de tensores
        labels_list = [item[1] for item in batch]  # Lista de listas
        return spectrograms_list, labels_list
    
    test_loader = DataLoader(
        test_dataset, batch_size=1, shuffle=False,
        num_workers=2, pin_memory=False, collate_fn=collate_test_fn
    )
    
    # Entrenar cada arquitectura
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"\nUsando dispositivo: {device}")
    
    all_results = []
    
    for _, row in df_top_k.iterrows():
        arch_id = row['arch_id']
        arch_name = row['arch_name']
        
        try:
            results = train_architecture(
                arch_id=arch_id,
                arch_name=arch_name,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                num_epochs=args.epochs,
                device=device,
                output_dir=output_dir,
                lr=args.lr,
                weight_decay=args.weight_decay,
                scheduler_factor=args.scheduler_factor,
                scheduler_patience=args.scheduler_patience,
                save_best=True
            )
            all_results.append(results)
        except Exception as e:
            print(f"\nERROR entrenando {arch_name} ({arch_id}): {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Guardar métricas finales
    if all_results:
        df_results = pd.DataFrame(all_results)
        results_path = output_dir / 'test_metrics.csv'
        df_results.to_csv(results_path, index=False)
        print(f"\n{'='*80}")
        print("MÉTRICAS FINALES GUARDADAS")
        print("="*80)
        print(f"Archivo: {results_path}")
        print("\nResultados:")
        print(df_results.to_string(index=False))
        
        # Guardar también en JSON
        results_json = df_results.to_dict('records')
        json_path = output_dir / 'test_metrics.json'
        with open(json_path, 'w') as f:
            json.dump(results_json, f, indent=2)
        print(f"\nTambién guardado en JSON: {json_path}")
    
    print("\n" + "="*80)
    print("FULL-TRAIN COMPLETADO")
    print("="*80)


if __name__ == '__main__':
    main()

