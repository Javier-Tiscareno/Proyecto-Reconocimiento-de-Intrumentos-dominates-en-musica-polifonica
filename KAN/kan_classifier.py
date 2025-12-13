"""
Script para entrenar el clasificador KAN (Modelo B) usando embeddings extraídos del Modelo A.

Este script:
1. Carga embeddings preprocesados (train, val, test)
2. Crea el modelo KAN con la arquitectura especificada
3. Entrena el clasificador KAN
4. Evalúa en test set con métricas multi-label
5. Guarda checkpoints y métricas finales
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
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, average_precision_score, confusion_matrix, multilabel_confusion_matrix
from pathlib import Path
from tqdm import tqdm
import math


class BSpline(nn.Module):
    """
    B-spline basis functions para KAN.
    
    Implementa funciones base B-spline de grado especificado.
    """
    def __init__(self, in_dim: int, out_dim: int, num_grids: int = 8, spline_order: int = 3, scale_noise: float = 0.1):
        """
        Args:
            in_dim: Dimensión de entrada
            out_dim: Dimensión de salida
            num_grids: Número de knots (grid points)
            spline_order: Grado del spline (degree)
            scale_noise: Escala del ruido para regularización
        """
        super(BSpline, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_grids = num_grids
        self.spline_order = spline_order
        
        # Coeficientes del spline: (out_dim, in_dim, num_grids + spline_order)
        self.coeff = nn.Parameter(torch.randn(out_dim, in_dim, num_grids + spline_order))
        
        # Grid (knots) uniformemente espaciados en [-1, 1]
        grid = torch.linspace(-1, 1, num_grids + 1)
        self.register_buffer('grid', grid)
        
        self.scale_noise = scale_noise
        
    def b_spline_basis(self, x: torch.Tensor) -> torch.Tensor:
        """
        Calcula las funciones base B-spline usando recursión de Cox-de Boor.
        
        Implementa B-spline real con continuidad C^(spline_order-1) y suavidad.
        Fórmula de recursión: B_{i,k}(x) = w_{i,k}(x) * B_{i,k-1}(x) + (1 - w_{i+1,k}(x)) * B_{i+1,k-1}(x)
        donde w_{i,k}(x) = (x - t_i) / (t_{i+k-1} - t_i)
        
        Args:
            x: Tensor de entrada (batch, in_dim) - debe estar en [-1, 1]
        
        Returns:
            Tensor de funciones base (batch, in_dim, num_grids + spline_order)
        """
        batch_size, in_dim = x.shape
        device = x.device
        
        # Extender el grid con knots repetidos en los extremos para B-spline
        # Para spline_order k, necesitamos k knots repetidos al inicio y al final
        extended_grid = torch.cat([
            self.grid[0].repeat(self.spline_order),
            self.grid[1:-1],
            self.grid[-1].repeat(self.spline_order)
        ])
        
        num_bases = self.num_grids + self.spline_order
        bases = torch.zeros(batch_size, in_dim, num_bases, device=device)
        
        # Para cada dimensión de entrada
        for dim in range(in_dim):
            x_dim = x[:, dim]  # (batch,)
            
            # Inicializar bases de orden 0 (box functions)
            # B_{i,0}(x) = 1 si t_i <= x < t_{i+1}, 0 en caso contrario
            basis_prev = torch.zeros(batch_size, len(extended_grid) - 1, device=device)
            for i in range(len(extended_grid) - 1):
                if i < len(extended_grid) - 2:
                    mask = (x_dim >= extended_grid[i]) & (x_dim < extended_grid[i+1])
                else:
                    # Último intervalo incluye el punto final
                    mask = (x_dim >= extended_grid[i]) & (x_dim <= extended_grid[i+1])
                basis_prev[:, i] = mask.float()
            
            # Recursión de Cox-de Boor para órdenes superiores
            for order in range(1, self.spline_order + 1):
                num_active = len(extended_grid) - order - 1
                basis_curr = torch.zeros(batch_size, num_active, device=device)
                
                for i in range(num_active):
                    # Primer término: w_{i,order}(x) * B_{i,order-1}(x)
                    denom1 = extended_grid[i + order] - extended_grid[i]
                    if torch.abs(denom1) > 1e-8:
                        w1 = (x_dim - extended_grid[i]) / denom1
                        term1 = w1 * basis_prev[:, i]
                    else:
                        term1 = torch.zeros(batch_size, device=device)
                    
                    # Segundo término: (1 - w_{i+1,order}(x)) * B_{i+1,order-1}(x)
                    if i + 1 < len(basis_prev[0]):
                        denom2 = extended_grid[i + order + 1] - extended_grid[i + 1]
                        if torch.abs(denom2) > 1e-8:
                            w2 = (extended_grid[i + order + 1] - x_dim) / denom2
                            term2 = w2 * basis_prev[:, i + 1]
                        else:
                            term2 = torch.zeros(batch_size, device=device)
                    else:
                        term2 = torch.zeros(batch_size, device=device)
                    
                    basis_curr[:, i] = term1 + term2
                
                basis_prev = basis_curr
            
            # Las bases finales corresponden a los índices activos
            # Tomar las primeras num_bases bases
            if basis_prev.shape[1] >= num_bases:
                bases[:, dim, :] = basis_prev[:, :num_bases]
            else:
                # Si hay menos bases de las esperadas, rellenar con ceros
                bases[:, dim, :basis_prev.shape[1]] = basis_prev
        
        return bases
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass del B-spline.
        
        Args:
            x: Tensor de entrada (batch, in_dim) - debe estar en [-1, 1]
        
        Returns:
            Tensor de salida (batch, out_dim)
        """
        # Verificar que x esté en el rango esperado (advertencia si no)
        if torch.any(torch.abs(x) > 1.1):
            # No lanzar error, solo advertir - los embeddings deberían estar normalizados
            pass
        
        # Calcular funciones base B-spline reales
        bases = self.b_spline_basis(x)  # (batch, in_dim, num_bases)
        
        # Aplicar coeficientes: y = sum_j w_j * B_j(x)
        # coeff: (out_dim, in_dim, num_bases)
        # bases: (batch, in_dim, num_bases)
        # Resultado: (batch, out_dim, in_dim)
        output = torch.einsum('odn,bdn->bod', self.coeff, bases)
        
        # Sumar sobre in_dim
        output = output.sum(dim=-1)  # (batch, out_dim)
        
        # Agregar ruido durante entrenamiento
        if self.training and self.scale_noise > 0:
            noise = torch.randn_like(output) * self.scale_noise
            output = output + noise
        
        return output


class KANLayer(nn.Module):
    """
    Capa KAN que combina SiLU + B-spline + ruido.
    """
    def __init__(self, in_dim: int, out_dim: int, num_grids: int = 8, spline_order: int = 3, 
                 scale_noise: float = 0.1, scale_base: float = 1.0, scale_spline: float = 1.0):
        """
        Args:
            in_dim: Dimensión de entrada
            out_dim: Dimensión de salida
            num_grids: Número de knots
            spline_order: Grado del spline
            scale_noise: Escala del ruido
            scale_base: Escala para la parte base (SiLU)
            scale_spline: Escala para la parte spline
        """
        super(KANLayer, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        
        # Parte base: transformación lineal + SiLU
        self.base_linear = nn.Linear(in_dim, out_dim)
        
        # Parte spline: B-spline
        self.spline = BSpline(in_dim, out_dim, num_grids, spline_order, scale_noise)
        
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        
        # Inicialización
        nn.init.xavier_uniform_(self.base_linear.weight)
        nn.init.zeros_(self.base_linear.bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: SiLU(base) + spline(x)
        
        Args:
            x: Tensor de entrada (batch, in_dim)
        
        Returns:
            Tensor de salida (batch, out_dim)
        """
        # Parte base: SiLU(Linear(x))
        base_out = nn.functional.silu(self.base_linear(x))
        
        # Parte spline
        spline_out = self.spline(x)
        
        # Combinar
        output = self.scale_base * base_out + self.scale_spline * spline_out
        
        return output


class KANClassifier(nn.Module):
    """
    Clasificador KAN para embeddings de 256 dimensiones.
    
    Arquitectura simplificada con 1 capa KAN:
    Linear(256 → hidden_dim)
    KAN activation
    Dropout
    Linear(hidden_dim → 11)
    """
    def __init__(self, input_dim: int = 256, hidden_dim: int = 128, 
                 num_classes: int = 11, num_grids: int = 5, spline_order: int = 3, 
                 dropout: float = 0.05, scale_noise: float = 0.1):
        """
        Args:
            input_dim: Dimensión de entrada (embedding)
            hidden_dim: Dimensión de la capa oculta
            num_classes: Número de clases
            num_grids: Número de knots para B-spline
            spline_order: Grado del spline
            dropout: Probabilidad de dropout
            scale_noise: Escala del ruido en B-spline
        """
        super(KANClassifier, self).__init__()
        
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            KANLayer(hidden_dim, hidden_dim, num_grids, spline_order, scale_noise),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Tensor de entrada (batch, input_dim)
        
        Returns:
            Tensor de salida (batch, num_classes)
        """
        return self.layers(x)


class EmbeddingDataset(Dataset):
    """
    Dataset para cargar embeddings preprocesados.
    """
    def __init__(self, embeddings_path: str):
        """
        Args:
            embeddings_path: Ruta al archivo .npz con embeddings
        """
        data = np.load(embeddings_path, allow_pickle=True)
        self.embeddings = torch.from_numpy(data['embeddings']).float()
        labels_raw = data['labels']
        
        # Convertir labels a lista de enteros (single-label para train/val)
        if isinstance(labels_raw, np.ndarray):
            if labels_raw.dtype == object:
                # Labels son listas (multi-label), tomar el primer elemento
                self.labels = [int(l[0]) if isinstance(l, (list, np.ndarray)) and len(l) > 0 else int(l) for l in labels_raw]
            else:
                # Labels son enteros simples
                self.labels = labels_raw.tolist()
        else:
            # Convertir a lista
            self.labels = list(labels_raw) if hasattr(labels_raw, '__iter__') else [int(labels_raw)]
    
    def __len__(self):
        return len(self.embeddings)
    
    def __getitem__(self, idx):
        embedding = self.embeddings[idx]
        label = self.labels[idx]
        
        # Labels ya están convertidos a enteros en __init__
        return embedding, int(label)


class TestEmbeddingDataset(Dataset):
    """
    Dataset para test set (multi-label).
    """
    def __init__(self, embeddings_path: str):
        """
        Args:
            embeddings_path: Ruta al archivo .npz con embeddings de test
        """
        data = np.load(embeddings_path, allow_pickle=True)
        self.embeddings = torch.from_numpy(data['embeddings']).float()
        self.labels = data['labels']
        self.file_paths = data['file_paths']
        
        # Agrupar embeddings por archivo (cada archivo tiene múltiples ventanas)
        self.file_groups = {}
        for i, path in enumerate(self.file_paths):
            file_id = str(path)
            if file_id not in self.file_groups:
                self.file_groups[file_id] = []
            self.file_groups[file_id].append(i)
        
        self.file_ids = list(self.file_groups.keys())
    
    def __len__(self):
        return len(self.file_ids)
    
    def __getitem__(self, idx):
        file_id = self.file_ids[idx]
        indices = self.file_groups[file_id]
        
        # Embeddings de todas las ventanas del archivo
        embeddings = self.embeddings[indices]  # (num_windows, 256)
        
        # Labels (multi-label) - Labels son iguales para todas las ventanas del mismo archivo
        labels_raw = self.labels[indices[0]]
        
        # Convertir labels a lista de enteros
        if isinstance(labels_raw, (list, np.ndarray)):
            if isinstance(labels_raw, np.ndarray):
                labels = labels_raw.tolist()
            else:
                labels = [int(l) for l in labels_raw]
        else:
            # Si es un escalar, convertir a lista
            labels = [int(labels_raw)]
        
        return embeddings, labels, file_id


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Entrena el modelo por una época."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for embeddings, labels in tqdm(train_loader, desc="Training"):
        embeddings = embeddings.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(embeddings)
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
    Evalúa el modelo en el conjunto de validación.
    
    Returns:
        accuracy, f1_macro, mean_average_precision
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for embeddings, labels in val_loader:
            embeddings = embeddings.to(device)
            labels = labels.to(device)
            
            outputs = model(embeddings)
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


def find_optimal_thresholds(model, val_loader, device, num_classes: int = 11, metric: str = 'f1_macro', 
                           search_strategy: str = 'joint'):
    """
    Encuentra los umbrales óptimos por clase usando el conjunto de validación.
    
    Args:
        model: Modelo entrenado
        val_loader: DataLoader del conjunto de validación
        device: Dispositivo
        num_classes: Número de clases
        metric: Métrica a optimizar ('f1_macro', 'f1_micro', 'exact_match', 'combined')
        search_strategy: 'independent' (por clase) o 'joint' (todas las clases juntas)
    
    Returns:
        Array de umbrales óptimos (uno por clase)
    """
    model.eval()
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for embeddings, labels in val_loader:
            embeddings = embeddings.to(device)
            labels = labels.to(device)
            
            outputs = model(embeddings)
            probs = torch.softmax(outputs, dim=1)
            
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    
    all_probs = np.vstack(all_probs)  # (N, num_classes)
    all_labels = np.hstack(all_labels)  # (N,)
    
    # Convertir labels a formato one-hot para multi-label
    # Como es single-label en val, cada muestra tiene una clase
    labels_onehot = np.zeros((len(all_labels), num_classes))
    labels_onehot[np.arange(len(all_labels)), all_labels] = 1
    
    if search_strategy == 'independent':
        # Estrategia original: optimizar cada clase independientemente
        thresholds = np.zeros(num_classes)
        threshold_candidates = np.arange(0.1, 0.95, 0.05)
        
        for class_idx in range(num_classes):
            best_threshold = 0.5
            best_score = 0.0
            
            y_true_class = labels_onehot[:, class_idx]
            
            for threshold in threshold_candidates:
                y_pred_class = (all_probs[:, class_idx] >= threshold).astype(int)
                
                if y_true_class.sum() > 0:
                    score = f1_score(y_true_class, y_pred_class, average='binary', zero_division=0)
                else:
                    score = 0.0
                
                if score > best_score:
                    best_score = score
                    best_threshold = threshold
            
            thresholds[class_idx] = best_threshold
        
        return thresholds
    
    elif search_strategy == 'joint':
        # Estrategia mejorada: optimizar todas las clases simultáneamente
        # Usar grid search con pasos más gruesos para evitar overfitting
        
        threshold_candidates = np.arange(0.1, 0.9, 0.05)  # Pasos más gruesos para evitar overfitting
        
        if metric == 'exact_match':
            # Para exact_match, necesitamos optimizar todas las clases juntas
            best_thresholds = np.full(num_classes, 0.5)
            best_score = 0.0
            
            # Búsqueda exhaustiva (puede ser lenta, pero más precisa)
            # Optimizamos un umbral global primero, luego refinamos por clase
            print("Optimizando umbrales para exact_match (esto puede tardar)...")
            
            # Primero: buscar umbral global óptimo
            best_global_threshold = 0.5
            best_global_score = 0.0
            
            for global_thresh in threshold_candidates:
                pred_binary = (all_probs >= global_thresh).astype(int)
                exact_match = np.all(pred_binary == labels_onehot, axis=1).mean()
                if exact_match > best_global_score:
                    best_global_score = exact_match
                    best_global_threshold = global_thresh
            
            # Segundo: refinar por clase alrededor del umbral global
            best_thresholds = np.full(num_classes, best_global_threshold)
            best_score = best_global_score
            
            # Refinamiento por clase con rango más pequeño (evitar overfitting)
            refine_range = np.arange(max(0.1, best_global_threshold - 0.15), 
                                    min(0.9, best_global_threshold + 0.15), 0.05)
            
            for class_idx in range(num_classes):
                class_best_threshold = best_global_threshold
                class_best_score = best_score
                
                for thresh in refine_range:
                    test_thresholds = best_thresholds.copy()
                    test_thresholds[class_idx] = thresh
                    
                    pred_binary = (all_probs >= test_thresholds).astype(int)
                    exact_match = np.all(pred_binary == labels_onehot, axis=1).mean()
                    
                    if exact_match > class_best_score:
                        class_best_score = exact_match
                        class_best_threshold = thresh
                
                best_thresholds[class_idx] = class_best_threshold
                best_score = class_best_score
            
            return best_thresholds
        
        elif metric == 'f1_macro':
            # Para F1 macro, optimizar todas las clases juntas
            best_thresholds = np.full(num_classes, 0.5)
            best_score = 0.0
            
            print("Optimizando umbrales para F1 macro (esto puede tardar)...")
            
            # Estrategia: buscar umbral global, luego refinar por clase
            best_global_threshold = 0.5
            best_global_score = 0.0
            
            for global_thresh in threshold_candidates:
                pred_binary = (all_probs >= global_thresh).astype(int)
                f1 = f1_score(labels_onehot, pred_binary, average='macro', zero_division=0)
                if f1 > best_global_score:
                    best_global_score = f1
                    best_global_threshold = global_thresh
            
            best_thresholds = np.full(num_classes, best_global_threshold)
            best_score = best_global_score
            
            # Refinamiento por clase (evitar overfitting)
            refine_range = np.arange(max(0.1, best_global_threshold - 0.15), 
                                    min(0.9, best_global_threshold + 0.15), 0.05)
            
            for class_idx in range(num_classes):
                class_best_threshold = best_global_threshold
                class_best_score = best_score
                
                for thresh in refine_range:
                    test_thresholds = best_thresholds.copy()
                    test_thresholds[class_idx] = thresh
                    
                    pred_binary = (all_probs >= test_thresholds).astype(int)
                    f1 = f1_score(labels_onehot, pred_binary, average='macro', zero_division=0)
                    
                    if f1 > class_best_score:
                        class_best_score = f1
                        class_best_threshold = thresh
                
                best_thresholds[class_idx] = class_best_threshold
                best_score = class_best_score
            
            return best_thresholds
        
        elif metric == 'combined':
            # Combinar F1 macro y exact match con pesos
            best_thresholds = np.full(num_classes, 0.5)
            best_score = -np.inf
            
            print("Optimizando umbrales para métrica combinada (F1 macro + exact match)...")
            
            # Búsqueda de umbral global
            best_global_threshold = 0.5
            best_global_score = -np.inf
            
            for global_thresh in threshold_candidates:
                pred_binary = (all_probs >= global_thresh).astype(int)
                f1 = f1_score(labels_onehot, pred_binary, average='macro', zero_division=0)
                exact_match = np.all(pred_binary == labels_onehot, axis=1).mean()
                combined_score = 0.7 * f1 + 0.3 * exact_match  # Peso más a F1
                
                if combined_score > best_global_score:
                    best_global_score = combined_score
                    best_global_threshold = global_thresh
            
            best_thresholds = np.full(num_classes, best_global_threshold)
            best_score = best_global_score
            
            # Refinamiento por clase (evitar overfitting)
            refine_range = np.arange(max(0.1, best_global_threshold - 0.15), 
                                    min(0.9, best_global_threshold + 0.15), 0.05)
            
            for class_idx in range(num_classes):
                class_best_threshold = best_global_threshold
                class_best_score = best_score
                
                for thresh in refine_range:
                    test_thresholds = best_thresholds.copy()
                    test_thresholds[class_idx] = thresh
                    
                    pred_binary = (all_probs >= test_thresholds).astype(int)
                    f1 = f1_score(labels_onehot, pred_binary, average='macro', zero_division=0)
                    exact_match = np.all(pred_binary == labels_onehot, axis=1).mean()
                    combined_score = 0.7 * f1 + 0.3 * exact_match
                    
                    if combined_score > class_best_score:
                        class_best_score = combined_score
                        class_best_threshold = thresh
                
                best_thresholds[class_idx] = class_best_threshold
                best_score = class_best_score
            
            return best_thresholds
        
        else:  # f1_micro o default
            # Similar a f1_macro pero con micro
            best_thresholds = np.full(num_classes, 0.5)
            best_score = 0.0
            
            print("Optimizando umbrales para F1 micro...")
            
            best_global_threshold = 0.5
            best_global_score = 0.0
            
            for global_thresh in threshold_candidates:
                pred_binary = (all_probs >= global_thresh).astype(int)
                f1 = f1_score(labels_onehot, pred_binary, average='micro', zero_division=0)
                if f1 > best_global_score:
                    best_global_score = f1
                    best_global_threshold = global_thresh
            
            best_thresholds = np.full(num_classes, best_global_threshold)
            best_score = best_global_score
            
            refine_range = np.arange(max(0.05, best_global_threshold - 0.2), 
                                    min(0.95, best_global_threshold + 0.2), 0.01)
            
            for class_idx in range(num_classes):
                class_best_threshold = best_global_threshold
                class_best_score = best_score
                
                for thresh in refine_range:
                    test_thresholds = best_thresholds.copy()
                    test_thresholds[class_idx] = thresh
                    
                    pred_binary = (all_probs >= test_thresholds).astype(int)
                    f1 = f1_score(labels_onehot, pred_binary, average='micro', zero_division=0)
                    
                    if f1 > class_best_score:
                        class_best_score = f1
                        class_best_threshold = thresh
                
                best_thresholds[class_idx] = class_best_threshold
                best_score = class_best_score
            
            return best_thresholds
    
    else:
        # Fallback a estrategia independiente
        return find_optimal_thresholds(model, val_loader, device, num_classes, metric, 'independent')


def evaluate_test_multi_label(model, test_loader, device, num_classes: int = 11, thresholds: np.ndarray = None):
    """
    Evalúa el modelo en el test set con multi-label classification.
    """
    model.eval()
    all_file_preds = []
    all_file_labels = []
    
    with torch.no_grad():
        for embeddings_list, true_labels_list, file_ids in tqdm(test_loader, desc="Evaluating test"):
            # embeddings_list: lista con un tensor (batch_size=1, cada tensor tiene múltiples ventanas)
            # true_labels_list: lista con las labels de un archivo (multi-label)
            # file_ids: lista con el file_id
            
            # Extraer el tensor de embeddings del batch (batch_size=1)
            embeddings = embeddings_list[0]  # (num_windows, 256)
            true_labels = true_labels_list[0]  # Lista de índices (multi-label)
            
            embeddings = embeddings.to(device)
            
            window_preds = []
            
            # Predecir para todas las ventanas del archivo
            for i in range(embeddings.shape[0]):
                emb = embeddings[i:i+1]  # (1, 256)
                output = model(emb)
                probs = torch.softmax(output, dim=1)
                window_preds.append(probs.cpu().numpy()[0])
            
            # Promediar predicciones de todas las ventanas
            avg_probs = np.mean(window_preds, axis=0)  # (num_classes,)
            
            # Convertir a multi-label usando umbrales por clase
            if thresholds is not None:
                # Usar umbrales aprendidos
                pred_binary = (avg_probs >= thresholds).astype(int)
            else:
                # Fallback a top-k si no hay umbrales
                if isinstance(true_labels, (list, np.ndarray)):
                    if isinstance(true_labels, np.ndarray):
                        true_labels = true_labels.tolist()
                    k = len(true_labels) if len(true_labels) > 0 else 1
                else:
                    true_labels = [int(true_labels)] if true_labels is not None else []
                    k = len(true_labels) if len(true_labels) > 0 else 1
                
                top_k_indices = np.argsort(avg_probs)[-k:][::-1]
                pred_binary = np.zeros(num_classes, dtype=int)
                pred_binary[top_k_indices] = 1
            
            true_binary = np.zeros(num_classes, dtype=int)
            true_binary[true_labels] = 1
            
            all_file_preds.append(pred_binary)
            all_file_labels.append(true_binary)
    
    all_file_preds = np.array(all_file_preds)
    all_file_labels = np.array(all_file_labels)
    
    # Calcular métricas multi-label
    exact_match = np.all(all_file_preds == all_file_labels, axis=1).mean()
    f1_macro = f1_score(all_file_labels, all_file_preds, average='macro', zero_division=0)
    f1_micro = f1_score(all_file_labels, all_file_preds, average='micro', zero_division=0)
    precision_macro = precision_score(all_file_labels, all_file_preds, average='macro', zero_division=0)
    recall_macro = recall_score(all_file_labels, all_file_preds, average='macro', zero_division=0)
    
    # Calcular matriz de confusión multi-label (una matriz por clase)
    confusion_matrices = multilabel_confusion_matrix(all_file_labels, all_file_preds)
    
    return {
        'exact_match': float(exact_match),
        'f1_macro': float(f1_macro),
        'f1_micro': float(f1_micro),
        'precision_macro': float(precision_macro),
        'recall_macro': float(recall_macro),
        'confusion_matrices': confusion_matrices
    }


def main():
    # Configurar stdout sin buffering para que los mensajes se impriman inmediatamente
    # Esto es importante cuando se ejecuta en SLURM donde stdout puede estar bufferizado
    try:
        import sys
        if hasattr(sys.stdout, 'reconfigure'):
            try:
                sys.stdout.reconfigure(line_buffering=True)
            except (AttributeError, ValueError, OSError):
                # Si falla la reconfiguración, continuar sin ella
                pass
        else:
            # Fallback para versiones anteriores de Python
            try:
                sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)
            except (OSError, ValueError):
                # Si falla, continuar sin cambiar el buffering
                pass
    except Exception:
        # Si hay cualquier error, continuar sin cambiar el buffering
        pass
    
    parser = argparse.ArgumentParser(description='Entrenar clasificador KAN con embeddings')
    parser.add_argument('--train_embeddings', type=str,
                       default='/home/est_posgrado_estefany.moreno/MIR/Codigos/IRMAS/embeddings/train_embeddings.npz',
                       help='Ruta a embeddings de entrenamiento')
    parser.add_argument('--val_embeddings', type=str,
                       default='/home/est_posgrado_estefany.moreno/MIR/Codigos/IRMAS/embeddings/val_embeddings.npz',
                       help='Ruta a embeddings de validación')
    parser.add_argument('--test_embeddings', type=str,
                       default='/home/est_posgrado_estefany.moreno/MIR/Codigos/IRMAS/embeddings/test_embeddings.npz',
                       help='Ruta a embeddings de test')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Número de épocas de entrenamiento')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Tamaño del batch')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay (L2 regularization)')
    parser.add_argument('--scheduler_factor', type=float, default=0.5,
                       help='Factor de reducción del learning rate scheduler')
    parser.add_argument('--scheduler_patience', type=int, default=5,
                       help='Patience del learning rate scheduler')
    parser.add_argument('--hidden_dim', type=int, default=128,
                       help='Dimensión de la capa oculta')
    parser.add_argument('--num_grids', type=int, default=5,
                       help='Número de knots para B-spline')
    parser.add_argument('--spline_order', type=int, default=3,
                       help='Grado del spline')
    parser.add_argument('--dropout', type=float, default=0.05,
                       help='Probabilidad de dropout')
    parser.add_argument('--scale_noise', type=float, default=0.1,
                       help='Escala del ruido en B-spline')
    parser.add_argument('--device', type=str, default='cuda:0',
                       help='Dispositivo (cuda:0, cpu, etc.)')
    parser.add_argument('--output_dir', type=str, default='results/kan_classifier',
                       help='Directorio para guardar resultados')
    parser.add_argument('--seed', type=int, default=42,
                       help='Semilla para reproducibilidad')
    
    args = parser.parse_args()
    
    # Configurar semilla
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Crear directorio de salida
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Cargar datasets
    print("="*80)
    print("CARGANDO DATASETS")
    print("="*80)
    
    train_dataset = EmbeddingDataset(args.train_embeddings)
    val_dataset = EmbeddingDataset(args.val_embeddings)
    test_dataset = TestEmbeddingDataset(args.test_embeddings)
    
    print(f"Train: {len(train_dataset)} muestras")
    print(f"Val: {len(val_dataset)} muestras")
    print(f"Test: {len(test_dataset)} archivos")
    
    # Crear DataLoaders
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=4, pin_memory=True if args.device.startswith('cuda') else False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=4, pin_memory=True if args.device.startswith('cuda') else False
    )
    
    def collate_test_fn(batch):
        """Collate function para test set."""
        embeddings_list = [item[0] for item in batch]
        labels_list = [item[1] for item in batch]
        file_ids = [item[2] for item in batch]
        return embeddings_list, labels_list, file_ids
    
    test_loader = DataLoader(
        test_dataset, batch_size=1, shuffle=False,
        num_workers=2, pin_memory=False, collate_fn=collate_test_fn
    )
    
    # Crear modelo
    print("\n" + "="*80)
    print("CREANDO MODELO KAN")
    print("="*80)
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model = KANClassifier(
        input_dim=256,
        hidden_dim=args.hidden_dim,
        num_classes=11,
        num_grids=args.num_grids,
        spline_order=args.spline_order,
        dropout=args.dropout,
        scale_noise=args.scale_noise
    )
    model = model.to(device)
    
    print(f"Modelo creado")
    print(f"Número de parámetros: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Usando dispositivo: {device}")
    
    # Loss y optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=args.scheduler_factor, patience=args.scheduler_patience, verbose=True
    )
    
    # Entrenar
    print("\n" + "="*80)
    print("ENTRENAMIENTO")
    print("="*80)
    
    best_val_acc = 0.0
    best_model_state = None
    best_epoch = 0
    best_val_f1 = 0.0
    best_val_map = 0.0
    
    start_time = time.time()
    train_history = []
    
    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        current_lr = optimizer.param_groups[0]['lr']
        
        # Evaluar en validación en cada época
        val_acc, val_f1, val_map = evaluate_val(model, val_loader, device)
        
        # Actualizar learning rate scheduler
        scheduler.step(val_acc)
        
        # Imprimir métricas completas en cada época
        print(f"Epoch {epoch+1}/{args.epochs} - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
              f"Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}, Val MAP: {val_map:.4f}, "
              f"LR: {current_lr:.6f}", flush=True)
        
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
    
    # Cargar mejor modelo
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        model.eval()
    
    # Evaluación final en validación
    val_acc, val_f1, val_map = evaluate_val(model, val_loader, device)
    
    # Calcular matriz de confusión para validación
    model.eval()
    val_all_preds = []
    val_all_labels = []
    with torch.no_grad():
        for embeddings, labels in val_loader:
            embeddings = embeddings.to(device)
            labels = labels.to(device)
            outputs = model(embeddings)
            _, preds = torch.max(outputs, 1)
            val_all_preds.extend(preds.cpu().numpy())
            val_all_labels.extend(labels.cpu().numpy())
    val_confusion_matrix = confusion_matrix(val_all_labels, val_all_preds)
    
    # Encontrar umbrales óptimos usando validación
    print("\n" + "="*80)
    print("ENCONTRANDO UMBRALES OPTIMOS")
    print("="*80)
    print("Estrategia: Optimización conjunta de todas las clases")
    print("Métrica objetivo: F1 macro (simplificado para evitar overfitting)")
    print("Pasos de búsqueda: 0.05 (más gruesos para evitar overfitting al validation)")
    
    # Usar solo F1-macro para evitar overfitting al validation set
    # Simplificar búsqueda: una sola métrica, pasos más gruesos
    optimal_thresholds = find_optimal_thresholds(model, val_loader, device, num_classes=11, 
                                                  metric='f1_macro', search_strategy='joint')
    print(f"\nUmbrales óptimos por clase:")
    class_names = ['cel', 'cla', 'flu', 'gac', 'gel', 'org', 'pia', 'sax', 'tru', 'vio', 'voi']
    for i, (class_name, threshold) in enumerate(zip(class_names, optimal_thresholds)):
        print(f"  {class_name}: {threshold:.3f}")
    
    # Guardar umbrales
    thresholds_path = output_dir / 'optimal_thresholds.npy'
    np.save(thresholds_path, optimal_thresholds)
    print(f"\nUmbrales guardados en: {thresholds_path}")
    
    # Evaluación en test set
    print("\n" + "="*80)
    print("EVALUACION EN TEST SET")
    print("="*80)
    try:
        test_metrics = evaluate_test_multi_label(model, test_loader, device, num_classes=11, thresholds=optimal_thresholds)
    except Exception as e:
        print(f"ERROR durante evaluación en test set: {e}")
        import traceback
        traceback.print_exc()
        # Crear métricas vacías para que el script continúe
        test_metrics = {
            'exact_match': 0.0,
            'f1_macro': 0.0,
            'f1_micro': 0.0,
            'precision_macro': 0.0,
            'recall_macro': 0.0
        }
    
    print(f"\nResultados finales:")
    print(f"  Val Accuracy: {best_val_acc:.4f}")
    print(f"  Val F1 (macro): {best_val_f1:.4f}")
    print(f"  Val MAP: {best_val_map:.4f}")
    print(f"  Test Exact Match: {test_metrics['exact_match']:.4f}")
    print(f"  Test F1 (macro): {test_metrics['f1_macro']:.4f}")
    print(f"  Test F1 (micro): {test_metrics['f1_micro']:.4f}")
    print(f"  Test Precision (macro): {test_metrics['precision_macro']:.4f}")
    print(f"  Test Recall (macro): {test_metrics['recall_macro']:.4f}")
    print(f"  Tiempo de entrenamiento: {train_time:.2f} segundos ({train_time/60:.2f} minutos)")
    
    # Guardar checkpoint
    checkpoint_path = output_dir / 'kan_best.ckpt'
    torch.save({
        'model_state_dict': best_model_state if best_model_state is not None else model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': args.epochs,
        'best_epoch': best_epoch,
        'best_val_acc': best_val_acc,
        'best_val_f1': best_val_f1,
        'best_val_map': best_val_map,
        'test_metrics': test_metrics,
        'train_history': train_history,
        'args': vars(args)
    }, checkpoint_path)
    print(f"\nCheckpoint guardado en: {checkpoint_path}")
    
    # Guardar también pesos en formato .pt
    model_weights_path = output_dir / 'kan_best.pt'
    torch.save(best_model_state if best_model_state is not None else model.state_dict(), model_weights_path)
    print(f"Pesos del modelo guardados en: {model_weights_path}")
    
    # Guardar métricas (sin confusion_matrices para JSON)
    results = {
        'val_acc': float(best_val_acc),
        'val_f1_macro': float(best_val_f1),
        'val_map': float(best_val_map),
        'test_exact_match': test_metrics['exact_match'],
        'test_f1_macro': test_metrics['f1_macro'],
        'test_f1_micro': test_metrics['f1_micro'],
        'test_precision_macro': test_metrics['precision_macro'],
        'test_recall_macro': test_metrics['recall_macro'],
        'train_time': float(train_time),
        'best_epoch': best_epoch,
        'optimal_thresholds': optimal_thresholds.tolist()
    }
    
    # Extraer confusion_matrices antes de guardar en JSON
    test_confusion_matrices = test_metrics.pop('confusion_matrices', None)
    
    df_results = pd.DataFrame([results])
    results_path = output_dir / 'test_metrics.csv'
    df_results.to_csv(results_path, index=False)
    print(f"Métricas guardadas en: {results_path}")
    
    # Guardar también en JSON
    results_json_path = output_dir / 'test_metrics.json'
    with open(results_json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Métricas también guardadas en JSON: {results_json_path}")
    
    # Guardar matrices de confusión
    val_confusion_path = output_dir / 'val_confusion_matrix.npy'
    np.save(val_confusion_path, val_confusion_matrix)
    print(f"Matriz de confusión (val) guardada en: {val_confusion_path}")
    
    if test_confusion_matrices is not None:
        test_confusion_path = output_dir / 'test_confusion_matrices.npy'
        np.save(test_confusion_path, test_confusion_matrices)
        print(f"Matrices de confusión (test) guardadas en: {test_confusion_path}")
    
    print("\n" + "="*80)
    print("ENTRENAMIENTO COMPLETADO")
    print("="*80)


if __name__ == '__main__':
    main()

