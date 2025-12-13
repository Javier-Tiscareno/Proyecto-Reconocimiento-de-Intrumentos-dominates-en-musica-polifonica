"""
Script para crear el proxy batch fijo para cálculo de proxies zero-shot.

Este script crea un conjunto fijo de M=512 espectrogramas que se usarán
consistentemente para calcular todas las métricas zero-shot (NASWOT, SynFlow, etc.).
"""

import os
import glob
import json
import random
import re
import numpy as np
import argparse
from datetime import datetime
from collections import defaultdict
from pathlib import Path


def zscore_sample(x, eps=1e-8):
    """
    Normaliza un espectrograma usando z-score per-sample.
    
    Args:
        x: array con forma (1, 128, 43) o (128, 43)
        eps: valor pequeño para evitar división por cero
    
    Returns:
        Espectrograma normalizado con forma (1, 128, 43)
    """
    if x.ndim == 3:  # (1, H, W)
        s = x[0]
    else:
        s = x
    mu = s.mean()
    std = s.std()
    return ((s - mu) / (std + eps))[None, ...]


def extract_class_from_filename(filename):
    """
    Extrae las clases de instrumentos del nombre del archivo.
    
    El formato esperado es: [class1][class2]... o variaciones.
    
    Args:
        filename: nombre del archivo (ej: '[cel][cla]0001__1_ch0_win0.npz')
    
    Returns:
        Lista de clases encontradas o lista vacía si no se encuentran
    """
    # Patrón para encontrar clases entre corchetes
    pattern = r'\[([^\]]+)\]'
    classes = re.findall(pattern, filename)
    return classes


def get_class_key(classes):
    """
    Crea una clave única para un conjunto de clases.
    Usa la primera clase como clase principal para estratificación.
    
    Args:
        classes: lista de clases
    
    Returns:
        String con la clase principal o 'unknown' si está vacía
    """
    if classes:
        # Usar la primera clase como clase principal
        return classes[0]
    return 'unknown'


def stratified_sample(paths, M, seed=42):
    """
    Realiza muestreo estratificado por clase de instrumento.
    
    Args:
        paths: lista de paths a archivos .npz
        M: número de muestras a seleccionar
        seed: semilla para reproducibilidad
    
    Returns:
        Lista de paths seleccionados
    """
    random.seed(seed)
    np.random.seed(seed)
    
    # Agrupar paths por clase principal
    class_to_paths = defaultdict(list)
    for path in paths:
        filename = os.path.basename(path)
        classes = extract_class_from_filename(filename)
        class_key = get_class_key(classes)
        class_to_paths[class_key].append(path)
    
    # Información sobre la distribución
    print(f"Distribución de clases encontradas:")
    for cls, cls_paths in sorted(class_to_paths.items()):
        print(f"  {cls}: {len(cls_paths)} archivos")
    
    # Calcular muestras por clase (proporcional)
    total_files = len(paths)
    selected = []
    
    # Estrategia: distribuir M muestras proporcionalmente entre clases
    # pero asegurando al menos 1 muestra por clase si es posible
    num_classes = len(class_to_paths)
    samples_per_class = M // num_classes
    remainder = M % num_classes
    
    # Primero, asignar samples_per_class a cada clase
    for cls, cls_paths in class_to_paths.items():
        if len(cls_paths) > 0:
            n_samples = min(samples_per_class, len(cls_paths))
            if n_samples > 0:
                sampled = random.sample(cls_paths, n_samples)
                selected.extend(sampled)
    
    # Si aún faltan muestras, distribuir el resto proporcionalmente
    if len(selected) < M:
        remaining_needed = M - len(selected)
        # Obtener todas las clases que aún tienen archivos disponibles
        available_classes = []
        for cls, cls_paths in class_to_paths.items():
            already_selected = [p for p in selected if get_class_key(extract_class_from_filename(os.path.basename(p))) == cls]
            available = [p for p in cls_paths if p not in already_selected]
            if len(available) > 0:
                available_classes.append((cls, available))
        
        # Distribuir el resto
        while len(selected) < M and len(available_classes) > 0:
            # Seleccionar clase aleatoriamente de las disponibles
            cls, cls_paths = random.choice(available_classes)
            if len(cls_paths) > 0:
                sampled = random.sample(cls_paths, min(1, len(cls_paths)))
                selected.extend(sampled)
                # Actualizar lista de disponibles
                available_classes = [(c, [p for p in paths if p not in selected and get_class_key(extract_class_from_filename(os.path.basename(p))) == c]) 
                                    for c, paths in available_classes if len([p for p in paths if p not in selected]) > 0]
            else:
                available_classes = [(c, paths) for c, paths in available_classes if len(paths) > 0]
    
    # Si aún faltan muestras, usar muestreo con reemplazo
    if len(selected) < M:
        print(f"WARNING: Solo se encontraron {len(selected)} muestras únicas. Usando muestreo con reemplazo para completar {M}.")
        while len(selected) < M:
            selected.append(random.choice(paths))
    
    # Mezclar para evitar sesgo de orden
    random.shuffle(selected)
    
    return selected[:M]


def main(spec_dir="/home/est_posgrado_estefany.moreno/MIR/Codigos/IRMAS/IRMAS_data/preprocessed_spectrograms/train",
         out_batch="proxy_batch.npy",
         out_meta="proxy_batch_meta.json",
         out_small="proxy_batch_small.npy",
         M=512,
         M_small=64,
         seed=42,
         use_stratified=True):
    """
    Función principal para crear el proxy batch.
    
    Args:
        spec_dir: directorio con los espectrogramas preprocesados
        out_batch: nombre del archivo de salida para el batch completo
        out_meta: nombre del archivo de metadatos JSON
        out_small: nombre del archivo de salida para el batch pequeño
        M: número de muestras en el batch completo
        M_small: número de muestras en el batch pequeño (para proxies costosos)
        seed: semilla para reproducibilidad
        use_stratified: si True, usa muestreo estratificado
    """
    random.seed(seed)
    np.random.seed(seed)
    
    # Buscar todos los archivos .npz
    spec_glob = os.path.join(spec_dir, "*.npz")
    paths = sorted(glob.glob(spec_glob))
    
    if len(paths) == 0:
        raise SystemExit(f"No se encontraron archivos que coincidan con {spec_glob}")
    
    print(f"Encontrados {len(paths)} archivos de espectrogramas")
    
    # Selección de muestras
    if use_stratified:
        print(f"\nUsando muestreo estratificado para seleccionar {M} muestras...")
        sel = stratified_sample(paths, M, seed)
    else:
        print(f"\nUsando muestreo aleatorio para seleccionar {M} muestras...")
        if M > len(paths):
            replace = True
            print(f"WARNING: M={M} > número de archivos={len(paths)}. Usando muestreo con reemplazo.")
        else:
            replace = False
        sel = random.sample(paths, M) if not replace else [random.choice(paths) for _ in range(M)]
    
    # Cargar y normalizar espectrogramas
    loaded = []
    bad = []
    for p in sel:
        try:
            data = np.load(p)
            arr = data['spectrogram']  # Extraer el espectrograma del .npz
            
            # Asegurar forma (1, 128, 43)
            if arr.ndim == 2:
                arr = arr[None, ...]
            elif arr.ndim == 3 and arr.shape[0] != 1:
                # Si tiene forma (C, H, W) con C>1, tomar el primer canal
                arr = arr[0:1, ...]
            
            assert arr.shape == (1, 128, 43), f"Forma incorrecta {arr.shape} para {p}. Esperado (1, 128, 43)"
            
            arr = arr.astype('float32')
            arr = zscore_sample(arr)
            loaded.append(arr)
        except Exception as e:
            bad.append((p, str(e)))
            print(f"ERROR al cargar {p}: {e}")
    
    # Reemplazar archivos fallidos
    if len(bad) > 0:
        print(f"\nWARNING: {len(bad)} archivos fallaron al cargar. Reemplazando...")
        available = [p for p in paths if p not in sel]
        for (p, err) in bad:
            if len(available) == 0:
                raise RuntimeError(f"No hay suficientes archivos para reemplazar los fallidos. Último error: {err}")
            r = random.choice(available)
            try:
                data = np.load(r)
                arr = data['spectrogram']
                if arr.ndim == 2:
                    arr = arr[None, ...]
                elif arr.ndim == 3 and arr.shape[0] != 1:
                    arr = arr[0:1, ...]
                assert arr.shape == (1, 128, 43), f"Forma incorrecta {arr.shape}"
                arr = arr.astype('float32')
                arr = zscore_sample(arr)
                loaded.append(arr)
                available.remove(r)
            except Exception as e:
                print(f"ERROR al reemplazar con {r}: {e}")
                raise RuntimeError(f"No se pudo reemplazar archivo fallido: {err}")
    
    # Apilar en batch
    batch = np.stack(loaded)  # shape (M, 1, 128, 43)
    
    print(f"\nBatch creado con forma: {batch.shape}")
    print(f"  dtype: {batch.dtype}")
    print(f"  min: {batch.min():.4f}, max: {batch.max():.4f}")
    print(f"  mean: {batch.mean():.4f}, std: {batch.std():.4f}")
    
    # Guardar batch completo
    out_dir = os.path.dirname(out_batch) if os.path.dirname(out_batch) else "."
    os.makedirs(out_dir, exist_ok=True)
    np.save(out_batch, batch)
    print(f"\nBatch guardado en: {out_batch}")
    
    # Crear batch pequeño para proxies costosos
    if M_small > 0 and M_small < M:
        batch_small = batch[:M_small]
        np.save(out_small, batch_small)
        print(f"Batch pequeño guardado en: {out_small} (shape: {batch_small.shape})")
    
    # Crear metadatos
    classes_info = {}
    for p in sel:
        filename = os.path.basename(p)
        classes = extract_class_from_filename(filename)
        class_key = get_class_key(classes)
        if class_key not in classes_info:
            classes_info[class_key] = 0
        classes_info[class_key] += 1
    
    meta = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "seed": seed,
        "M_requested": M,
        "M_saved": batch.shape[0],
        "M_small": M_small if M_small > 0 and M_small < M else None,
        "spec_dir": spec_dir,
        "spec_glob": spec_glob,
        "total_files_available": len(paths),
        "paths_selected": sel,
        "normalization": "zscore_per_sample",
        "dtype": "float32",
        "shape": list(batch.shape),
        "use_stratified": use_stratified,
        "class_distribution": classes_info,
        "statistics": {
            "min": float(batch.min()),
            "max": float(batch.max()),
            "mean": float(batch.mean()),
            "std": float(batch.std())
        }
    }
    
    with open(out_meta, 'w') as f:
        json.dump(meta, f, indent=2)
    
    print(f"Metadatos guardados en: {out_meta}")
    print(f"\nDistribución de clases en el batch:")
    for cls, count in sorted(classes_info.items()):
        print(f"  {cls}: {count} muestras ({100*count/M:.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Crear proxy batch fijo para cálculo de proxies zero-shot"
    )
    parser.add_argument(
        "--spec_dir",
        type=str,
        default="/home/est_posgrado_estefany.moreno/MIR/Codigos/IRMAS/IRMAS_data/preprocessed_spectrograms/train",
        help="Directorio con espectrogramas preprocesados (.npz)"
    )
    parser.add_argument(
        "--out_batch",
        type=str,
        default="proxy_batch.npy",
        help="Archivo de salida para el batch completo"
    )
    parser.add_argument(
        "--out_meta",
        type=str,
        default="proxy_batch_meta.json",
        help="Archivo de salida para metadatos"
    )
    parser.add_argument(
        "--out_small",
        type=str,
        default="proxy_batch_small.npy",
        help="Archivo de salida para el batch pequeño (proxies costosos)"
    )
    parser.add_argument(
        "--M",
        type=int,
        default=512,
        help="Número de muestras en el batch completo"
    )
    parser.add_argument(
        "--M_small",
        type=int,
        default=64,
        help="Número de muestras en el batch pequeño (0 para desactivar)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla para reproducibilidad"
    )
    parser.add_argument(
        "--no_stratified",
        action="store_true",
        help="Desactivar muestreo estratificado (usar muestreo aleatorio)"
    )
    
    args = parser.parse_args()
    
    main(
        spec_dir=args.spec_dir,
        out_batch=args.out_batch,
        out_meta=args.out_meta,
        out_small=args.out_small,
        M=args.M,
        M_small=args.M_small,
        seed=args.seed,
        use_stratified=not args.no_stratified
    )

