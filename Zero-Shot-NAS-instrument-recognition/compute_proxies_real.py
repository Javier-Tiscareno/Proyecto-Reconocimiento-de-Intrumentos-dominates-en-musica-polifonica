"""
Script para calcular proxies zero-shot sobre las arquitecturas reales del dominio MIR.

Este script:
1. Carga las arquitecturas desde base_modelsIC.py
2. Calcula todos los proxies zero-shot usando el proxy batch fijo
3. Guarda los resultados en un CSV con el mismo formato que natsbench_proxies_results.csv
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from tqdm import tqdm

# Agregar el directorio del proyecto al path
project_dir = Path(__file__).parent
sys.path.insert(0, str(project_dir))

try:
    from base_modelsIC import get_model
    from compute_proxies import (
        get_device,
        compute_all_proxies,
        set_seed
    )
except ImportError as e:
    print(f"ERROR al importar módulos necesarios: {e}")
    print("\nVerifica que todos los módulos estén disponibles:")
    print("  - base_modelsIC.py")
    print("  - compute_proxies.py")
    sys.exit(1)


def load_proxy_batch(proxy_batch_path: str) -> np.ndarray:
    """
    Carga el proxy batch fijo.
    
    Args:
        proxy_batch_path: Ruta al archivo proxy_batch.npy
    
    Returns:
        Array numpy con forma (M, 1, 128, 43)
    """
    if not os.path.exists(proxy_batch_path):
        raise FileNotFoundError(
            f"No se encontró el proxy batch en: {proxy_batch_path}\n"
            f"Ejecuta primero proxy_batch.py para crearlo."
        )
    
    batch = np.load(proxy_batch_path)
    print(f"Proxy batch cargado: forma {batch.shape}")
    
    if len(batch.shape) != 4 or batch.shape[1] != 1:
        raise ValueError(
            f"Proxy batch debe tener forma (M, 1, 128, 43), "
            f"pero tiene forma {batch.shape}"
        )
    
    return batch


def get_real_architectures():
    """
    Obtiene la lista de arquitecturas reales a evaluar.
    
    Returns:
        Lista de tuplas (arch_id, arch_name, model_class_name)
    """
    architectures = [
        ('han16', 'Han16', 'han16'),
        ('han16halfclass', 'Han16HalfClass', 'han16halfclass'),
        ('resnet18', 'ResNet18', 'resnet18'),
        ('resnet10', 'ResNet10', 'resnet10'),
        # ('efficientnet_b0', 'EfficientNet-B0', 'efficientnet_b0'),  # Comentado: requiere torchvision/Pillow
        # ('mobilenet_v3_small', 'MobileNetV3-small', 'mobilenet_v3_small'),  # Comentado: requiere torchvision/Pillow
        ('cnn_small', 'CNN-small', 'cnn_small'),
        ('vit_tiny', 'ViT-tiny', 'vit_tiny')
    ]
    return architectures


def evaluate_real_architecture(
    arch_id: str,
    arch_name: str,
    model_name: str,
    proxy_batch: np.ndarray,
    device: torch.device,
    seed: int = 42,
    proxies_to_compute: dict = None
) -> dict:
    """
    Evalúa una arquitectura real: calcula proxies zero-shot.
    
    Args:
        arch_id: Identificador único de la arquitectura
        arch_name: Nombre descriptivo de la arquitectura
        model_name: Nombre del modelo para get_model()
        proxy_batch: Batch fijo de espectrogramas
        device: Dispositivo (GPU/CPU)
        seed: Semilla para reproducibilidad
        proxies_to_compute: Diccionario indicando qué proxies calcular
    
    Returns:
        Diccionario con todos los resultados
    """
    results = {
        'arch_id': arch_id,
        'arch_name': arch_name,
        'arch_string': model_name,
        'naswot': None,
        'synflow': None,
        'jacobian': None,
        'fisher': None,
        'gradnorm': None,
        'zenscore': None,
        'te_nas': None,
        'n_params': None,
        'flops': None
    }
    
    try:
        # Crear modelo
        model = get_model(model_name, num_classes=11, pretrained=False)
        model.eval()
        
        # Calcular proxies
        proxy_results = compute_all_proxies(
            model=model,
            proxy_batch=proxy_batch,
            device=device,
            seed=seed,
            proxies_to_compute=proxies_to_compute
        )
        
        # Guardar resultados
        results['naswot'] = proxy_results.get('naswot', None)
        results['synflow'] = proxy_results.get('synflow', None)
        results['jacobian'] = proxy_results.get('jacobian', None)
        results['fisher'] = proxy_results.get('fisher', None)
        results['gradnorm'] = proxy_results.get('gradnorm', None)
        results['zenscore'] = proxy_results.get('zenscore', None)
        results['te_nas'] = proxy_results.get('te_nas', None)
        results['n_params'] = proxy_results.get('n_params', None)
        results['flops'] = proxy_results.get('flops', None)
        
        # Limpiar memoria
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
    except Exception as e:
        print(f"  Error evaluando arquitectura {arch_id}: {e}")
        import traceback
        traceback.print_exc()
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Calcular proxies zero-shot para arquitecturas reales del dominio MIR"
    )
    
    parser.add_argument(
        "--proxy_batch",
        type=str,
        default="/home/est_posgrado_estefany.moreno/MIR/NAS_project/proxy_batch.npy",
        help="Ruta al archivo proxy_batch.npy"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="/home/est_posgrado_estefany.moreno/MIR/NAS_project/proxies_real.csv",
        help="Archivo CSV de salida con los resultados"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Dispositivo (cuda:0, cpu, etc.). None para auto-detectar"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla para reproducibilidad"
    )
    
    parser.add_argument(
        "--skip_proxies",
        type=str,
        nargs='+',
        default=[],
        choices=['naswot', 'synflow', 'jacobian', 'fisher', 'gradnorm', 'zenscore', 'te_nas'],
        help="Proxies a omitir (útil para debugging o si alguno falla)"
    )
    
    args = parser.parse_args()
    
    # Configurar dispositivo
    device = get_device(args.device)
    print(f"Usando dispositivo: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memoria GPU disponible: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Cargar proxy batch
    print("\n" + "="*60)
    print("Cargando proxy batch...")
    print("="*60)
    proxy_batch = load_proxy_batch(args.proxy_batch)
    
    # Obtener arquitecturas reales
    architectures = get_real_architectures()
    print(f"\nArquitecturas a evaluar: {len(architectures)}")
    for arch_id, arch_name, model_name in architectures:
        print(f"  - {arch_id}: {arch_name}")
    
    # Determinar qué proxies calcular
    all_proxies = ['naswot', 'synflow', 'jacobian', 'fisher', 'gradnorm', 'zenscore', 'te_nas']
    proxies_to_compute = {
        proxy: proxy not in args.skip_proxies
        for proxy in all_proxies
    }
    
    print(f"\nProxies a calcular: {[p for p, v in proxies_to_compute.items() if v]}")
    print(f"Proxies omitidos: {[p for p, v in proxies_to_compute.items() if not v]}")
    
    # Evaluar arquitecturas
    print("\n" + "="*60)
    print("Evaluando arquitecturas reales...")
    print("="*60)
    
    all_results = []
    
    for i, (arch_id, arch_name, model_name) in enumerate(tqdm(architectures, desc="Evaluando arquitecturas")):
        print(f"\n[{i+1}/{len(architectures)}] Evaluando {arch_id} ({arch_name})...")
        
        results = evaluate_real_architecture(
            arch_id=arch_id,
            arch_name=arch_name,
            model_name=model_name,
            proxy_batch=proxy_batch,
            device=device,
            seed=args.seed,
            proxies_to_compute=proxies_to_compute
        )
        
        all_results.append(results)
        
        # Mostrar resumen
        print(f"  NASWOT: {results['naswot']:.4f}" if results['naswot'] is not None else "  NASWOT: None")
        print(f"  SynFlow: {results['synflow']:.4f}" if results['synflow'] is not None else "  SynFlow: None")
        print(f"  Parámetros: {results['n_params']:,}" if results['n_params'] is not None else "  Parámetros: None")
        print(f"  FLOPs: {results['flops']:,}" if results['flops'] is not None else "  FLOPs: None")
    
    # Guardar resultados
    print("\n" + "="*60)
    print("Guardando resultados...")
    print("="*60)
    
    df = pd.DataFrame(all_results)
    df.to_csv(args.output, index=False)
    
    print(f"\nResultados guardados en: {args.output}")
    print(f"Total de arquitecturas evaluadas: {len(all_results)}")
    print(f"\nResumen de resultados:")
    print(df[['arch_id', 'arch_name', 'naswot', 'synflow', 'n_params', 'flops']].to_string(index=False))


if __name__ == "__main__":
    main()

