"""
Script para muestrear arquitecturas de NATS-Bench y calcular proxies zero-shot.

Este script implementa el Paso 3 del proyecto:
1. Muestrea N arquitecturas aleatorias de NATS-Bench (Topology Search Space)
2. Para cada arquitectura:
   - Obtiene el modelo PyTorch
   - Adapta el modelo para entrada de espectrogramas (1, 128, 43)
   - Calcula todos los proxies zero-shot usando el proxy batch fijo
   - Obtiene el accuracy real de NATS-Bench
   - Guarda los resultados

Los resultados se guardan en un CSV con columnas:
arch_id, arch_string, naswot, synflow, jacobian, fisher, gradnorm, zenscore, 
te_nas, n_params, flops, real_acc_cifar10, real_acc_cifar100, real_acc_imagenet
"""

import os
import sys
import json
import random
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, List, Optional
from tqdm import tqdm
import time

# Agregar el directorio del proyecto al path
project_dir = Path(__file__).parent
sys.path.insert(0, str(project_dir))

from natsbench_utils import (
    load_natsbench_api,
    get_model_from_nats_api,
    adapt_model_for_spectrograms,
    get_accuracy_from_nats_api,
    get_architecture_string,
    get_cost_info_from_nats_api
)
from compute_proxies import (
    get_device,
    prepare_batch,
    compute_all_proxies,
    set_seed
)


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


def sample_architectures(
    api,
    n_samples: int,
    seed: int = 42,
    exclude_indices: Optional[List[int]] = None
) -> List[int]:
    """
    Muestrea N arquitecturas aleatorias de NATS-Bench.
    
    Args:
        api: API de NATS-Bench
        n_samples: Número de arquitecturas a muestrear
        seed: Semilla para reproducibilidad
        exclude_indices: Lista de índices a excluir (opcional)
    
    Returns:
        Lista de índices de arquitecturas
    """
    set_seed(seed)
    
    total_archs = len(api)
    
    if exclude_indices is None:
        exclude_indices = []
    
    available_indices = [i for i in range(total_archs) if i not in exclude_indices]
    
    if n_samples > len(available_indices):
        print(
            f"Advertencia: Se solicitaron {n_samples} arquitecturas, "
            f"pero solo hay {len(available_indices)} disponibles. "
            f"Se muestrearán todas las disponibles."
        )
        n_samples = len(available_indices)
    
    sampled_indices = random.sample(available_indices, n_samples)
    sampled_indices.sort()  # Ordenar para facilitar debugging
    
    return sampled_indices


def evaluate_architecture(
    api,
    arch_index: int,
    proxy_batch: np.ndarray,
    device: torch.device,
    seed: int = 42,
    dataset: str = 'cifar10',
    hp: str = '200',
    proxies_to_compute: Optional[Dict[str, bool]] = None
) -> Dict:
    """
    Evalúa una arquitectura: calcula proxies y obtiene accuracy real.
    
    Args:
        api: API de NATS-Bench
        arch_index: Índice de la arquitectura
        proxy_batch: Batch fijo de espectrogramas
        device: Dispositivo (GPU/CPU)
        seed: Semilla para reproducibilidad
        dataset: Dataset para obtener accuracy ('cifar10', 'cifar100', 'ImageNet16-120')
        hp: Hiperparámetro de entrenamiento ('12' o '200')
        proxies_to_compute: Diccionario indicando qué proxies calcular
    
    Returns:
        Diccionario con todos los resultados
    """
    results = {
        'arch_id': arch_index,
        'arch_string': None,
        'naswot': None,
        'synflow': None,
        'jacobian': None,
        'fisher': None,
        'gradnorm': None,
        'zenscore': None,
        'te_nas': None,
        'n_params': None,
        'flops': None,
        'real_acc_cifar10': None,
        'real_acc_cifar100': None,
        'real_acc_imagenet': None
    }
    
    try:
        # Obtener string de arquitectura
        results['arch_string'] = get_architecture_string(api, arch_index)
        
        # Obtener modelo
        model = get_model_from_nats_api(api, arch_index, dataset=dataset, device=device)
        
        # Adaptar modelo para espectrogramas
        model = adapt_model_for_spectrograms(model, input_channels=1, input_size=(128, 43))
        model.eval()
        
        # Preparar batch
        proxy_batch_tensor = prepare_batch(proxy_batch, device)
        
        # Calcular proxies
        # Nota: Algunos modelos pueden fallar en el forward completo debido a
        # diferencias en tamaño de entrada, pero muchos proxies solo necesitan
        # activaciones intermedias, así que intentamos calcularlos de todas formas
        try:
            proxy_results = compute_all_proxies(
                model=model,
                proxy_batch=proxy_batch,
                device=device,
                seed=seed,
                proxies_to_compute=proxies_to_compute
            )
        except RuntimeError as e:
            # Si hay error de tamaño, algunos proxies aún pueden calcularse
            # Intentamos calcular solo los proxies que no requieren forward completo
            if "size" in str(e).lower() or "dimension" in str(e).lower():
                print(f"    Advertencia: Error de tamaño en forward completo: {e}")
                print(f"    Intentando calcular proxies que no requieren output final...")
                # Proxies que pueden funcionar sin forward completo:
                # NASWOT, SynFlow pueden funcionar con activaciones intermedias
                # Params y FLOPs son estáticos
                limited_proxies = {
                    'naswot': proxies_to_compute.get('naswot', False),
                    'synflow': proxies_to_compute.get('synflow', False),
                    'fisher': False,  # Requiere output
                    'gradnorm': False,  # Requiere output
                    'jacobian': False,  # Requiere output
                    'zenscore': False,  # Requiere output
                    'te_nas': False  # Requiere output
                }
                try:
                    proxy_results = compute_all_proxies(
                        model=model,
                        proxy_batch=proxy_batch,
                        device=device,
                        seed=seed,
                        proxies_to_compute=limited_proxies
                    )
                    # Agregar None para proxies que no se pudieron calcular
                    for proxy_name in ['fisher', 'gradnorm', 'jacobian', 'zenscore', 'te_nas']:
                        if proxies_to_compute.get(proxy_name, False):
                            proxy_results[proxy_name] = None
                except Exception as e2:
                    print(f"    Error calculando proxies limitados: {e2}")
                    proxy_results = {}
            else:
                raise
        
        # Guardar resultados de proxies
        results['naswot'] = proxy_results.get('naswot', None)
        results['synflow'] = proxy_results.get('synflow', None)
        results['jacobian'] = proxy_results.get('jacobian', None)
        results['fisher'] = proxy_results.get('fisher', None)
        results['gradnorm'] = proxy_results.get('gradnorm', None)
        results['zenscore'] = proxy_results.get('zenscore', None)
        results['te_nas'] = proxy_results.get('te_nas', None)
        results['n_params'] = proxy_results.get('n_params', None)
        results['flops'] = proxy_results.get('flops', None)
        
        # Obtener accuracies reales de NATS-Bench
        try:
            results['real_acc_cifar10'] = get_accuracy_from_nats_api(
                api, arch_index, dataset='cifar10', hp=hp, metric='test-accuracy'
            )
        except Exception as e:
            print(f"  Error obteniendo accuracy CIFAR-10: {e}")
        
        try:
            results['real_acc_cifar100'] = get_accuracy_from_nats_api(
                api, arch_index, dataset='cifar100', hp=hp, metric='test-accuracy'
            )
        except Exception as e:
            print(f"  Error obteniendo accuracy CIFAR-100: {e}")
        
        try:
            results['real_acc_imagenet'] = get_accuracy_from_nats_api(
                api, arch_index, dataset='ImageNet16-120', hp=hp, metric='test-accuracy'
            )
        except Exception as e:
            print(f"  Error obteniendo accuracy ImageNet16-120: {e}")
        
        # Limpiar memoria
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
    except Exception as e:
        print(f"  Error evaluando arquitectura {arch_index}: {e}")
        import traceback
        traceback.print_exc()
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Muestrear arquitecturas de NATS-Bench y calcular proxies zero-shot"
    )
    
    parser.add_argument(
        "--n_samples",
        type=int,
        default=400,
        help="Número de arquitecturas a muestrear (default: 400)"
    )
    
    parser.add_argument(
        "--proxy_batch",
        type=str,
        default="/home/est_posgrado_estefany.moreno/MIR/NAS_project/proxy_batch.npy",
        help="Ruta al archivo proxy_batch.npy"
    )
    
    parser.add_argument(
        "--nats_path",
        type=str,
        default="/home/est_posgrado_estefany.moreno/MIR/NAS_project/NATS/NATS-tss-v1_0-3ffb9-simple",
        help="Ruta al directorio de datos de NATS-Bench TSS"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="/home/est_posgrado_estefany.moreno/MIR/NAS_project/natsbench_proxies_results.csv",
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
        "--dataset",
        type=str,
        default='cifar10',
        choices=['cifar10', 'cifar100', 'ImageNet16-120'],
        help="Dataset para obtener configuración del modelo"
    )
    
    parser.add_argument(
        "--hp",
        type=str,
        default='200',
        choices=['12', '200'],
        help="Hiperparámetro de entrenamiento (número de épocas)"
    )
    
    parser.add_argument(
        "--skip_proxies",
        type=str,
        nargs='+',
        default=[],
        choices=['naswot', 'synflow', 'jacobian', 'fisher', 'gradnorm', 'zenscore', 'te_nas'],
        help="Proxies a omitir (útil para debugging o si alguno falla)"
    )
    
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Ruta a un CSV existente para continuar desde donde se quedó"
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
    
    # Cargar API de NATS-Bench
    print("\n" + "="*60)
    print("Cargando API de NATS-Bench...")
    print("="*60)
    api = load_natsbench_api(nats_path=args.nats_path, fast_mode=True, verbose=True)
    
    # Determinar qué proxies calcular
    all_proxies = ['naswot', 'synflow', 'jacobian', 'fisher', 'gradnorm', 'zenscore', 'te_nas']
    proxies_to_compute = {
        proxy: proxy not in args.skip_proxies
        for proxy in all_proxies
    }
    
    print(f"\nProxies a calcular: {[p for p, v in proxies_to_compute.items() if v]}")
    print(f"Proxies omitidos: {[p for p, v in proxies_to_compute.items() if not v]}")
    
    # Muestrear arquitecturas
    print("\n" + "="*60)
    print(f"Muestreando {args.n_samples} arquitecturas...")
    print("="*60)
    
    # Si hay un archivo de resume, cargar índices ya evaluados
    evaluated_indices = set()
    if args.resume and os.path.exists(args.resume):
        print(f"Cargando resultados previos de: {args.resume}")
        df_existing = pd.read_csv(args.resume)
        evaluated_indices = set(df_existing['arch_id'].tolist())
        print(f"Encontradas {len(evaluated_indices)} arquitecturas ya evaluadas")
    
    sampled_indices = sample_architectures(
        api,
        n_samples=args.n_samples,
        seed=args.seed,
        exclude_indices=list(evaluated_indices)
    )
    
    print(f"Índices muestreados: {len(sampled_indices)}")
    if len(sampled_indices) <= 20:
        print(f"  {sampled_indices}")
    else:
        print(f"  Primeros 10: {sampled_indices[:10]}")
        print(f"  Últimos 10: {sampled_indices[-10:]}")
    
    # Evaluar arquitecturas
    print("\n" + "="*60)
    print("Evaluando arquitecturas...")
    print("="*60)
    
    all_results = []
    
    # Cargar resultados existentes si hay resume
    if args.resume and os.path.exists(args.resume):
        df_existing = pd.read_csv(args.resume)
        all_results = df_existing.to_dict('records')
        print(f"Cargados {len(all_results)} resultados previos")
    
    start_time = time.time()
    
    for i, arch_index in enumerate(tqdm(sampled_indices, desc="Evaluando arquitecturas")):
        # Saltar si ya fue evaluada
        if arch_index in evaluated_indices:
            continue
        
        print(f"\n[{i+1}/{len(sampled_indices)}] Evaluando arquitectura {arch_index}...")
        
        results = evaluate_architecture(
            api=api,
            arch_index=arch_index,
            proxy_batch=proxy_batch,
            device=device,
            seed=args.seed,
            dataset=args.dataset,
            hp=args.hp,
            proxies_to_compute=proxies_to_compute
        )
        
        all_results.append(results)
        
        # Guardar resultados incrementalmente (cada 10 arquitecturas)
        if (i + 1) % 10 == 0 or (i + 1) == len(sampled_indices):
            df = pd.DataFrame(all_results)
            df.to_csv(args.output, index=False)
            print(f"  Resultados guardados en: {args.output}")
            
            # Tiempo estimado
            elapsed = time.time() - start_time
            avg_time = elapsed / (i + 1)
            remaining = avg_time * (len(sampled_indices) - (i + 1))
            print(f"  Tiempo promedio por arquitectura: {avg_time:.2f}s")
            print(f"  Tiempo restante estimado: {remaining/60:.1f} minutos")
    
    # Guardar resultados finales
    print("\n" + "="*60)
    print("Guardando resultados finales...")
    print("="*60)
    
    df = pd.DataFrame(all_results)
    df.to_csv(args.output, index=False)
    
    print(f"\nResultados guardados en: {args.output}")
    print(f"Total de arquitecturas evaluadas: {len(all_results)}")
    print(f"\nResumen de resultados:")
    print(df.describe())
    
    total_time = time.time() - start_time
    print(f"\nTiempo total: {total_time/60:.2f} minutos ({total_time:.2f} segundos)")
    print(f"Tiempo promedio por arquitectura: {total_time/len(all_results):.2f} segundos")


if __name__ == "__main__":
    main()

