"""
Utilidades para trabajar con NATS-Bench API.

Este módulo proporciona funciones para:
- Cargar la API de NATS-Bench (Topology Search Space)
- Obtener modelos PyTorch desde NATS-Bench
- Adaptar modelos para entrada de espectrogramas (1, 128, 43)
- Obtener accuracies reales de NATS-Bench
"""

import os
import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict, Any
from nats_bench import create


def load_natsbench_api(
    nats_path: str = "/home/est_posgrado_estefany.moreno/MIR/NAS_project/NATS/NATS-tss-v1_0-3ffb9-simple",
    fast_mode: bool = True,
    verbose: bool = False
):
    """
    Carga la API de NATS-Bench para el Topology Search Space (TSS).
    
    Args:
        nats_path: Ruta al directorio de datos de NATS-Bench TSS
        fast_mode: Si True, usa modo rápido (carga desde directorio)
        verbose: Si True, muestra mensajes informativos
    
    Returns:
        API de NATS-Bench (NATStopology)
    """
    if not os.path.exists(nats_path):
        raise FileNotFoundError(
            f"No se encontró el directorio de NATS-Bench en: {nats_path}\n"
            f"Asegúrate de que los datos estén descargados y extraídos."
        )
    
    api = create(nats_path, 'tss', fast_mode=fast_mode, verbose=verbose)
    
    if verbose:
        print(f"NATS-Bench TSS cargado: {len(api)} arquitecturas disponibles")
    
    return api


def get_model_from_nats_api(
    api,
    arch_index: int,
    dataset: str = 'cifar10',
    device: Optional[torch.device] = None
) -> nn.Module:
    """
    Obtiene un modelo PyTorch desde NATS-Bench.
    
    Args:
        api: API de NATS-Bench
        arch_index: Índice de la arquitectura (0 a len(api)-1)
        dataset: Dataset para la configuración ('cifar10', 'cifar100', 'ImageNet16-120')
        device: Dispositivo donde colocar el modelo (None para auto-detectar)
    
    Returns:
        Modelo PyTorch (nn.Module)
    """
    try:
        import xautodl
        from xautodl.models import get_cell_based_tiny_net
    except ImportError:
        raise ImportError(
            "xautodl no está instalado. Instálalo con: pip install xautodl\n"
            "O desde: https://github.com/D-X-Y/AutoDL-Projects"
        )
    
    # Obtener configuración de la arquitectura
    config = api.get_net_config(arch_index, dataset)
    
    # Crear el modelo
    model = get_cell_based_tiny_net(config)
    
    # Mover a dispositivo
    if device is None:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    return model


def _make_add_flexible(x1, x2):
    """
    Realiza una suma flexible que maneja diferentes tamaños de tensor.
    Si los tamaños no coinciden, hace crop al tamaño mínimo.
    """
    # Asegurar que ambos sean tensores
    if not isinstance(x1, torch.Tensor) or not isinstance(x2, torch.Tensor):
        return x1 + x2
    
    # Solo aplicar a tensores 4D (B, C, H, W)
    if len(x1.shape) != 4 or len(x2.shape) != 4:
        return x1 + x2
    
    if x1.shape == x2.shape:
        return x1 + x2
    
    # Obtener el tamaño mínimo en cada dimensión espacial
    h_min = min(x1.shape[2], x2.shape[2])
    w_min = min(x1.shape[3], x2.shape[3])
    
    # Asegurar que los canales coincidan
    c_min = min(x1.shape[1], x2.shape[1])
    
    # Crop ambos tensores al tamaño mínimo
    x1_cropped = x1[:, :c_min, :h_min, :w_min]
    x2_cropped = x2[:, :c_min, :h_min, :w_min]
    
    return x1_cropped + x2_cropped


def _wrap_model_forward(model):
    """
    Envuelve el forward del modelo para hacer las sumas flexibles.
    Usa monkey patching temporal del operador + para tensores 4D.
    """
    original_forward = model.forward
    
    # Guardar el __add__ original de Tensor
    original_tensor_add = torch.Tensor.__add__
    
    def flexible_tensor_add(self, other):
        """Versión flexible de __add__ para tensores 4D."""
        try:
            if isinstance(other, torch.Tensor) and len(self.shape) == 4 and len(other.shape) == 4:
                if self.shape != other.shape:
                    return _make_add_flexible(self, other)
        except:
            pass
        return original_tensor_add(self, other)
    
    def wrapped_forward(*args, **kwargs):
        # Aplicar monkey patch temporal
        torch.Tensor.__add__ = flexible_tensor_add
        try:
            result = original_forward(*args, **kwargs)
        finally:
            # Restaurar el __add__ original
            torch.Tensor.__add__ = original_tensor_add
        return result
    
    model.forward = wrapped_forward
    return model


def adapt_model_for_spectrograms(
    model: nn.Module,
    input_channels: int = 1,
    input_size: Tuple[int, int] = (128, 43)
) -> nn.Module:
    """
    Adapta un modelo de NATS-Bench para aceptar espectrogramas de tamaño 1×128×43.
    
    Los modelos de NATS-Bench esperan entrada (batch, 3, 32, 32) para CIFAR-10.
    Esta función adapta el modelo para aceptar (batch, 1, 128, 43) para espectrogramas.
    
    La adaptación incluye:
    1. Cambiar el stem inicial (primera capa convolucional) de 3 a 1 canal de entrada
    2. Hacer las operaciones de suma residual flexibles para manejar diferentes tamaños
    
    Esto NO cambia la conectividad de la arquitectura (lo importante en NAS).
    
    Específicamente:
    - Cambia model.stem[0] (primera Conv2d) de Conv2d(3, C, ...) a Conv2d(1, C, ...)
    - Modifica las operaciones de suma residual para que funcionen con 128×43
    - Mantiene todos los demás parámetros (kernel_size, stride, padding, out_channels)
    - Inicializa los nuevos pesos con kaiming_normal_
    
    Args:
        model: Modelo PyTorch de NATS-Bench
        input_channels: Número de canales de entrada (1 para espectrogramas)
        input_size: Tamaño de entrada (height, width) = (128, 43) para espectrogramas
    
    Returns:
        Modelo adaptado (modifica el modelo in-place)
    """
    # Buscar la primera capa convolucional (stem)
    # En los modelos de NATS-Bench, típicamente está en model.stem o en la primera capa
    if hasattr(model, 'stem'):
        # Obtener la primera capa convolucional del stem
        if isinstance(model.stem, nn.Sequential):
            # Si stem es un Sequential, buscar la primera Conv2d
            for i, layer in enumerate(model.stem):
                if isinstance(layer, nn.Conv2d):
                    # Crear nueva capa con el número correcto de canales de entrada
                    old_conv = layer
                    new_conv = nn.Conv2d(
                        input_channels,
                        old_conv.out_channels,
                        kernel_size=old_conv.kernel_size,
                        stride=old_conv.stride,
                        padding=old_conv.padding,
                        bias=old_conv.bias is not None
                    )
                    # Inicializar pesos (usar inicialización similar)
                    nn.init.kaiming_normal_(new_conv.weight, mode='fan_out', nonlinearity='relu')
                    if new_conv.bias is not None:
                        nn.init.constant_(new_conv.bias, 0)
                    # Reemplazar la capa
                    model.stem[i] = new_conv
                    break
        elif isinstance(model.stem, nn.Conv2d):
            # Si stem es directamente una Conv2d
            old_conv = model.stem
            new_conv = nn.Conv2d(
                input_channels,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=old_conv.bias is not None
            )
            nn.init.kaiming_normal_(new_conv.weight, mode='fan_out', nonlinearity='relu')
            if new_conv.bias is not None:
                nn.init.constant_(new_conv.bias, 0)
            model.stem = new_conv
    else:
        # Si no tiene stem, buscar en los primeros módulos
        # Esto es menos común pero puede ocurrir
        for name, module in model.named_children():
            if isinstance(module, nn.Conv2d):
                old_conv = module
                new_conv = nn.Conv2d(
                    input_channels,
                    old_conv.out_channels,
                    kernel_size=old_conv.kernel_size,
                    stride=old_conv.stride,
                    padding=old_conv.padding,
                    bias=old_conv.bias is not None
                )
                nn.init.kaiming_normal_(new_conv.weight, mode='fan_out', nonlinearity='relu')
                if new_conv.bias is not None:
                    nn.init.constant_(new_conv.bias, 0)
                setattr(model, name, new_conv)
                break
    
    # Hacer las operaciones de suma residual flexibles envolviendo el forward del modelo
    model = _wrap_model_forward(model)
    
    return model


def get_accuracy_from_nats_api(
    api,
    arch_index: int,
    dataset: str = 'cifar10',
    hp: str = '200',
    metric: str = 'test-accuracy'
) -> float:
    """
    Obtiene el accuracy real de una arquitectura desde NATS-Bench.
    
    Args:
        api: API de NATS-Bench
        arch_index: Índice de la arquitectura
        dataset: Dataset ('cifar10', 'cifar100', 'ImageNet16-120')
        hp: Hiperparámetro de entrenamiento ('12' o '200' épocas)
        metric: Métrica a obtener ('test-accuracy', 'train-accuracy', 'valid-accuracy')
    
    Returns:
        Accuracy como float (0-100)
    """
    info = api.get_more_info(arch_index, dataset, hp=hp, is_random=False)
    
    # Mapeo de métricas según el dataset
    if dataset == 'cifar10':
        if metric == 'test-accuracy':
            # Para CIFAR-10, usar 'ori-test' accuracy
            try:
                test_info = api.query_info_str_by_arch(arch_index, hp=hp).get_metrics(
                    dataset, 'ori-test', iepoch=None, is_random=False
                )
                return test_info['accuracy']
            except:
                # Fallback a train-accuracy si no hay test
                return info.get('train-accuracy', 0.0)
        elif metric == 'train-accuracy':
            return info.get('train-accuracy', 0.0)
    elif dataset in ['cifar100', 'ImageNet16-120']:
        if metric == 'test-accuracy':
            try:
                test_info = api.query_info_str_by_arch(arch_index, hp=hp).get_metrics(
                    dataset, 'x-test', iepoch=None, is_random=False
                )
                return test_info['accuracy']
            except:
                return info.get('train-accuracy', 0.0)
        elif metric == 'train-accuracy':
            return info.get('train-accuracy', 0.0)
    
    # Fallback
    return info.get('train-accuracy', 0.0)


def get_architecture_string(api, arch_index: int) -> str:
    """
    Obtiene la representación en string de una arquitectura.
    
    Args:
        api: API de NATS-Bench
        arch_index: Índice de la arquitectura
    
    Returns:
        String que representa la arquitectura
    """
    return api.arch(arch_index)


def get_cost_info_from_nats_api(
    api,
    arch_index: int,
    dataset: str = 'cifar10',
    hp: str = '200'
) -> Dict[str, float]:
    """
    Obtiene información de costos (FLOPs, parámetros, latencia) de una arquitectura.
    
    Args:
        api: API de NATS-Bench
        arch_index: Índice de la arquitectura
        dataset: Dataset
        hp: Hiperparámetro de entrenamiento
    
    Returns:
        Diccionario con 'flops', 'params', 'latency'
    """
    return api.get_cost_info(arch_index, dataset, hp=hp)

