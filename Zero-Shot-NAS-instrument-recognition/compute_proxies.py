"""
Script para calcular proxies zero-shot sobre arquitecturas de deep learning.

Este módulo implementa varias métricas zero-shot (NASWOT, SynFlow, ZenScore, etc.)
que permiten estimar el desempeño de una arquitectura sin necesidad de entrenarla.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time
from typing import Tuple, Optional, Dict, Any
from contextlib import contextmanager


def set_seed(seed: int):
    """Fija la semilla para reproducibilidad."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def get_device(device: Optional[str] = None) -> torch.device:
    """
    Obtiene el dispositivo (GPU si está disponible, sino CPU).
    
    Args:
        device: dispositivo específico (ej: 'cuda:0') o None para auto-detectar
    
    Returns:
        torch.device
    """
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device('cuda:0')
    return torch.device('cpu')


def prepare_batch(batch: np.ndarray, device: torch.device) -> torch.Tensor:
    """
    Prepara el batch para el modelo: convierte a tensor y mueve a dispositivo.
    
    Args:
        batch: array numpy con forma (M, 1, 128, 43)
        device: dispositivo destino
    
    Returns:
        Tensor de PyTorch en el dispositivo especificado
    """
    if isinstance(batch, np.ndarray):
        batch = torch.from_numpy(batch).float()
    batch = batch.to(device)
    return batch


def extract_logits(output: Any) -> torch.Tensor:
    """
    Extrae el tensor de logits de la salida del modelo.
    
    Algunos modelos pueden devolver una tupla (logits, features) o solo logits.
    Esta función maneja ambos casos.
    
    Args:
        output: Salida del modelo (puede ser Tensor o tupla)
    
    Returns:
        Tensor de logits
    """
    if isinstance(output, tuple):
        # Si es tupla, tomar el primer elemento (logits)
        return output[0]
    elif isinstance(output, torch.Tensor):
        return output
    else:
        raise TypeError(f"Tipo de salida no soportado: {type(output)}")


def get_activations(model: nn.Module, x: torch.Tensor, 
                   layer_types: Tuple = (nn.ReLU,)) -> torch.Tensor:
    """
    Extrae activaciones de capas específicas del modelo.
    
    Args:
        model: modelo PyTorch
        x: tensor de entrada
        layer_types: tipos de capas de las que extraer activaciones
    
    Returns:
        Tensor con activaciones aplanadas
    """
    activations = []
    
    def hook_fn(module, input, output):
        if isinstance(module, layer_types):
            activations.append(output.detach())
    
    hooks = []
    for module in model.modules():
        if isinstance(module, layer_types):
            hooks.append(module.register_forward_hook(hook_fn))
    
    try:
        with torch.no_grad():
            _ = model(x)
    finally:
        for hook in hooks:
            hook.remove()
    
    if len(activations) == 0:
        return torch.tensor(0.0, device=x.device)
    
    # Concatenar todas las activaciones y aplanar
    all_acts = torch.cat([act.flatten(1) for act in activations], dim=1)
    return all_acts


def compute_naswot(model: nn.Module, proxy_batch: torch.Tensor, 
                  device: torch.device, eps: float = 1e-8) -> float:
    """
    Calcula el score NASWOT (Neural Architecture Search Without Training).
    
    NASWOT mide la diversidad de activaciones usando el determinante de la
    matriz kernel de activaciones ReLU/LeakyReLU.
    
    Args:
        model: modelo PyTorch (debe estar en modo eval)
        proxy_batch: batch de entrada con forma (M, 1, 128, 43)
        device: dispositivo donde ejecutar
        eps: valor pequeño para estabilidad numérica
    
    Returns:
        Score NASWOT (log determinante de matriz kernel)
    """
    model.eval()
    proxy_batch = prepare_batch(proxy_batch, device)
    
    with torch.no_grad():
        # Extraer activaciones de capas ReLU, LeakyReLU y GELU
        # Diferentes modelos usan diferentes activaciones:
        # - ReLU: ResNet18, CNN-small
        # - LeakyReLU: Han16, Han16HalfClass
        # - GELU: ViT-tiny
        activations = get_activations(model, proxy_batch, layer_types=(nn.ReLU, nn.LeakyReLU, nn.GELU))
        
        if activations.numel() == 0:
            return 0.0
        
        # Aplanar: (M, features) -> (M, total_features)
        A = activations  # Shape: (M, features)
        
        # Calcular matriz kernel: K = A @ A.T
        K = torch.mm(A, A.t())  # Shape: (M, M)
        
        # Agregar eps a la diagonal para estabilidad
        K = K + eps * torch.eye(K.size(0), device=K.device)
        
        # Calcular log determinante
        try:
            logdet = torch.logdet(K)
            if torch.isnan(logdet) or torch.isinf(logdet):
                # Alternativa: usar suma de valores singulares
                _, s, _ = torch.svd(K)
                logdet = torch.log(s.sum() + eps)
        except:
            # Si falla, usar suma de valores singulares
            _, s, _ = torch.svd(K)
            logdet = torch.log(s.sum() + eps)
        
        return logdet.item()


def compute_synflow(model: nn.Module, proxy_batch: torch.Tensor,
                   device: torch.device) -> float:
    """
    Calcula el score SynFlow (Synthetic Gradient Flow).
    
    SynFlow mide la importancia de los parámetros usando un backward pass
    con entrada de unos y salida de unos.
    
    Args:
        model: modelo PyTorch
        proxy_batch: batch de entrada con forma (M, 1, 128, 43)
        device: dispositivo donde ejecutar
    
    Returns:
        Score SynFlow (suma de importancia de parámetros)
    """
    model.train()
    proxy_batch = prepare_batch(proxy_batch, device)
    
    # Usar solo la primera muestra para SynFlow
    x = proxy_batch[0:1]
    
    # Crear entrada de unos
    x = torch.ones_like(x)
    
    # Forward pass
    output = model(x)
    # Extraer logits si el modelo devuelve una tupla
    output = extract_logits(output)
    
    # Crear target de unos (mismo tamaño que output)
    target = torch.ones_like(output)
    
    # Calcular pérdida (element-wise product)
    loss = (output * target).sum()
    
    # Backward pass
    model.zero_grad()
    loss.backward()
    
    # Calcular SynFlow: suma de |param * grad| para todos los parámetros
    synflow_score = 0.0
    for param in model.parameters():
        if param.grad is not None:
            synflow_score += (param.data * param.grad).abs().sum().item()
    
    return synflow_score


def compute_jacobian_norm(model: nn.Module, proxy_batch: torch.Tensor,
                         device: torch.device, n_samples: int = 64) -> float:
    """
    Calcula la norma de Frobenius del Jacobiano.
    
    Mide la sensibilidad del modelo a cambios en la entrada.
    Costoso computacionalmente, por lo que usa solo n_samples.
    
    Args:
        model: modelo PyTorch
        proxy_batch: batch de entrada con forma (M, 1, 128, 43)
        device: dispositivo donde ejecutar
        n_samples: número de muestras a usar (reducir para ahorrar memoria)
    
    Returns:
        Norma de Frobenius del Jacobiano
    """
    model.eval()
    proxy_batch = prepare_batch(proxy_batch, device)
    
    # Usar solo n_samples para reducir coste
    x = proxy_batch[:n_samples]
    x.requires_grad_(True)
    
    # Forward pass
    output = model(x)
    # Extraer logits si el modelo devuelve una tupla
    output = extract_logits(output)
    
    # Sumar todas las salidas
    output_sum = output.sum()
    
    # Calcular gradientes respecto a la entrada
    model.zero_grad()
    output_sum.backward()
    
    # Calcular norma de Frobenius del Jacobiano
    if x.grad is not None:
        jacobian_norm = x.grad.norm('fro').item()
    else:
        jacobian_norm = 0.0
    
    return jacobian_norm


def compute_fisher(model: nn.Module, proxy_batch: torch.Tensor,
                  device: torch.device, n_classes: int = 11) -> float:
    """
    Calcula una aproximación del score Fisher (diagonal Fisher information).
    
    Usa pseudo-etiquetas aleatorias para calcular la varianza de los gradientes.
    
    Args:
        model: modelo PyTorch
        proxy_batch: batch de entrada con forma (M, 1, 128, 43)
        device: dispositivo donde ejecutar
        n_classes: número de clases (para generar pseudo-etiquetas)
    
    Returns:
        Score Fisher aproximado
    """
    model.train()
    proxy_batch = prepare_batch(proxy_batch, device)
    
    # Usar sub-batch para reducir coste
    x = proxy_batch[:64]
    batch_size = x.size(0)
    
    # Generar pseudo-etiquetas aleatorias
    pseudo_labels = torch.randint(0, n_classes, (batch_size,), device=device)
    
    # Forward pass
    output = model(x)
    # Extraer logits si el modelo devuelve una tupla
    output = extract_logits(output)
    
    # Calcular pérdida
    criterion = nn.CrossEntropyLoss()
    loss = criterion(output, pseudo_labels)
    
    # Backward pass
    model.zero_grad()
    loss.backward()
    
    # Calcular Fisher: suma de gradientes al cuadrado
    fisher_score = 0.0
    for param in model.parameters():
        if param.grad is not None:
            fisher_score += (param.grad ** 2).sum().item()
    
    return fisher_score


def compute_gradnorm(model: nn.Module, proxy_batch: torch.Tensor,
                     device: torch.device, n_classes: int = 11) -> float:
    """
    Calcula la norma de los gradientes.
    
    Mide la magnitud de los gradientes respecto a una pérdida con pseudo-etiquetas.
    
    Args:
        model: modelo PyTorch
        proxy_batch: batch de entrada con forma (M, 1, 128, 43)
        device: dispositivo donde ejecutar
        n_classes: número de clases (para generar pseudo-etiquetas)
    
    Returns:
        Norma de los gradientes
    """
    model.train()
    proxy_batch = prepare_batch(proxy_batch, device)
    
    # Usar sub-batch
    x = proxy_batch[:64]
    batch_size = x.size(0)
    
    # Generar pseudo-etiquetas
    pseudo_labels = torch.randint(0, n_classes, (batch_size,), device=device)
    
    # Forward pass
    output = model(x)
    # Extraer logits si el modelo devuelve una tupla
    output = extract_logits(output)
    
    # Calcular pérdida
    criterion = nn.CrossEntropyLoss()
    loss = criterion(output, pseudo_labels)
    
    # Backward pass
    model.zero_grad()
    loss.backward()
    
    # Calcular norma de gradientes
    grad_norm = 0.0
    for param in model.parameters():
        if param.grad is not None:
            grad_norm += param.grad.norm(2).item() ** 2
    
    grad_norm = np.sqrt(grad_norm)
    return grad_norm


def compute_zenscore(model: nn.Module, proxy_batch: torch.Tensor,
                    device: torch.device, n_samples: int = 64,
                    noise_std: float = 0.01, n_noise_samples: int = 10) -> float:
    """
    Calcula una aproximación del ZenScore.
    
    ZenScore mide la sensibilidad del modelo añadiendo ruido gaussiano a la entrada
    y midiendo la varianza de las salidas.
    
    Args:
        model: modelo PyTorch
        proxy_batch: batch de entrada con forma (M, 1, 128, 43)
        device: dispositivo donde ejecutar
        n_samples: número de muestras a usar
        noise_std: desviación estándar del ruido gaussiano
        n_noise_samples: número de muestras de ruido por entrada
    
    Returns:
        Score Zen aproximado
    """
    model.eval()
    proxy_batch = prepare_batch(proxy_batch, device)
    
    # Usar sub-batch
    x = proxy_batch[:n_samples]
    
    variances = []
    
    with torch.no_grad():
        for i in range(x.size(0)):
            sample = x[i:i+1]  # (1, 1, 128, 43)
            outputs = []
            
            # Generar múltiples versiones con ruido
            for _ in range(n_noise_samples):
                noise = torch.randn_like(sample) * noise_std
                noisy_input = sample + noise
                output = model(noisy_input)
                # Extraer logits si el modelo devuelve una tupla
                output = extract_logits(output)
                outputs.append(output)
            
            # Apilar y calcular varianza
            outputs_stack = torch.cat(outputs, dim=0)  # (n_noise_samples, n_classes)
            var = outputs_stack.var(dim=0).mean().item()
            variances.append(var)
    
    # Promediar varianzas
    zenscore = np.mean(variances)
    return zenscore


def compute_te_nas_score(model: nn.Module, proxy_batch: torch.Tensor,
                        device: torch.device) -> float:
    """
    Calcula el score TE-NAS (Training-free Efficient Neural Architecture Search).
    
    TE-NAS combina sensibilidad (usando gradientes) con eficiencia computacional.
    Premia arquitecturas ligeras pero efectivas.
    
    Args:
        model: modelo PyTorch
        proxy_batch: batch de entrada con forma (M, 1, 128, 43)
        device: dispositivo donde ejecutar
    
    Returns:
        Score TE-NAS
    """
    model.train()
    proxy_batch = prepare_batch(proxy_batch, device)
    
    # Usar solo una muestra
    x = proxy_batch[0:1]
    x.requires_grad_(True)
    
    # Forward pass
    output = model(x)
    # Extraer logits si el modelo devuelve una tupla
    output = extract_logits(output)
    
    # Calcular sensibilidad: norma del gradiente de la salida respecto a la entrada
    output_sum = output.sum()
    model.zero_grad()
    output_sum.backward()
    
    if x.grad is not None:
        sensitivity = x.grad.norm('fro').item()
    else:
        sensitivity = 0.0
    
    # Calcular número de parámetros (eficiencia)
    n_params = sum(p.numel() for p in model.parameters())
    
    # TE-NAS score: sensibilidad normalizada por número de parámetros
    # Usar log para evitar valores extremos
    if n_params > 0:
        te_nas_score = sensitivity / (np.log(n_params + 1) + 1e-8)
    else:
        te_nas_score = 0.0
    
    return te_nas_score


def count_parameters(model: nn.Module) -> int:
    """Cuenta el número total de parámetros del modelo."""
    return sum(p.numel() for p in model.parameters())


def estimate_flops(model: nn.Module, input_shape: Tuple[int, ...] = (1, 128, 43)) -> int:
    """
    Estima el número de FLOPs (Floating Point Operations) del modelo.
    
    Esta es una estimación aproximada basada en las operaciones principales.
    
    Args:
        model: modelo PyTorch
        input_shape: forma de la entrada (C, H, W)
    
    Returns:
        Número estimado de FLOPs
    """
    # Esta es una estimación simplificada
    # Para una estimación más precisa, usar herramientas como fvcore o thop
    flops = 0
    
    # Obtener el dispositivo del modelo
    device = next(model.parameters()).device
    x = torch.randn(1, *input_shape).to(device)
    
    def count_conv_flops(module, input, output):
        nonlocal flops
        # Conv2d: kernel_size * kernel_size * in_channels * out_channels * output_h * output_w
        if isinstance(module, nn.Conv2d):
            # Manejar tuplas en output
            if isinstance(output, tuple):
                output = output[0]
            if isinstance(output, torch.Tensor):
                kernel_ops = module.kernel_size[0] * module.kernel_size[1] * module.in_channels
                output_elements = output.numel()
                flops += kernel_ops * module.out_channels * output_elements
    
    def count_linear_flops(module, input, output):
        nonlocal flops
        # Linear: in_features * out_features
        if isinstance(module, nn.Linear):
            flops += module.in_features * module.out_features
    
    hooks = []
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(count_conv_flops))
        elif isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(count_linear_flops))
    
    try:
        model.eval()
        with torch.no_grad():
            output = model(x)
            # Extraer logits si el modelo devuelve una tupla (para asegurar que el forward se complete)
            _ = extract_logits(output)
    except Exception as e:
        # Si falla, devolver 0 (ya está inicializado)
        pass
    finally:
        for hook in hooks:
            hook.remove()
    
    return flops


def compute_all_proxies(model: nn.Module, proxy_batch: np.ndarray,
                       device: torch.device, seed: int = 42,
                       proxies_to_compute: Optional[Dict[str, bool]] = None) -> Dict[str, float]:
    """
    Calcula todos los proxies zero-shot para un modelo.
    
    Args:
        model: modelo PyTorch
        proxy_batch: batch numpy con forma (M, 1, 128, 43)
        device: dispositivo donde ejecutar
        seed: semilla para reproducibilidad
        proxies_to_compute: diccionario indicando qué proxies calcular
                          (None = calcular todos)
    
    Returns:
        Diccionario con scores de cada proxy calculado
    """
    if proxies_to_compute is None:
        proxies_to_compute = {
            'naswot': True,
            'synflow': True,
            'jacobian': True,
            'fisher': True,
            'gradnorm': True,
            'zenscore': True,
            'te_nas': True
        }
    
    # Fijar semilla antes de instanciar/calcular
    set_seed(seed)
    
    results = {}
    
    # Mover modelo a dispositivo
    model = model.to(device)
    
    # Calcular proxies según configuración
    if proxies_to_compute.get('naswot', False):
        try:
            results['naswot'] = compute_naswot(model, proxy_batch, device)
        except Exception as e:
            print(f"Error calculando NASWOT: {e}")
            results['naswot'] = 0.0
    
    if proxies_to_compute.get('synflow', False):
        try:
            set_seed(seed)
            results['synflow'] = compute_synflow(model, proxy_batch, device)
        except Exception as e:
            print(f"Error calculando SynFlow: {e}")
            results['synflow'] = 0.0
    
    if proxies_to_compute.get('jacobian', False):
        try:
            set_seed(seed)
            results['jacobian'] = compute_jacobian_norm(model, proxy_batch, device)
        except Exception as e:
            print(f"Error calculando Jacobian: {e}")
            results['jacobian'] = 0.0
    
    if proxies_to_compute.get('fisher', False):
        try:
            set_seed(seed)
            results['fisher'] = compute_fisher(model, proxy_batch, device)
        except Exception as e:
            print(f"Error calculando Fisher: {e}")
            results['fisher'] = 0.0
    
    if proxies_to_compute.get('gradnorm', False):
        try:
            set_seed(seed)
            results['gradnorm'] = compute_gradnorm(model, proxy_batch, device)
        except Exception as e:
            print(f"Error calculando GradNorm: {e}")
            results['gradnorm'] = 0.0
    
    if proxies_to_compute.get('zenscore', False):
        try:
            set_seed(seed)
            results['zenscore'] = compute_zenscore(model, proxy_batch, device)
        except Exception as e:
            print(f"Error calculando ZenScore: {e}")
            results['zenscore'] = 0.0
    
    if proxies_to_compute.get('te_nas', False):
        try:
            set_seed(seed)
            results['te_nas'] = compute_te_nas_score(model, proxy_batch, device)
        except Exception as e:
            print(f"Error calculando TE-NAS: {e}")
            results['te_nas'] = 0.0
    
    # Información adicional
    results['n_params'] = count_parameters(model)
    try:
        results['flops'] = estimate_flops(model, input_shape=(1, 128, 43))
    except:
        results['flops'] = 0
    
    return results


if __name__ == "__main__":
    # Ejemplo de uso
    import argparse
    
    parser = argparse.ArgumentParser(description="Calcular proxies zero-shot")
    parser.add_argument("--proxy_batch", type=str, required=True,
                       help="Path al archivo proxy_batch.npy")
    parser.add_argument("--device", type=str, default=None,
                       help="Dispositivo (cuda:0, cpu, etc.)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Semilla para reproducibilidad")
    
    args = parser.parse_args()
    
    # Cargar batch
    proxy_batch = np.load(args.proxy_batch)
    device = get_device(args.device)
    
    print(f"Proxy batch shape: {proxy_batch.shape}")
    print(f"Device: {device}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

