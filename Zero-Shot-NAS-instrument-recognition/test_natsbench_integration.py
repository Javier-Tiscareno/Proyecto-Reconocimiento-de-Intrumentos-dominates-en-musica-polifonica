"""
Script de prueba rápida para verificar la integración con NATS-Bench.

Este script verifica que:
1. NATS-Bench API se carga correctamente
2. Se puede obtener un modelo desde NATS-Bench
3. El modelo se adapta correctamente para espectrogramas
4. El modelo puede procesar el proxy batch
"""

import sys
import torch
import numpy as np
from pathlib import Path

# Agregar el directorio del proyecto al path
project_dir = Path(__file__).parent
sys.path.insert(0, str(project_dir))

from natsbench_utils import (
    load_natsbench_api,
    get_model_from_nats_api,
    adapt_model_for_spectrograms,
    get_accuracy_from_nats_api
)
from compute_proxies import get_device, prepare_batch


def test_natsbench_integration():
    """Prueba la integración completa con NATS-Bench."""
    
    print("="*60)
    print("Prueba de integración con NATS-Bench")
    print("="*60)
    
    # 1. Cargar API
    print("\n1. Cargando API de NATS-Bench...")
    nats_path = "/home/est_posgrado_estefany.moreno/MIR/NAS_project/NATS/NATS-tss-v1_0-3ffb9-simple"
    try:
        api = load_natsbench_api(nats_path=nats_path, fast_mode=True, verbose=True)
        print(f"   OK: API cargada con {len(api)} arquitecturas")
    except Exception as e:
        print(f"   ERROR: {e}")
        return False
    
    # 2. Obtener modelo
    print("\n2. Obteniendo modelo de arquitectura índice 0...")
    device = get_device()
    try:
        model = get_model_from_nats_api(api, arch_index=0, dataset='cifar10', device=device)
        print(f"   OK: Modelo obtenido y movido a {device}")
        print(f"   Tipo: {type(model).__name__}")
    except Exception as e:
        print(f"   ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 3. Verificar estructura del stem
    print("\n3. Verificando estructura del stem...")
    if hasattr(model, 'stem'):
        print(f"   OK: Modelo tiene atributo 'stem'")
        print(f"   Tipo de stem: {type(model.stem)}")
        if isinstance(model.stem, torch.nn.Sequential):
            print(f"   Primer elemento del stem: {type(model.stem[0])}")
            if isinstance(model.stem[0], torch.nn.Conv2d):
                print(f"   Conv2d original: in_channels={model.stem[0].in_channels}, "
                      f"out_channels={model.stem[0].out_channels}")
        elif isinstance(model.stem, torch.nn.Conv2d):
            print(f"   Conv2d original: in_channels={model.stem.in_channels}, "
                  f"out_channels={model.stem.out_channels}")
    else:
        print("   ADVERTENCIA: Modelo no tiene atributo 'stem'")
        print("   Buscando primera capa convolucional...")
        for name, module in model.named_children():
            if isinstance(module, torch.nn.Conv2d):
                print(f"   Encontrado: {name} - Conv2d con in_channels={module.in_channels}")
                break
    
    # 4. Adaptar modelo
    print("\n4. Adaptando modelo para espectrogramas (1 canal)...")
    try:
        model = adapt_model_for_spectrograms(model, input_channels=1, input_size=(128, 43))
        print("   OK: Modelo adaptado")
        
        # Verificar que la adaptación funcionó
        if hasattr(model, 'stem'):
            if isinstance(model.stem, torch.nn.Sequential):
                if isinstance(model.stem[0], torch.nn.Conv2d):
                    print(f"   Conv2d adaptado: in_channels={model.stem[0].in_channels}, "
                          f"out_channels={model.stem[0].out_channels}")
            elif isinstance(model.stem, torch.nn.Conv2d):
                print(f"   Conv2d adaptado: in_channels={model.stem.in_channels}, "
                      f"out_channels={model.stem.out_channels}")
    except Exception as e:
        print(f"   ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 5. Probar con proxy batch simulado
    print("\n5. Probando forward pass con batch simulado...")
    try:
        # Crear batch simulado (2 muestras)
        test_batch = np.random.randn(2, 1, 128, 43).astype(np.float32)
        test_batch_tensor = prepare_batch(test_batch, device)
        
        model.eval()
        with torch.no_grad():
            output = model(test_batch_tensor)
        
        print(f"   OK: Forward pass exitoso")
        print(f"   Input shape: {test_batch_tensor.shape}")
        print(f"   Output shape: {output.shape}")
    except Exception as e:
        print(f"   ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 6. Obtener accuracy real
    print("\n6. Obteniendo accuracy real de NATS-Bench...")
    try:
        acc_cifar10 = get_accuracy_from_nats_api(api, arch_index=0, dataset='cifar10', hp='200', metric='test-accuracy')
        print(f"   OK: Accuracy CIFAR-10 (200 épocas) = {acc_cifar10:.2f}%")
    except Exception as e:
        print(f"   ADVERTENCIA: No se pudo obtener accuracy: {e}")
    
    print("\n" + "="*60)
    print("Todas las pruebas pasaron exitosamente!")
    print("="*60)
    return True


if __name__ == "__main__":
    success = test_natsbench_integration()
    sys.exit(0 if success else 1)

