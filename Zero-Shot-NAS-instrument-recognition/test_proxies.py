"""
Script de prueba para verificar que las funciones de proxies funcionan correctamente.

Este script crea un modelo simple de prueba y calcula todos los proxies.
"""

import torch
import torch.nn as nn
import numpy as np
import sys
from pathlib import Path

# Importar funciones de proxies
from compute_proxies import (
    get_device, prepare_batch, set_seed,
    compute_naswot, compute_synflow, compute_jacobian_norm,
    compute_fisher, compute_gradnorm, compute_zenscore,
    compute_te_nas_score, compute_all_proxies,
    count_parameters, estimate_flops
)


class SimpleTestModel(nn.Module):
    """Modelo simple de prueba para verificar proxies."""
    
    def __init__(self, n_classes=11):
        super(SimpleTestModel, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.MaxPool2d(2)
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.MaxPool2d(2)
        
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool3 = nn.MaxPool2d(2)
        
        # Calcular tamaño después de pooling
        # Input: (1, 128, 43)
        # Después de 3 pools de 2x2: (1, 16, 5) aproximadamente
        self.fc1 = nn.Linear(64 * 16 * 5, 256)
        self.fc2 = nn.Linear(256, n_classes)
    
    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def test_proxies():
    """Prueba todas las funciones de proxies con un modelo simple."""
    
    print("=" * 60)
    print("PRUEBA DE FUNCIONES DE PROXIES ZERO-SHOT")
    print("=" * 60)
    
    # Configuración
    BASE_DIR = Path("/home/est_posgrado_estefany.moreno/MIR/NAS_project")
    proxy_batch_path = BASE_DIR / "proxy_batch.npy"
    
    # Verificar que existe el proxy batch
    if not proxy_batch_path.exists():
        print(f"ERROR: No se encuentra {proxy_batch_path}")
        print("Ejecuta primero proxy_batch.py para crear el batch")
        return False
    
    # Cargar proxy batch
    print(f"\n1. Cargando proxy batch desde {proxy_batch_path}")
    proxy_batch = np.load(proxy_batch_path)
    print(f"   Shape: {proxy_batch.shape}")
    print(f"   Dtype: {proxy_batch.dtype}")
    
    # Obtener dispositivo
    device = get_device()
    print(f"\n2. Dispositivo: {device}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memoria GPU: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("   WARNING: No hay GPU disponible, usando CPU (será más lento)")
    
    # Crear modelo de prueba
    print(f"\n3. Creando modelo de prueba")
    set_seed(42)
    model = SimpleTestModel(n_classes=11)
    model = model.to(device)
    
    n_params = count_parameters(model)
    print(f"   Parámetros: {n_params:,}")
    
    try:
        flops = estimate_flops(model, input_shape=(1, 128, 43))
        print(f"   FLOPs estimados: {flops:,}")
    except Exception as e:
        print(f"   WARNING: No se pudo estimar FLOPs: {e}")
        flops = 0
    
    # Probar cada proxy individualmente
    print(f"\n4. Probando proxies individuales")
    print("-" * 60)
    
    results = {}
    
    # NASWOT
    print("   Calculando NASWOT...", end=" ", flush=True)
    try:
        set_seed(42)
        naswot = compute_naswot(model, proxy_batch, device)
        results['naswot'] = naswot
        print(f"✓ Score: {naswot:.4f}")
    except Exception as e:
        print(f"✗ Error: {e}")
        results['naswot'] = None
    
    # SynFlow
    print("   Calculando SynFlow...", end=" ", flush=True)
    try:
        set_seed(42)
        synflow = compute_synflow(model, proxy_batch, device)
        results['synflow'] = synflow
        print(f"✓ Score: {synflow:.4f}")
    except Exception as e:
        print(f"✗ Error: {e}")
        results['synflow'] = None
    
    # Jacobian Norm
    print("   Calculando Jacobian Norm...", end=" ", flush=True)
    try:
        set_seed(42)
        jacobian = compute_jacobian_norm(model, proxy_batch, device, n_samples=32)
        results['jacobian'] = jacobian
        print(f"✓ Score: {jacobian:.4f}")
    except Exception as e:
        print(f"✗ Error: {e}")
        results['jacobian'] = None
    
    # Fisher
    print("   Calculando Fisher...", end=" ", flush=True)
    try:
        set_seed(42)
        fisher = compute_fisher(model, proxy_batch, device, n_classes=11)
        results['fisher'] = fisher
        print(f"✓ Score: {fisher:.4f}")
    except Exception as e:
        print(f"✗ Error: {e}")
        results['fisher'] = None
    
    # GradNorm
    print("   Calculando GradNorm...", end=" ", flush=True)
    try:
        set_seed(42)
        gradnorm = compute_gradnorm(model, proxy_batch, device, n_classes=11)
        results['gradnorm'] = gradnorm
        print(f"✓ Score: {gradnorm:.4f}")
    except Exception as e:
        print(f"✗ Error: {e}")
        results['gradnorm'] = None
    
    # ZenScore
    print("   Calculando ZenScore...", end=" ", flush=True)
    try:
        set_seed(42)
        zenscore = compute_zenscore(model, proxy_batch, device, n_samples=32)
        results['zenscore'] = zenscore
        print(f"✓ Score: {zenscore:.4f}")
    except Exception as e:
        print(f"✗ Error: {e}")
        results['zenscore'] = None
    
    # TE-NAS
    print("   Calculando TE-NAS Score...", end=" ", flush=True)
    try:
        set_seed(42)
        te_nas = compute_te_nas_score(model, proxy_batch, device)
        results['te_nas'] = te_nas
        print(f"✓ Score: {te_nas:.4f}")
    except Exception as e:
        print(f"✗ Error: {e}")
        results['te_nas'] = None
    
    # Probar función compute_all_proxies
    print(f"\n5. Probando compute_all_proxies (función integrada)")
    print("-" * 60)
    try:
        set_seed(42)
        all_results = compute_all_proxies(
            model, proxy_batch, device, seed=42,
            proxies_to_compute={
                'naswot': True,
                'synflow': True,
                'jacobian': True,
                'fisher': True,
                'gradnorm': True,
                'zenscore': True,
                'te_nas': True
            }
        )
        print("   Resultados:")
        for key, value in all_results.items():
            if isinstance(value, float):
                print(f"     {key:15s}: {value:12.4f}")
            else:
                print(f"     {key:15s}: {value:,}")
    except Exception as e:
        print(f"   ✗ Error: {e}")
        import traceback
        traceback.print_exc()
    
    # Resumen
    print(f"\n6. Resumen")
    print("=" * 60)
    successful = sum(1 for v in results.values() if v is not None)
    total = len(results)
    print(f"Proxies exitosos: {successful}/{total}")
    
    if successful == total:
        print("✓ TODOS LOS PROXIES FUNCIONARON CORRECTAMENTE")
        return True
    else:
        print("✗ ALGUNOS PROXIES FALLARON")
        return False


if __name__ == "__main__":
    success = test_proxies()
    sys.exit(0 if success else 1)

