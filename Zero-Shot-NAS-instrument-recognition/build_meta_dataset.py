"""
Paso 4: Construcción del Meta-Dataset

Este script:
1. Carga y limpia el CSV de NATS-Bench
2. Selecciona la variable objetivo (real_acc_cifar100)
3. Construye la matriz de características con transformaciones
4. Entrena modelos meta (Ridge, Random Forest, MLP)
5. Valida con CV 5-fold
6. Guarda resultados: meta_dataset.csv, meta_model.pkl, meta_eval.json
"""

import pandas as pd
import numpy as np
import json
import pickle
from pathlib import Path
from scipy.stats.mstats import winsorize
from scipy.stats import spearmanr, kendalltau
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# Configuración
BASE_DIR = Path("/home/est_posgrado_estefany.moreno/MIR/NAS_project")
INPUT_CSV = BASE_DIR / "natsbench_proxies_results.csv"
OUTPUT_DATASET = BASE_DIR / "meta_dataset.csv"
OUTPUT_MODEL = BASE_DIR / "meta_model.pkl"
OUTPUT_EVAL = BASE_DIR / "meta_eval.json"

# Columnas de proxies
PROXY_COLS = ['naswot', 'synflow', 'jacobian', 'fisher', 'gradnorm', 'zenscore', 'te_nas']
ARCH_COLS = ['n_params', 'flops']
TARGET_COL = 'real_acc_cifar100'  # Según recomendación del Paso 4


def load_and_clean_data(csv_path: Path) -> pd.DataFrame:
    """
    Carga y limpia el CSV de NATS-Bench.
    
    Limpieza:
    1. Eliminar filas con NaNs (si <2% del total)
    2. Winsorize valores extremos al 98%
    3. Revisar distribuciones
    """
    print("=" * 80)
    print("4.1 - CARGAR Y LIMPIAR DATOS")
    print("=" * 80)
    
    # Cargar datos
    df = pd.read_csv(csv_path)
    print(f"\nDatos originales: {len(df)} filas, {len(df.columns)} columnas")
    
    # Verificar columnas necesarias
    required_cols = ['arch_id'] + PROXY_COLS + ARCH_COLS + [TARGET_COL]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Columnas faltantes: {missing_cols}")
    
    # 1. Eliminar filas con NaNs en columnas críticas
    initial_rows = len(df)
    critical_cols = PROXY_COLS + ARCH_COLS + [TARGET_COL]
    df_clean = df.dropna(subset=critical_cols)
    dropped_rows = initial_rows - len(df_clean)
    drop_pct = (dropped_rows / initial_rows) * 100
    
    print(f"\nFilas eliminadas por NaNs: {dropped_rows} ({drop_pct:.2f}%)")
    
    if drop_pct > 2:
        print(f"ADVERTENCIA: Se eliminó más del 2% de los datos ({drop_pct:.2f}%)")
    
    # 2. Winsorize valores extremos en proxies (al 98%)
    print("\nAplicando winsorize al 98% en proxies...")
    for col in PROXY_COLS:
        if col in df_clean.columns:
            # Solo winsorize si hay valores válidos
            valid_mask = df_clean[col].notna()
            if valid_mask.sum() > 0:
                # Winsorize: limita valores extremos al percentil 1 y 99
                valid_values = df_clean.loc[valid_mask, col].values
                winsorized = winsorize(valid_values, limits=[0.01, 0.01])
                df_clean.loc[valid_mask, col] = winsorized
                print(f"  {col}: min={df_clean[col].min():.4f}, max={df_clean[col].max():.4f}")
    
    # 3. Revisar distribuciones (estadísticas básicas)
    print("\nEstadísticas de proxies después de limpieza:")
    print(df_clean[PROXY_COLS].describe())
    
    print(f"\nDatos finales después de limpieza: {len(df_clean)} filas")
    print("=" * 80)
    
    return df_clean


def build_feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Construye la matriz de características X y el vector objetivo y.
    
    Transformaciones:
    - Proxies: Z-score
    - n_params y flops: log() + Z-score
    
    Returns:
        X: matriz de características normalizadas
        y: vector objetivo
        scaler_info: información del scaler para uso futuro
    """
    print("\n" + "=" * 80)
    print("4.3 - CONSTRUIR MATRIZ DE CARACTERÍSTICAS")
    print("=" * 80)
    
    # Crear copia para no modificar el original
    df_features = df.copy()
    
    # 1. Transformar n_params y flops con log
    print("\nAplicando log() a n_params y flops...")
    df_features['log_params'] = np.log(df_features['n_params'] + 1)  # +1 para evitar log(0)
    df_features['log_flops'] = np.log(df_features['flops'] + 1)
    
    # 2. Seleccionar features para normalización
    feature_cols = PROXY_COLS + ['log_params', 'log_flops']
    
    # 3. Aplicar Z-score a todas las features
    print("\nAplicando Z-score a todas las features...")
    scaler = StandardScaler()
    X = scaler.fit_transform(df_features[feature_cols])
    
    # 4. Extraer target
    y = df_features[TARGET_COL].values
    
    print(f"\nMatriz X: {X.shape}")
    print(f"Vector y: {y.shape}")
    print(f"Features: {feature_cols}")
    
    # Guardar información del scaler
    scaler_info = {
        'feature_names': feature_cols,
        'mean': scaler.mean_.tolist(),
        'scale': scaler.scale_.tolist()
    }
    
    print("=" * 80)
    
    return X, y, scaler_info


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Evalúa un modelo con las métricas requeridas.
    
    Returns:
        dict con spearman_rho, kendall_tau, rmse
    """
    # Spearman correlation
    spearman_rho, spearman_p = spearmanr(y_true, y_pred)
    
    # Kendall tau
    kendall_tau, kendall_p = kendalltau(y_true, y_pred)
    
    # RMSE
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    return {
        'spearman_rho': float(spearman_rho),
        'spearman_p': float(spearman_p),
        'kendall_tau': float(kendall_tau),
        'kendall_p': float(kendall_p),
        'rmse': float(rmse)
    }


def train_meta_models(X: np.ndarray, y: np.ndarray, n_splits: int = 5) -> dict:
    """
    Entrena modelos meta con CV 5-fold.
    
    Modelos:
    1. Ridge Regression
    2. Random Forest
    3. MLP (64 hidden units, ReLU, dropout 0.1)
    
    Returns:
        dict con el mejor modelo y métricas de todos los modelos
    """
    print("\n" + "=" * 80)
    print("4.4 - ENTRENAR MODELOS META")
    print("=" * 80)
    
    # Configurar CV
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    # Modelos a entrenar
    models = {
        'Ridge': Ridge(alpha=1.0, random_state=42),
        'RandomForest': RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        ),
        'MLP': MLPRegressor(
            hidden_layer_sizes=(64,),
            activation='relu',
            alpha=0.1,  # L2 regularization (equivalente a dropout aproximado)
            learning_rate='adaptive',
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1
        )
    }
    
    results = {}
    best_model = None
    best_spearman = -np.inf
    best_model_name = None
    
    print(f"\nEntrenando {len(models)} modelos con CV {n_splits}-fold...")
    
    for model_name, model in models.items():
        print(f"\n--- {model_name} ---")
        
        cv_spearman = []
        cv_kendall = []
        cv_rmse = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Entrenar modelo
            model.fit(X_train, y_train)
            
            # Predecir
            y_pred = model.predict(X_val)
            
            # Evaluar
            metrics = evaluate_model(y_val, y_pred)
            cv_spearman.append(metrics['spearman_rho'])
            cv_kendall.append(metrics['kendall_tau'])
            cv_rmse.append(metrics['rmse'])
            
            print(f"  Fold {fold}: Spearman ρ = {metrics['spearman_rho']:.4f}, "
                  f"Kendall τ = {metrics['kendall_tau']:.4f}, RMSE = {metrics['rmse']:.4f}")
        
        # Promedio de métricas
        avg_spearman = np.mean(cv_spearman)
        avg_kendall = np.mean(cv_kendall)
        avg_rmse = np.mean(cv_rmse)
        
        std_spearman = np.std(cv_spearman)
        std_kendall = np.std(cv_kendall)
        std_rmse = np.std(cv_rmse)
        
        results[model_name] = {
            'spearman_rho': {
                'mean': float(avg_spearman),
                'std': float(std_spearman),
                'values': [float(v) for v in cv_spearman]
            },
            'kendall_tau': {
                'mean': float(avg_kendall),
                'std': float(std_kendall),
                'values': [float(v) for v in cv_kendall]
            },
            'rmse': {
                'mean': float(avg_rmse),
                'std': float(std_rmse),
                'values': [float(v) for v in cv_rmse]
            }
        }
        
        print(f"\n  Promedio CV:")
        print(f"    Spearman ρ = {avg_spearman:.4f} ± {std_spearman:.4f}")
        print(f"    Kendall τ = {avg_kendall:.4f} ± {std_kendall:.4f}")
        print(f"    RMSE = {avg_rmse:.4f} ± {std_rmse:.4f}")
        
        # Verificar si es el mejor modelo (según Spearman)
        if avg_spearman > best_spearman:
            best_spearman = avg_spearman
            best_model_name = model_name
            # Entrenar modelo final con todos los datos
            best_model = type(model)(**model.get_params())
            best_model.fit(X, y)
    
    print("\n" + "=" * 80)
    print(f"MEJOR MODELO: {best_model_name} (Spearman ρ = {best_spearman:.4f})")
    print("=" * 80)
    
    return {
        'best_model': best_model,
        'best_model_name': best_model_name,
        'results': results
    }


def save_results(df: pd.DataFrame, X: np.ndarray, y: np.ndarray, 
                 scaler_info: dict, model_info: dict):
    """
    Guarda los resultados del Paso 4.
    
    Archivos:
    1. meta_dataset.csv: features normalizadas + targets
    2. meta_model.pkl: mejor modelo entrenado
    3. meta_eval.json: métricas de evaluación
    """
    print("\n" + "=" * 80)
    print("4.6 - GUARDAR RESULTADOS")
    print("=" * 80)
    
    # 1. Guardar meta_dataset.csv
    print("\nGuardando meta_dataset.csv...")
    feature_cols = scaler_info['feature_names']
    meta_df = pd.DataFrame(X, columns=feature_cols)
    meta_df['arch_id'] = df['arch_id'].values
    meta_df['target'] = y
    meta_df = meta_df[['arch_id'] + feature_cols + ['target']]
    meta_df.to_csv(OUTPUT_DATASET, index=False)
    print(f"  Guardado: {OUTPUT_DATASET}")
    print(f"  Forma: {meta_df.shape}")
    
    # 2. Guardar meta_model.pkl
    print("\nGuardando meta_model.pkl...")
    model_data = {
        'model': model_info['best_model'],
        'model_name': model_info['best_model_name'],
        'scaler_info': scaler_info,
        'feature_names': scaler_info['feature_names']
    }
    with open(OUTPUT_MODEL, 'wb') as f:
        pickle.dump(model_data, f)
    print(f"  Guardado: {OUTPUT_MODEL}")
    
    # 3. Guardar meta_eval.json
    print("\nGuardando meta_eval.json...")
    eval_data = {
        'best_model': model_info['best_model_name'],
        'best_spearman_rho': model_info['results'][model_info['best_model_name']]['spearman_rho']['mean'],
        'models': model_info['results'],
        'n_samples': len(df),
        'n_features': len(scaler_info['feature_names']),
        'target': TARGET_COL
    }
    with open(OUTPUT_EVAL, 'w') as f:
        json.dump(eval_data, f, indent=2)
    print(f"  Guardado: {OUTPUT_EVAL}")
    
    print("\n" + "=" * 80)
    print("RESUMEN DE RESULTADOS")
    print("=" * 80)
    print(f"\nMejor modelo: {model_info['best_model_name']}")
    print(f"Spearman ρ: {eval_data['best_spearman_rho']:.4f}")
    print(f"\nArchivos generados:")
    print(f"  1. {OUTPUT_DATASET}")
    print(f"  2. {OUTPUT_MODEL}")
    print(f"  3. {OUTPUT_EVAL}")
    print("=" * 80)


def main():
    """Función principal."""
    print("\n" + "=" * 80)
    print("PASO 4: CONSTRUCCIÓN DEL META-DATASET")
    print("=" * 80)
    
    # 4.1 - Cargar y limpiar datos
    df_clean = load_and_clean_data(INPUT_CSV)
    
    # 4.2 - Seleccionar target (ya definido como TARGET_COL = 'real_acc_cifar100')
    print("\n" + "=" * 80)
    print("4.2 - VARIABLE OBJETIVO")
    print("=" * 80)
    print(f"Target seleccionado: {TARGET_COL}")
    print(f"Estadísticas del target:")
    print(df_clean[TARGET_COL].describe())
    print("=" * 80)
    
    # 4.3 - Construir matriz de características
    X, y, scaler_info = build_feature_matrix(df_clean)
    
    # 4.4 - Entrenar modelos meta
    model_info = train_meta_models(X, y, n_splits=5)
    
    # 4.5 - Validación (ya incluida en train_meta_models con CV)
    print("\n" + "=" * 80)
    print("4.5 - VALIDACIÓN DEL META-MODEL")
    print("=" * 80)
    print("La validación se realizó mediante CV 5-fold durante el entrenamiento.")
    print("=" * 80)
    
    # 4.6 - Guardar resultados
    save_results(df_clean, X, y, scaler_info, model_info)
    
    print("\n" + "=" * 80)
    print("PASO 4 COMPLETADO EXITOSAMENTE")
    print("=" * 80)


if __name__ == "__main__":
    main()

