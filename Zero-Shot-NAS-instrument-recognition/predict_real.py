"""
Script para predecir el rendimiento de arquitecturas reales usando el meta-modelo.

Este script:
1. Carga el meta-modelo entrenado (meta_model.pkl)
2. Carga los proxies de las arquitecturas reales (proxies_real.csv)
3. Aplica las mismas transformaciones usadas en el entrenamiento del meta-modelo
4. Predice el rendimiento (accuracy) de cada arquitectura
5. Genera un ranking de arquitecturas según la predicción
"""

import os
import sys
import argparse
import pickle
import numpy as np
import pandas as pd
from pathlib import Path


def load_meta_model(meta_model_path: str):
    """
    Carga el meta-modelo y su información asociada.
    
    Args:
        meta_model_path: Ruta al archivo meta_model.pkl
    
    Returns:
        Tupla (model, scaler_info, feature_names)
    """
    if not os.path.exists(meta_model_path):
        raise FileNotFoundError(
            f"No se encontró el meta-modelo en: {meta_model_path}\n"
            f"Ejecuta primero build_meta_dataset.py para crearlo."
        )
    
    with open(meta_model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    model = model_data['model']
    scaler_info = model_data['scaler_info']
    feature_names = model_data['feature_names']
    model_name = model_data.get('model_name', 'Unknown')
    
    print(f"Meta-modelo cargado: {model_name}")
    print(f"Features esperadas: {feature_names}")
    
    return model, scaler_info, feature_names, model_name


def preprocess_proxies(df: pd.DataFrame, scaler_info: dict, feature_names: list) -> np.ndarray:
    """
    Preprocesa los proxies de las arquitecturas reales aplicando las mismas
    transformaciones usadas en el entrenamiento del meta-modelo.
    
    Transformaciones aplicadas:
    1. Aplicar log(x + 1) a n_params y flops
    2. Aplicar Z-score usando los parámetros del scaler entrenado
    
    Args:
        df: DataFrame con los proxies reales
        scaler_info: Información del scaler (mean, scale, feature_names)
        feature_names: Lista de nombres de features en el orden esperado
    
    Returns:
        Matriz numpy con las features preprocesadas
    """
    # Crear copia para no modificar el original
    df_features = df.copy()
    
    # 1. Aplicar log a n_params y flops
    if 'n_params' in df_features.columns:
        df_features['log_params'] = np.log(df_features['n_params'] + 1)
    if 'flops' in df_features.columns:
        df_features['log_flops'] = np.log(df_features['flops'] + 1)
    
    # 2. Seleccionar features en el orden correcto
    # Verificar que todas las features necesarias estén presentes
    missing_features = [f for f in feature_names if f not in df_features.columns]
    if missing_features:
        raise ValueError(
            f"Features faltantes en el DataFrame: {missing_features}\n"
            f"Features disponibles: {list(df_features.columns)}"
        )
    
    # Extraer features en el orden correcto
    X = df_features[feature_names].values
    
    # 3. Aplicar Z-score usando los parámetros del scaler entrenado
    # Crear scaler y configurar con los parámetros guardados
    mean = np.array(scaler_info['mean'])
    scale = np.array(scaler_info['scale'])
    
    # Normalizar manualmente: (X - mean) / scale
    X_normalized = (X - mean) / scale
    
    return X_normalized


def predict_architectures(
    model,
    X: np.ndarray,
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Predice el rendimiento de las arquitecturas usando el meta-modelo.
    
    Args:
        model: Modelo meta entrenado
        X: Matriz de features preprocesadas
        df: DataFrame original con información de las arquitecturas
    
    Returns:
        DataFrame con predicciones y ranking
    """
    # Predecir
    predictions = model.predict(X)
    
    # Crear DataFrame con resultados
    results = pd.DataFrame({
        'arch_id': df['arch_id'].values if 'arch_id' in df.columns else df.index,
        'arch_name': df['arch_name'].values if 'arch_name' in df.columns else df['arch_id'].values,
        'pred_acc': predictions
    })
    
    # Agregar ranking (1 = mejor predicción)
    results['pred_rank'] = results['pred_acc'].rank(ascending=False, method='min').astype(int)
    
    # Ordenar por ranking
    results = results.sort_values('pred_rank')
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Predecir rendimiento de arquitecturas reales usando el meta-modelo"
    )
    
    parser.add_argument(
        "--meta_model",
        type=str,
        default="/home/est_posgrado_estefany.moreno/MIR/NAS_project/meta_model.pkl",
        help="Ruta al archivo meta_model.pkl"
    )
    
    parser.add_argument(
        "--input",
        type=str,
        default="/home/est_posgrado_estefany.moreno/MIR/NAS_project/proxies_real.csv",
        help="Archivo CSV con los proxies de las arquitecturas reales"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="/home/est_posgrado_estefany.moreno/MIR/NAS_project/predicted_real.csv",
        help="Archivo CSV de salida con las predicciones y ranking"
    )
    
    args = parser.parse_args()
    
    # Cargar meta-modelo
    print("="*60)
    print("Cargando meta-modelo...")
    print("="*60)
    model, scaler_info, feature_names, model_name = load_meta_model(args.meta_model)
    
    # Cargar proxies reales
    print("\n" + "="*60)
    print("Cargando proxies reales...")
    print("="*60)
    if not os.path.exists(args.input):
        raise FileNotFoundError(
            f"No se encontró el archivo de proxies en: {args.input}\n"
            f"Ejecuta primero compute_proxies_real.py para generarlo."
        )
    
    df_proxies = pd.read_csv(args.input)
    print(f"Proxies cargados: {len(df_proxies)} arquitecturas")
    print(f"Columnas disponibles: {list(df_proxies.columns)}")
    
    # Preprocesar proxies
    print("\n" + "="*60)
    print("Preprocesando proxies...")
    print("="*60)
    X_preprocessed = preprocess_proxies(df_proxies, scaler_info, feature_names)
    print(f"Features preprocesadas: forma {X_preprocessed.shape}")
    
    # Predecir
    print("\n" + "="*60)
    print("Prediciendo rendimiento...")
    print("="*60)
    results = predict_architectures(model, X_preprocessed, df_proxies)
    
    # Guardar resultados
    print("\n" + "="*60)
    print("Guardando resultados...")
    print("="*60)
    results.to_csv(args.output, index=False)
    
    print(f"\nResultados guardados en: {args.output}")
    print(f"\nRanking de arquitecturas (según predicción):")
    print("="*60)
    print(results[['arch_id', 'arch_name', 'pred_acc', 'pred_rank']].to_string(index=False))
    print("="*60)
    
    # Estadísticas
    print(f"\nEstadísticas de predicciones:")
    print(f"  Rango: [{results['pred_acc'].min():.4f}, {results['pred_acc'].max():.4f}]")
    print(f"  Media: {results['pred_acc'].mean():.4f}")
    print(f"  Desviación estándar: {results['pred_acc'].std():.4f}")
    
    print(f"\nTop 3 arquitecturas según predicción:")
    top3 = results.head(3)
    for idx, row in top3.iterrows():
        print(f"  {row['pred_rank']}. {row['arch_name']} (pred_acc={row['pred_acc']:.4f})")


if __name__ == "__main__":
    main()

