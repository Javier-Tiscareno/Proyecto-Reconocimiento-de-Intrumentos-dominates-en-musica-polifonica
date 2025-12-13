"""
Script para cargar y visualizar resultados de evaluación de NATS-Bench desde el notebook.

Este módulo proporciona funciones para:
- Cargar resultados desde CSV generado por evaluate_natsbench.py
- Visualizar correlaciones entre proxies y accuracies reales
- Analizar distribuciones de proxies
- Generar gráficos de análisis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob
from pathlib import Path
from typing import Optional, List, Tuple
import warnings
warnings.filterwarnings('ignore')


def load_natsbench_results(results_file: Optional[str] = None, 
                           data_dir: Optional[str] = None) -> pd.DataFrame:
    """
    Carga los resultados de evaluación de NATS-Bench desde un archivo CSV.
    
    Args:
        results_file: Ruta al archivo CSV. Si es None, carga el más reciente.
        data_dir: Directorio donde buscar archivos. Si es None, usa el directorio actual.
    
    Returns:
        DataFrame con los resultados
    """
    if data_dir is None:
        data_dir = os.path.dirname(os.path.abspath(__file__))
    
    if results_file is None:
        # Buscar el archivo más reciente que coincida con el patrón
        csv_files = glob.glob(os.path.join(data_dir, 'natsbench_proxies_results*.csv'))
        if not csv_files:
            raise FileNotFoundError(
                f"No se encontraron archivos de resultados en {data_dir}.\n"
                f"Ejecuta primero: sbatch slurm_gpu_job.sh"
            )
        results_file = max(csv_files, key=os.path.getctime)
        print(f"Cargando archivo más reciente: {os.path.basename(results_file)}")
    else:
        # Si es una ruta relativa, buscar en data_dir
        if not os.path.isabs(results_file):
            results_file = os.path.join(data_dir, results_file)
    
    if not os.path.exists(results_file):
        raise FileNotFoundError(f"No se encontró el archivo: {results_file}")
    
    # Cargar CSV
    df = pd.read_csv(results_file)
    
    print(f"Resultados cargados: {len(df)} arquitecturas")
    print(f"Columnas: {list(df.columns)}")
    
    return df


def print_results_summary(df: pd.DataFrame):
    """
    Imprime un resumen estadístico de los resultados.
    
    Args:
        df: DataFrame con los resultados
    """
    print("=" * 80)
    print("RESUMEN ESTADÍSTICO DE RESULTADOS")
    print("=" * 80)
    
    # Columnas de proxies
    proxy_cols = ['naswot', 'synflow', 'jacobian', 'fisher', 'gradnorm', 'zenscore', 'te_nas']
    proxy_cols = [col for col in proxy_cols if col in df.columns]
    
    # Columnas de accuracy
    acc_cols = ['real_acc_cifar10', 'real_acc_cifar100', 'real_acc_imagenet']
    acc_cols = [col for col in acc_cols if col in df.columns]
    
    # Columnas numéricas
    numeric_cols = proxy_cols + acc_cols + ['n_params', 'flops']
    numeric_cols = [col for col in numeric_cols if col in df.columns]
    
    print(f"\nTotal de arquitecturas evaluadas: {len(df)}")
    print(f"\nProxies calculados: {len(proxy_cols)}")
    print(f"Accuracies reales disponibles: {len(acc_cols)}")
    
    # Estadísticas de proxies
    if proxy_cols:
        print("\n" + "-" * 80)
        print("ESTADÍSTICAS DE PROXIES")
        print("-" * 80)
        proxy_stats = df[proxy_cols].describe()
        print(proxy_stats)
    
    # Estadísticas de accuracies
    if acc_cols:
        print("\n" + "-" * 80)
        print("ESTADÍSTICAS DE ACCURACIES REALES")
        print("-" * 80)
        acc_stats = df[acc_cols].describe()
        print(acc_stats)
    
    # Información sobre valores faltantes
    missing = df[proxy_cols + acc_cols].isnull().sum()
    if missing.sum() > 0:
        print("\n" + "-" * 80)
        print("VALORES FALTANTES")
        print("-" * 80)
        for col, count in missing.items():
            if count > 0:
                print(f"  {col}: {count} valores faltantes ({100*count/len(df):.1f}%)")
    
    print("=" * 80)


def plot_proxy_correlations(df: pd.DataFrame, 
                            accuracy_col: str = 'real_acc_cifar10',
                            save_path: Optional[str] = None,
                            figsize: Tuple[int, int] = (15, 10)):
    """
    Genera gráficos de correlación entre proxies y accuracy real.
    
    Args:
        df: DataFrame con los resultados
        accuracy_col: Columna de accuracy a usar para correlación
        save_path: Ruta para guardar la figura (opcional)
        figsize: Tamaño de la figura
    """
    if accuracy_col not in df.columns:
        print(f"⚠ Columna {accuracy_col} no encontrada. Columnas disponibles: {list(df.columns)}")
        return
    
    # Filtrar filas con valores válidos
    proxy_cols = ['naswot', 'synflow', 'jacobian', 'fisher', 'gradnorm', 'zenscore', 'te_nas']
    proxy_cols = [col for col in proxy_cols if col in df.columns]
    
    # Calcular correlaciones
    correlations = {}
    for proxy in proxy_cols:
        valid_data = df[[proxy, accuracy_col]].dropna()
        if len(valid_data) > 0:
            corr = valid_data[proxy].corr(valid_data[accuracy_col])
            correlations[proxy] = corr
    
    if not correlations:
        print("⚠ No hay datos válidos para calcular correlaciones")
        return
    
    # Crear figura con subplots
    n_proxies = len(correlations)
    n_cols = 3
    n_rows = (n_proxies + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_proxies == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    # Gráficos de scatter para cada proxy
    for idx, (proxy, corr) in enumerate(sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)):
        ax = axes[idx]
        
        valid_data = df[[proxy, accuracy_col]].dropna()
        
        if len(valid_data) > 0:
            ax.scatter(valid_data[proxy], valid_data[accuracy_col], alpha=0.5, s=20)
            
            # Línea de regresión
            z = np.polyfit(valid_data[proxy], valid_data[accuracy_col], 1)
            p = np.poly1d(z)
            ax.plot(valid_data[proxy], p(valid_data[proxy]), "r--", alpha=0.8, linewidth=2)
            
            ax.set_xlabel(proxy, fontsize=11, fontweight='bold')
            ax.set_ylabel(accuracy_col, fontsize=11, fontweight='bold')
            ax.set_title(f'{proxy}\nCorrelación: {corr:.3f}', fontsize=12, fontweight='bold')
            ax.grid(alpha=0.3)
    
    # Ocultar subplots vacíos
    for idx in range(len(correlations), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Gráfico guardado: {save_path}")
    
    plt.show()


def plot_correlation_heatmap(df: pd.DataFrame,
                             accuracy_col: str = 'real_acc_cifar10',
                             save_path: Optional[str] = None,
                             figsize: Tuple[int, int] = (10, 8)):
    """
    Genera un heatmap de correlaciones entre todos los proxies y accuracies.
    
    Args:
        df: DataFrame con los resultados
        accuracy_col: Columna de accuracy principal
        save_path: Ruta para guardar la figura (opcional)
        figsize: Tamaño de la figura
    """
    # Columnas para correlación
    proxy_cols = ['naswot', 'synflow', 'jacobian', 'fisher', 'gradnorm', 'zenscore', 'te_nas']
    proxy_cols = [col for col in proxy_cols if col in df.columns]
    
    acc_cols = ['real_acc_cifar10', 'real_acc_cifar100', 'real_acc_imagenet']
    acc_cols = [col for col in acc_cols if col in df.columns]
    
    all_cols = proxy_cols + acc_cols + ['n_params', 'flops']
    all_cols = [col for col in all_cols if col in df.columns]
    
    # Calcular matriz de correlación
    corr_matrix = df[all_cols].corr()
    
    # Crear heatmap
    plt.figure(figsize=figsize)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)  # Máscara para triángulo superior
    
    sns.heatmap(corr_matrix, 
                mask=mask,
                annot=True, 
                fmt='.3f', 
                cmap='coolwarm', 
                center=0,
                square=True,
                linewidths=0.5,
                cbar_kws={"shrink": 0.8},
                vmin=-1, vmax=1)
    
    plt.title('Matriz de Correlación: Proxies vs Accuracies Reales', 
              fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Heatmap guardado: {save_path}")
    
    plt.show()


def plot_proxy_distributions(df: pd.DataFrame,
                            save_path: Optional[str] = None,
                            figsize: Tuple[int, int] = (15, 10)):
    """
    Genera gráficos de distribución para cada proxy.
    
    Args:
        df: DataFrame con los resultados
        save_path: Ruta para guardar la figura (opcional)
        figsize: Tamaño de la figura
    """
    proxy_cols = ['naswot', 'synflow', 'jacobian', 'fisher', 'gradnorm', 'zenscore', 'te_nas']
    proxy_cols = [col for col in proxy_cols if col in df.columns and df[col].notna().sum() > 0]
    
    if not proxy_cols:
        print("⚠ No hay proxies con datos válidos")
        return
    
    # Paleta de colores pasteles
    pastel_colors = ['#FFB6C1', '#ADD8E6', '#90EE90', '#FFE4B5', '#DDA0DD', '#FFDAB9', '#AFEEEE']
    
    n_proxies = len(proxy_cols)
    n_cols = 3
    n_rows = (n_proxies + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_proxies == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for idx, proxy in enumerate(proxy_cols):
        ax = axes[idx]
        
        valid_data = df[proxy].dropna()
        
        if len(valid_data) > 0:
            # Usar color pastel para el histograma
            color = pastel_colors[idx % len(pastel_colors)]
            ax.hist(valid_data, bins=30, alpha=0.7, edgecolor='black', linewidth=1.2, color=color)
            ax.axvline(valid_data.mean(), color='r', linestyle='--', linewidth=2, 
                      label=f'Media: {valid_data.mean():.4f}')
            ax.axvline(valid_data.median(), color='g', linestyle='--', linewidth=2, 
                      label=f'Mediana: {valid_data.median():.4f}')
            
            ax.set_xlabel(proxy, fontsize=11, fontweight='bold')
            ax.set_ylabel('Frecuencia', fontsize=11, fontweight='bold')
            ax.set_title(f'Distribución de {proxy}', fontsize=12, fontweight='bold')
            ax.legend()
            ax.grid(alpha=0.3)
    
    # Ocultar subplots vacíos
    for idx in range(len(proxy_cols), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Gráfico guardado: {save_path}")
    
    plt.show()


def plot_top_architectures(df: pd.DataFrame,
                          accuracy_col: str = 'real_acc_cifar10',
                          top_n: int = 10,
                          save_path: Optional[str] = None,
                          figsize: Tuple[int, int] = (12, 8)):
    """
    Visualiza las top N arquitecturas según accuracy real y sus proxies.
    
    Args:
        df: DataFrame con los resultados
        accuracy_col: Columna de accuracy a usar
        top_n: Número de top arquitecturas a mostrar
        save_path: Ruta para guardar la figura (opcional)
        figsize: Tamaño de la figura
    """
    if accuracy_col not in df.columns:
        print(f"⚠ Columna {accuracy_col} no encontrada")
        return
    
    # Filtrar y ordenar
    valid_df = df[df[accuracy_col].notna()].copy()
    if len(valid_df) == 0:
        print(f"⚠ No hay datos válidos para {accuracy_col}")
        return
    
    top_df = valid_df.nlargest(top_n, accuracy_col)
    
    # Paleta de colores pasteles
    pastel_colors = ['#FFB6C1', '#ADD8E6', '#90EE90', '#FFE4B5', '#DDA0DD', 
                     '#FFDAB9', '#AFEEEE', '#F0E68C', '#FFA07A', '#98D8C8']
    
    # Crear gráfico
    fig, ax = plt.subplots(figsize=figsize)
    
    x_pos = np.arange(len(top_df))
    
    # Usar colores pasteles para las barras
    colors = [pastel_colors[i % len(pastel_colors)] for i in range(len(top_df))]
    bars = ax.barh(x_pos, top_df[accuracy_col], alpha=0.8, edgecolor='black', 
                   linewidth=1.2, color=colors)
    
    ax.set_yticks(x_pos)
    ax.set_yticklabels([f"Arch {int(row['arch_id'])}" for _, row in top_df.iterrows()], fontsize=10)
    ax.set_xlabel(accuracy_col, fontsize=12, fontweight='bold')
    ax.set_ylabel('Arquitectura', fontsize=12, fontweight='bold')
    ax.set_title(f'Top {top_n} Arquitecturas por {accuracy_col}', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    # Agregar valores en las barras
    for i, (idx, row) in enumerate(top_df.iterrows()):
        ax.text(row[accuracy_col], i, f' {row[accuracy_col]:.2f}%', 
               va='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Gráfico guardado: {save_path}")
    
    plt.show()
    
    # Imprimir tabla
    print(f"\nTop {top_n} Arquitecturas por {accuracy_col}:")
    print("=" * 80)
    display_cols = ['arch_id', accuracy_col] + ['naswot', 'synflow', 'n_params', 'flops']
    display_cols = [col for col in display_cols if col in top_df.columns]
    print(top_df[display_cols].to_string(index=False))
    print("=" * 80)


def analyze_proxy_performance(df: pd.DataFrame,
                              accuracy_col: str = 'real_acc_cifar10') -> pd.DataFrame:
    """
    Analiza qué proxies tienen mejor correlación con el accuracy real.
    
    Args:
        df: DataFrame con los resultados
        accuracy_col: Columna de accuracy a usar
    
    Returns:
        DataFrame con análisis de correlaciones
    """
    if accuracy_col not in df.columns:
        print(f"⚠ Columna {accuracy_col} no encontrada")
        return pd.DataFrame()
    
    proxy_cols = ['naswot', 'synflow', 'jacobian', 'fisher', 'gradnorm', 'zenscore', 'te_nas']
    proxy_cols = [col for col in proxy_cols if col in df.columns]
    
    results = []
    for proxy in proxy_cols:
        valid_data = df[[proxy, accuracy_col]].dropna()
        if len(valid_data) > 0:
            corr = valid_data[proxy].corr(valid_data[accuracy_col])
            n_valid = len(valid_data)
            results.append({
                'Proxy': proxy,
                'Correlación': corr,
                '|Correlación|': abs(corr),
                'N válidos': n_valid,
                'N faltantes': len(df) - n_valid
            })
    
    if not results:
        return pd.DataFrame()
    
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('|Correlación|', ascending=False)
    
    print("=" * 80)
    print("ANÁLISIS DE RENDIMIENTO DE PROXIES")
    print("=" * 80)
    print(f"\nCorrelación con {accuracy_col}:")
    print(results_df.to_string(index=False))
    print("=" * 80)
    
    return results_df

