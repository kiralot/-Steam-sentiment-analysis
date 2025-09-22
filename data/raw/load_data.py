"""
Script para descargar y cargar el dataset de Steam reviews desde Kaggle
Autor: Científico de Datos
Fecha: Septiembre 2025
"""

import kagglehub
import pandas as pd
import os
import sys

# Agregar la ruta del proyecto al sys.path para importar módulos locales
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.append(project_root)

def download_steam_dataset():
    """Descarga el dataset de Steam reviews desde Kaggle"""
    try:
        print("Descargando dataset de Steam reviews...")
        # Descargar el dataset
        path = kagglehub.dataset_download("andrewmvd/steam-reviews")
        print(f"Dataset descargado en: {path}")
        return path
    except Exception as e:
        print(f"Error al descargar: {e}")
        print("Asegúrate de tener configurada tu API key de Kaggle")
        print("Ejecuta: kaggle config --help para más información")
        return None

def load_steam_data(data_path=None):
    """Carga el dataset de Steam reviews"""
    if data_path is None:
        data_path = download_steam_dataset()
        if data_path is None:
            return None
    
    # Buscar archivos CSV en el directorio descargado
    csv_files = [f for f in os.listdir(data_path) if f.endswith('.csv')]
    
    if csv_files:
        file_path = os.path.join(data_path, csv_files[0])
        print(f"Cargando archivo: {file_path}")
        
        # Cargar con chunk size para datasets grandes
        try:
            df = pd.read_csv(file_path)
            print(f"Dataset cargado con {len(df)} registros")
            print(f"Columnas disponibles: {df.columns.tolist()}")
            print(f"Forma del dataset: {df.shape}")
            return df
        except Exception as e:
            print(f"Error al cargar el archivo: {e}")
            return None
    else:
        print("No se encontraron archivos CSV")
        return None

def explore_dataset(df):
    """Explora las características básicas del dataset"""
    if df is None:
        print("No hay datos para explorar")
        return
    
    print("\n=== EXPLORACIÓN DEL DATASET ===")
    print(f"Número de registros: {len(df):,}")
    print(f"Número de columnas: {len(df.columns)}")
    
    print("\n--- Información de columnas ---")
    print(df.info())
    
    print("\n--- Primeras 5 filas ---")
    print(df.head())
    
    print("\n--- Valores únicos por columna ---")
    for col in df.columns:
        unique_count = df[col].nunique()
        print(f"{col}: {unique_count:,} valores únicos")
    
    print("\n--- Valores nulos ---")
    null_counts = df.isnull().sum()
    if null_counts.sum() > 0:
        print(null_counts[null_counts > 0])
    else:
        print("No hay valores nulos")
    
    # Si hay una columna de recomendación, mostrar distribución
    if 'recommendation' in df.columns:
        print("\n--- Distribución de recomendaciones ---")
        rec_counts = df['recommendation'].value_counts()
        print(rec_counts)
        print(f"Porcentaje positivo: {(rec_counts.get(True, 0) / len(df) * 100):.2f}%")
        print(f"Porcentaje negativo: {(rec_counts.get(False, 0) / len(df) * 100):.2f}%")
    
    # Si hay una columna de review, mostrar estadísticas de texto
    if 'review' in df.columns:
        print("\n--- Estadísticas de texto ---")
        df_temp = df.copy()
        df_temp['review_length'] = df_temp['review'].astype(str).str.len()
        print(f"Longitud promedio de review: {df_temp['review_length'].mean():.2f} caracteres")
        print(f"Longitud mínima: {df_temp['review_length'].min()} caracteres")
        print(f"Longitud máxima: {df_temp['review_length'].max()} caracteres")
        print(f"Mediana: {df_temp['review_length'].median():.2f} caracteres")
        
        # Mostrar algunos ejemplos de reviews
        print("\n--- Ejemplos de reviews ---")
        sample_reviews = df['review'].dropna().sample(min(3, len(df)))
        for i, review in enumerate(sample_reviews, 1):
            print(f"Review {i}: {str(review)[:200]}...")

def save_raw_data(df, output_path=None):
    """Guarda el dataset en formato CSV"""
    if df is None:
        print("No hay datos para guardar")
        return
    
    if output_path is None:
        # Usar la ruta actual del script
        current_dir = os.path.dirname(os.path.abspath(__file__))
        output_path = os.path.join(current_dir, "steam_reviews.csv")
    
    try:
        # Crear directorio si no existe
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"Datos guardados en: {output_path}")
        print(f"Tamaño del archivo: {os.path.getsize(output_path) / (1024*1024):.2f} MB")
    except Exception as e:
        print(f"Error al guardar los datos: {e}")

def main():
    """Función principal para ejecutar el proceso completo"""
    print("=== DESCARGA Y CARGA DE DATOS DE STEAM ===")
    
    # Cargar datos
    df = load_steam_data()
    
    if df is not None:
        # Explorar dataset
        explore_dataset(df)
        
        # Guardar datos localmente
        save_raw_data(df)
        
        print("\n=== PROCESO COMPLETADO ===")
        print("El dataset ha sido descargado, explorado y guardado exitosamente.")
        print("Puedes proceder con el preprocesamiento de datos.")
        
        return df
    else:
        print("\n=== ERROR ===")
        print("No se pudo cargar el dataset. Verifica:")
        print("1. Tu conexión a internet")
        print("2. Configuración de API key de Kaggle")
        print("3. Que el dataset esté disponible")
        return None

if __name__ == "__main__":
    main()