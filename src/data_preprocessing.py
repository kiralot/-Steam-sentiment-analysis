"""
Módulo de preprocesamiento de datos para análisis de sentimientos de Steam reviews
Autor: Científico de Datos
Fecha: Septiembre 2025
"""

import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Descargar recursos de NLTK si no están disponibles
def download_nltk_resources():
    """Descarga recursos necesarios de NLTK"""
    resources = ['punkt', 'stopwords', 'wordnet', 'omw-1.4']
    for resource in resources:
        try:
            nltk.data.find(f'tokenizers/{resource}')
        except LookupError:
            try:
                nltk.data.find(f'corpora/{resource}')
            except LookupError:
                print(f"Descargando {resource}...")
                nltk.download(resource, quiet=True)

# Ejecutar descarga al importar el módulo
download_nltk_resources()

def load_data(file_path):
    """Carga datos desde un archivo CSV"""
    try:
        data = pd.read_csv(file_path)
        print(f"Datos cargados exitosamente: {len(data)} registros")
        return data
    except Exception as e:
        print(f"Error al cargar datos: {e}")
        return None

def clean_text(text):
    """Limpia y normaliza el texto para análisis de sentimientos"""
    if pd.isna(text):
        return ""
    
    # Convertir a string por si acaso
    text = str(text)
    
    # Remover URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remover menciones y hashtags
    text = re.sub(r'\@\w+|\#\w+', '', text)
    
    # Remover números (opcional, algunos números pueden ser relevantes)
    text = re.sub(r'\b\d+\b', '', text)
    
    # Remover caracteres especiales y mantener solo letras, espacios y algunos signos de puntuación
    text = re.sub(r'[^a-zA-Z\s\!\?\.]', '', text)
    
    # Convertir a minúsculas
    text = text.lower()
    
    # Remover espacios extra
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def remove_stopwords(text, language='english'):
    """Remueve palabras vacías del texto"""
    try:
        stop_words = set(stopwords.words(language))
        word_tokens = word_tokenize(text)
        filtered_text = [word for word in word_tokens if word not in stop_words and len(word) > 2]
        return ' '.join(filtered_text)
    except Exception as e:
        print(f"Error en remove_stopwords: {e}")
        return text

def lemmatize_text(text):
    """Aplica lemmatización al texto"""
    try:
        lemmatizer = WordNetLemmatizer()
        word_tokens = word_tokenize(text)
        lemmatized = [lemmatizer.lemmatize(word) for word in word_tokens]
        return ' '.join(lemmatized)
    except Exception as e:
        print(f"Error en lemmatize_text: {e}")
        return text

def create_sentiment_labels(df, recommendation_col='recommendation'):
    """Crea etiquetas de sentimiento basadas en recomendaciones de Steam"""
    if recommendation_col in df.columns:
        # Steam usa True/False para recomendaciones
        df['sentiment'] = df[recommendation_col].map({
            True: 'positive', 
            False: 'negative'
        })
        
        # Agregar etiquetas numéricas para modelos
        df['sentiment_numeric'] = df[recommendation_col].astype(int)
        
        print(f"Etiquetas de sentimiento creadas:")
        print(df['sentiment'].value_counts())
    else:
        print(f"Columna '{recommendation_col}' no encontrada")
    
    return df

def handle_missing_values(data, text_col='review', strategy='drop'):
    """Maneja valores faltantes en el dataset"""
    print(f"Valores nulos antes del procesamiento:")
    print(data.isnull().sum())
    
    if strategy == 'drop':
        # Eliminar filas con valores nulos en columnas críticas
        critical_cols = [text_col]
        if 'recommendation' in data.columns:
            critical_cols.append('recommendation')
        
        data_cleaned = data.dropna(subset=critical_cols)
        print(f"Registros eliminados: {len(data) - len(data_cleaned)}")
        
    elif strategy == 'fill':
        # Rellenar valores nulos con texto vacío
        data_cleaned = data.copy()
        data_cleaned[text_col] = data_cleaned[text_col].fillna('')
    
    else:
        print("Estrategia no reconocida. Usando 'drop'")
        data_cleaned = data.dropna(subset=[text_col])
    
    return data_cleaned

def filter_short_texts(df, text_col='review', min_length=10):
    """Filtra textos muy cortos que pueden no ser informativos"""
    initial_count = len(df)
    df_filtered = df[df[text_col].astype(str).str.len() >= min_length]
    removed_count = initial_count - len(df_filtered)
    
    print(f"Textos filtrados por longitud mínima ({min_length} caracteres): {removed_count}")
    return df_filtered

def preprocess_steam_data(df, text_col='review', min_length=10, apply_lemmatization=True):
    """Preprocesa específicamente el dataset de Steam reviews"""
    print(f"=== INICIANDO PREPROCESAMIENTO ===")
    print(f"Datos originales: {len(df)} registros")
    
    # 1. Manejar valores faltantes
    df = handle_missing_values(df, text_col)
    print(f"Después de manejar valores nulos: {len(df)} registros")
    
    # 2. Filtrar textos muy cortos
    df = filter_short_texts(df, text_col, min_length)
    print(f"Después de filtrar textos cortos: {len(df)} registros")
    
    # 3. Limpiar texto
    print("Limpiando texto...")
    df['cleaned_text'] = df[text_col].apply(clean_text)
    
    # 4. Remover stopwords
    print("Removiendo stopwords...")
    df['processed_text'] = df['cleaned_text'].apply(remove_stopwords)
    
    # 5. Aplicar lemmatización (opcional)
    if apply_lemmatization:
        print("Aplicando lemmatización...")
        df['processed_text'] = df['processed_text'].apply(lemmatize_text)
    
    # 6. Crear etiquetas de sentimiento
    df = create_sentiment_labels(df)
    
    # 7. Filtrar textos que quedaron vacíos después del procesamiento
    initial_count = len(df)
    df = df[df['processed_text'].str.len() > 0]
    empty_removed = initial_count - len(df)
    if empty_removed > 0:
        print(f"Textos vacíos removidos después del procesamiento: {empty_removed}")
    
    print(f"=== PREPROCESAMIENTO COMPLETADO ===")
    print(f"Registros finales: {len(df)}")
    
    return df

def split_dataset(data, test_size=0.2, random_state=42):
    """División básica del dataset"""
    from sklearn.model_selection import train_test_split
    train_data, test_data = train_test_split(
        data, 
        test_size=test_size, 
        random_state=random_state,
        stratify=data['sentiment'] if 'sentiment' in data.columns else None
    )
    return train_data, test_data

def split_data(df, test_size=0.2, val_size=0.1, random_state=42):
    """Divide los datos en entrenamiento, validación y prueba"""
    # Primero dividir en train+val y test
    train_val, test = train_test_split(
        df, 
        test_size=test_size, 
        random_state=random_state, 
        stratify=df['sentiment'] if 'sentiment' in df.columns else None
    )
    
    # Luego dividir train+val en train y val
    val_size_adjusted = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val, 
        test_size=val_size_adjusted, 
        random_state=random_state,
        stratify=train_val['sentiment'] if 'sentiment' in train_val.columns else None
    )
    
    print(f"División de datos:")
    print(f"  Entrenamiento: {len(train):,} registros ({len(train)/len(df)*100:.1f}%)")
    print(f"  Validación: {len(val):,} registros ({len(val)/len(df)*100:.1f}%)")
    print(f"  Prueba: {len(test):,} registros ({len(test)/len(df)*100:.1f}%)")
    
    return train, val, test

def save_processed_data(train, val, test, output_dir='data/processed'):
    """Guarda los datos procesados en archivos CSV"""
    import os
    
    # Crear directorio si no existe
    os.makedirs(output_dir, exist_ok=True)
    
    # Guardar datasets
    train.to_csv(f'{output_dir}/train.csv', index=False)
    val.to_csv(f'{output_dir}/val.csv', index=False)
    test.to_csv(f'{output_dir}/test.csv', index=False)
    
    print(f"Datos guardados en {output_dir}/")
    print(f"  train.csv: {len(train):,} registros")
    print(f"  val.csv: {len(val):,} registros")
    print(f"  test.csv: {len(test):,} registros")

def preprocess_data(file_path):
    """Función principal de preprocesamiento (mantenida para compatibilidad)"""
    data = load_data(file_path)
    if data is None:
        return None
    
    data = handle_missing_values(data)
    
    # Verificar si existe la columna 'review'
    if 'review' in data.columns:
        data['cleaned_text'] = data['review'].apply(clean_text)
    else:
        print("Columna 'review' no encontrada. Verificar estructura del dataset.")
        return None
    
    return data

def get_text_statistics(df, text_col='processed_text'):
    """Obtiene estadísticas del texto procesado"""
    if text_col not in df.columns:
        print(f"Columna '{text_col}' no encontrada")
        return None
    
    df_temp = df.copy()
    df_temp['text_length'] = df_temp[text_col].str.len()
    df_temp['word_count'] = df_temp[text_col].str.split().str.len()
    
    stats = {
        'total_reviews': len(df_temp),
        'avg_char_length': df_temp['text_length'].mean(),
        'median_char_length': df_temp['text_length'].median(),
        'avg_word_count': df_temp['word_count'].mean(),
        'median_word_count': df_temp['word_count'].median(),
        'min_char_length': df_temp['text_length'].min(),
        'max_char_length': df_temp['text_length'].max(),
    }
    
    print(f"=== ESTADÍSTICAS DE TEXTO ===")
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"{key}: {value:.2f}")
        else:
            print(f"{key}: {value:,}")
    
    return stats