# ============================================================================
# PIPELINE COMPLETO: EDA + ETL + FEATURE ENGINEERING
# Estilo profesional (basado en dashboard)
# ============================================================================
# Requiere: pip install pandas numpy matplotlib seaborn plotly dash
# Ejecutar: python pipeline_completo_visual.py
# ============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

# ============================================================================
# CONFIGURACIÓN GLOBAL
# ============================================================================
COLOR_PRIMARY = '#3498db'
COLOR_SUCCESS = '#2ecc71'
COLOR_DANGER = '#e74c3c'
COLOR_WARNING = '#f39c12'
COLOR_DARK = '#2c3e50'
COLOR_LIGHT = '#ecf0f1'

FIG_SIZE = (12, 6)
DPI = 100


# ============================================================================
# CARGA Y VALIDACIÓN INICIAL
# ============================================================================
def load_data(filepath):
    """Carga el CSV con manejo de errores"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"❌ Archivo no encontrado: {filepath}")
    df = pd.read_csv(filepath)
    print(f"✅ Cargado: {filepath} → {df.shape[0]:,} filas, {df.shape[1]} columnas")
    return df


# ============================================================================
# EDA VISUAL (como el dashboard)
# ============================================================================
def eda_visual(df):
    """Genera gráficos exploratorios"""
    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=('Nulos por columna', 'Duplicados', 'Distribución Target',
                        'Boxplots (outliers)', 'Correlaciones', 'Top variables'),
        specs=[[{'type': 'bar'}, {'type': 'bar'}, {'type': 'pie'}],
               [{'type': 'box'}, {'type': 'heatmap'}, {'type': 'bar'}]]
    )

    # 1. Nulos
    nulos = df.isnull().sum()
    nulos = nulos[nulos > 0].sort_values()
    if len(nulos) > 0:
        fig.add_trace(go.Bar(x=nulos.values, y=nulos.index, orientation='h',
                             marker_color=COLOR_DANGER), row=1, col=1)

    # 2. Duplicados
    dup = df.duplicated().sum()
    fig.add_trace(go.Bar(x=['Duplicados'], y=[dup], marker_color=COLOR_WARNING), row=1, col=2)

    # 3. Distribución target
    if 'respuesta_real' in df.columns:
        target_counts = df['respuesta_real'].dropna().value_counts()
        fig.add_trace(go.Pie(labels=target_counts.index, values=target_counts.values,
                             marker_colors=[COLOR_DANGER, COLOR_SUCCESS]), row=1, col=3)

    # 4. Boxplots
    num_cols = ['compras_6m', 'avances_6m', 'llamadas_3m']
    for i, col in enumerate(num_cols[:3]):
        fig.add_trace(go.Box(y=df[col].dropna(), name=col, marker_color=COLOR_PRIMARY), row=2, col=1)

    # 5. Correlaciones
    corr_cols = ['compras_6m', 'avances_6m', 'llamadas_3m', 'antiguedad', 'edad', 'respuesta_real']
    corr = df[corr_cols].corr()
    fig.add_trace(go.Heatmap(z=corr.values, x=corr.columns, y=corr.columns,
                             colorscale='RdBu', zmid=0), row=2, col=2)

    # 6. Top valores únicos
    n_unique = df.nunique().sort_values(ascending=False).head(10)
    fig.add_trace(go.Bar(x=n_unique.index, y=n_unique.values, marker_color=COLOR_SUCCESS), row=2, col=3)

    fig.update_layout(height=800, title_text="📊 Análisis Exploratorio (EDA)", showlegend=False)
    fig.show()

    # Resumen en consola
    print("\n" + "=" * 60)
    print("📊 RESUMEN EDA")
    print("=" * 60)
    print(f"  Filas: {df.shape[0]:,}")
    print(f"  Columnas: {df.shape[1]}")
    print(f"  Nulos totales: {df.isnull().sum().sum():,}")
    print(f"  Duplicados: {df.duplicated().sum():,}")
    if 'respuesta_real' in df.columns:
        print(f"  Target balance: {df['respuesta_real'].value_counts(normalize=True).to_dict()}")


# ============================================================================
# LIMPIEZA (ETL)
# ============================================================================
def limpiar_datos(df):
    """Aplica todas las transformaciones de limpieza"""
    print("\n" + "=" * 60)
    print("🧹 EJECUTANDO ETL")
    print("=" * 60)

    df_clean = df.copy()

    # Normalizar nombres
    df_clean.columns = df_clean.columns.str.strip().str.lower().str.replace(' ', '_')
    print("  ✅ Nombres normalizados")

    # Eliminar duplicados
    antes = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    print(f"  ✅ Duplicados eliminados: {antes - len(df_clean):,}")

    # Eliminar ID
    df_clean = df_clean.drop(columns=['id'], errors='ignore')
    print("  ✅ Columna 'id' eliminada")

    # Tratamiento de nulos
    cols_binarias = ['franquicia_mc', 'franquicia_visa', 'franquicia_diners']
    for col in cols_binarias:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])

    cols_continuas = ['compras_6m', 'avances_6m', 'llamadas_3m', 'antiguedad', 'edad']
    for col in cols_continuas:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    if 'fecha' in df_clean.columns:
        df_clean['fecha'] = df_clean['fecha'].fillna(df_clean['fecha'].mode()[0])

    if 'respuesta_real' in df_clean.columns:
        antes = len(df_clean)
        df_clean = df_clean.dropna(subset=['respuesta_real'])
        print(f"  ✅ Filas con target nulo eliminadas: {antes - len(df_clean):,}")

    print(f"  ✅ Nulos tratados. Filas restantes: {len(df_clean):,}")

    # Corregir tipos
    for col in df_clean.columns:
        if df_clean[col].dtype == 'float64':
            df_clean[col] = df_clean[col].astype(int)
    print("  ✅ Tipos corregidos (float → int)")

    # Winsorización
    for col in ['compras_6m', 'avances_6m', 'llamadas_3m']:
        if col in df_clean.columns:
            Q1, Q3 = df_clean[col].quantile(0.25), df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            lim_inf, lim_sup = int(Q1 - 1.5 * IQR), int(Q3 + 1.5 * IQR)
            df_clean[col] = np.clip(df_clean[col], lim_inf, lim_sup)
    print("  ✅ Winsorización aplicada")

    return df_clean


# ============================================================================
# FEATURE ENGINEERING
# ============================================================================
def feature_engineering(df):
    """Crea variables derivadas"""
    print("\n" + "=" * 60)
    print("⚙️ FEATURE ENGINEERING")
    print("=" * 60)

    df_feat = df.copy()

    # Transformar fecha
    if 'fecha' in df_feat.columns:
        df_feat['anio'] = df_feat['fecha'] // 100
        df_feat['mes'] = df_feat['fecha'] % 100
        meses = {1: 'Enero', 2: 'Febrero', 3: 'Marzo', 4: 'Abril', 5: 'Mayo', 6: 'Junio',
                 7: 'Julio', 8: 'Agosto', 9: 'Septiembre', 10: 'Octubre', 11: 'Noviembre', 12: 'Diciembre'}
        df_feat['nombre_mes'] = df_feat['mes'].map(meses).str.capitalize()
        print("  ✅ Fecha desglosada en año, mes, nombre_mes")

    # Total franquicias
    cols_franq = ['franquicia_mc', 'franquicia_visa', 'franquicia_diners']
    if all(c in df_feat.columns for c in cols_franq):
        df_feat['total_franquicias'] = df_feat[cols_franq].sum(axis=1)
        print("  ✅ total_franquicias creada")

    # Ratio avances/compras
    if 'avances_6m' in df_feat.columns and 'compras_6m' in df_feat.columns:
        df_feat['ratio_avances_compras'] = np.where(
            df_feat['compras_6m'] > 0,
            (df_feat['avances_6m'] / df_feat['compras_6m']).round(2),
            0
        )
        print("  ✅ ratio_avances_compras creada")

    # Cliente activo
    if 'compras_6m' in df_feat.columns:
        mediana = df_feat['compras_6m'].median()
        df_feat['cliente_activo'] = (df_feat['compras_6m'] > mediana).astype(int)
        print(f"  ✅ cliente_activo creado (umbral: {mediana})")

    # Segmento edad
    if 'edad' in df_feat.columns:
        df_feat['segmento_edad'] = pd.cut(df_feat['edad'], bins=[17, 30, 45, 74],
                                          labels=['Joven', 'Adulto', 'Senior']).astype(str)
        print("  ✅ segmento_edad creado")

    return df_feat


# ============================================================================
# VALIDACIÓN FINAL VISUAL
# ============================================================================
def validacion_final(df_original, df_limpio):
    """Compara calidad antes/después"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("📈 Validación de Calidad", fontsize=14, fontweight='bold')

    # Nulos antes/después
    nulos_antes = df_original.isnull().sum().sum()
    nulos_despues = df_limpio.isnull().sum().sum()
    axes[0].bar(['Original', 'Limpio'], [nulos_antes, nulos_despues],
                color=[COLOR_DANGER, COLOR_SUCCESS])
    axes[0].set_title('Total de valores nulos')
    axes[0].set_ylabel('Cantidad')

    # Distribución target
    if 'respuesta_real' in df_limpio.columns:
        target = df_limpio['respuesta_real'].value_counts()
        axes[1].pie(target.values, labels=['No paga (0)', 'Paga (1)'],
                    autopct='%1.1f%%', colors=[COLOR_DANGER, COLOR_SUCCESS],
                    startangle=90, explode=(0.05, 0))
        axes[1].set_title(f'Target final (n={len(df_limpio):,})')

    plt.tight_layout()
    plt.show()

    # Resumen
    print("\n" + "=" * 60)
    print("✅ VALIDACIÓN FINAL")
    print("=" * 60)
    print(f"  Filas finales: {len(df_limpio):,}")
    print(f"  Columnas finales: {df_limpio.shape[1]}")
    print(f"  Nulos: {df_limpio.isnull().sum().sum()}")
    print(f"  Duplicados: {df_limpio.duplicated().sum()}")
    if 'respuesta_real' in df_limpio.columns:
        pct_1 = (df_limpio['respuesta_real'] == 1).mean() * 100
        print(f"  Target balance: {pct_1:.1f}% clase 1 / {100 - pct_1:.1f}% clase 0")


# ============================================================================
# GUARDADO
# ============================================================================
def guardar_dataset(df, filename):
    """Guarda CSV con encoding UTF-8"""
    df.to_csv(filename, index=False, encoding='utf-8-sig')
    print(f"  💾 Guardado: {filename}")
    return filename


# ============================================================================
# PIPELINE PRINCIPAL
# ============================================================================
def main():
    print("=" * 60)
    print("🚀 PIPELINE COMPLETO: EDA + ETL + FEATURE ENGINEERING")
    print("=" * 60)

    # 1. Cargar
    df_raw = load_data("base_entrenamiento.csv")

    # 2. EDA visual
    eda_visual(df_raw)

    # 3. Limpiar
    df_clean = limpiar_datos(df_raw)

    # 4. Feature engineering
    df_final = feature_engineering(df_clean)

    # 5. Validar
    validacion_final(df_raw, df_final)

    # 6. Guardar
    guardar_dataset(df_clean, "base_entrenamiento_limpia.csv")
    guardar_dataset(df_final, "base_lista_para_modelo.csv")

    print("\n" + "=" * 60)
    print("🎉 PIPELINE COMPLETADO EXITOSAMENTE")
    print("=" * 60)
    print("  Archivos generados:")
    print("    📄 base_entrenamiento_limpia.csv")
    print("    📄 base_lista_para_modelo.csv")
    print("\n  Listo para entrenar el modelo 🤖")


if __name__ == "__main__":
    main()