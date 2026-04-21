# ============================================================
#  PASO 7 — DASHBOARD INTERACTIVO
#  Ejecutar en VS Code con Python
#  Requiere los archivos generados por el script de Colab
# ============================================================

# ── Instalación (terminal de VS Code) ───────────────────────
# pip install dash dash-bootstrap-components pandas plotly joblib
# pip install dash dash-bootstrap-components pandas plotly joblib scikit-learn

import dash
from dash import dcc, html, dash_table, Input, Output, callback
import dash_bootstrap_components as dbc
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib, os

# ============================================================
# CONFIGURACIÓN DE RUTAS
# ── Ajusta esta ruta a donde descargaste los archivos de Colab
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # Misma carpeta que este script

def load(filename):
    path = os.path.join(BASE_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ Archivo no encontrado: {path}\n"
                                f"   Descarga los archivos generados en Colab y colócalos en:\n"
                                f"   {BASE_DIR}")
    return path

# ============================================================
# CARGA DE DATOS
# ============================================================
metricas_df = pd.read_csv(load('metricas_modelos.csv'))
val_df       = pd.read_csv(load('validacion_con_predicciones.csv'))
oos_df       = pd.read_csv(load('predicciones_fuera_muestra.csv'))
train_df     = pd.read_csv(load('base_entrenamiento.csv'))
oos_raw_df   = pd.read_csv(load('base_fuera_muestra.csv'))

# ── Preparar datos ───────────────────────────────────────────
mejor_modelo_nombre = metricas_df.loc[metricas_df['AUC'].idxmax(), 'Modelo']
metricas_mejor = metricas_df[metricas_df['Modelo'] == mejor_modelo_nombre].iloc[0]

COLS_NUM = ['compras_6m', 'avances_6m', 'llamadas_3m', 'antiguedad', 'edad']
COLS_BIN = ['franquicia_mc', 'franquicia_visa', 'franquicia_diners']

# Paleta de colores
COLOR_PAGA    = '#2ecc71'
COLOR_NO_PAGA = '#e74c3c'
COLOR_PRIMARY = '#3498db'
COLOR_DARK    = '#2c3e50'
COLOR_LIGHT   = '#ecf0f1'

# ============================================================
# FIGURAS REUTILIZABLES
# ============================================================

# ── Distribución del target ──────────────────────────────────
target_counts = train_df['respuesta_real'].value_counts().rename({1.0: 'Paga (1)', 0.0: 'No paga (0)'})
fig_target = px.pie(
    values=target_counts.values,
    names=target_counts.index,
    color=target_counts.index,
    color_discrete_map={'Paga (1)': COLOR_PAGA, 'No paga (0)': COLOR_NO_PAGA},
    hole=0.4,
    title='Distribución de la Variable Objetivo'
)
fig_target.update_traces(textposition='outside', textinfo='percent+label')
fig_target.update_layout(showlegend=False, margin=dict(t=50, b=20, l=20, r=20))

# ── Comparación de métricas ──────────────────────────────────
metricas_long = metricas_df.melt(id_vars='Modelo', var_name='Métrica', value_name='Score')
fig_metricas = px.bar(
    metricas_long, x='Modelo', y='Score', color='Métrica', barmode='group',
    title='Comparación de Métricas por Modelo',
    color_discrete_sequence=px.colors.qualitative.Set2
)
fig_metricas.update_layout(yaxis_range=[0, 1.1])
fig_metricas.add_hline(y=0.5, line_dash='dash', line_color='red',
                        annotation_text='Línea base', annotation_position='top right')

# ── Distribución de probabilidades OOS ──────────────────────
fig_proba_oos = px.histogram(
    oos_df, x='probabilidad_pago', nbins=40,
    color_discrete_sequence=[COLOR_PRIMARY],
    title='Distribución de Probabilidad de Pago (OOS)',
    labels={'probabilidad_pago': 'Probabilidad de Pago', 'count': 'Clientes'}
)
fig_proba_oos.add_vline(x=0.5, line_dash='dash', line_color='red',
                         annotation_text='Umbral 0.5')

# ── Segmentación de riesgo OOS ───────────────────────────────
seg_counts = oos_df['segmento_riesgo'].value_counts().reset_index()
seg_counts.columns = ['Segmento', 'Clientes']
color_seg = {'Bajo Riesgo': COLOR_PAGA, 'Riesgo Medio': '#f39c12', 'Alto Riesgo': COLOR_NO_PAGA}
fig_segmento = px.bar(
    seg_counts, x='Segmento', y='Clientes', color='Segmento',
    color_discrete_map=color_seg,
    title='Segmentación de Riesgo — Clientes OOS',
    text='Clientes'
)
fig_segmento.update_traces(textposition='outside')
fig_segmento.update_layout(showlegend=False)

# ── KPIs ─────────────────────────────────────────────────────
pct_paga_oos   = (oos_df['prediccion_pago'] == 1).mean() * 100
pct_riesgo_oos = (oos_df['segmento_riesgo'] == 'Alto Riesgo').mean() * 100

# ============================================================
# APP DASH
# ============================================================
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.FLATLY],
    title='Dashboard — Predicción de Pago'
)

# ── Helpers de tarjeta KPI ───────────────────────────────────
def kpi_card(titulo, valor, color, icono='📊'):
    return dbc.Card(
        dbc.CardBody([
            html.P(f"{icono} {titulo}", className='text-muted mb-1', style={'fontSize': '0.85rem'}),
            html.H3(valor, className='mb-0', style={'color': color, 'fontWeight': 'bold'})
        ]),
        className='shadow-sm h-100'
    )

# ============================================================
# LAYOUT
# ============================================================
app.layout = dbc.Container([

    # ── HEADER ─────────────────────────────────────────────
    dbc.Row([
        dbc.Col([
            html.H1('🏦 Predicción de Pago de Cuota', className='mb-0',
                    style={'color': COLOR_DARK, 'fontWeight': 'bold'}),
            html.P(f"Modelo: {mejor_modelo_nombre}  |  Datos de entrenamiento: {len(train_df):,} registros  |  "
                   f"Fuera de muestra: {len(oos_df):,} registros",
                   className='text-muted')
        ])
    ], className='mt-4 mb-3'),

    html.Hr(),

    # ── KPIs ───────────────────────────────────────────────
    dbc.Row([
        dbc.Col(kpi_card('AUC del Modelo',     f"{metricas_mejor['AUC']:.4f}",      COLOR_PRIMARY, '🎯'), md=2),
        dbc.Col(kpi_card('F1 Score',           f"{metricas_mejor['F1']:.4f}",       '#9b59b6',     '⚖️'), md=2),
        dbc.Col(kpi_card('Recall',             f"{metricas_mejor['Recall']:.4f}",   '#e67e22',     '🔍'), md=2),
        dbc.Col(kpi_card('Precision',          f"{metricas_mejor['Precision']:.4f}",'#1abc9c',     '🎯'), md=2),
        dbc.Col(kpi_card('% Pagan (OOS)',      f"{pct_paga_oos:.1f}%",             COLOR_PAGA,    '✅'), md=2),
        dbc.Col(kpi_card('% Alto Riesgo (OOS)',f"{pct_riesgo_oos:.1f}%",           COLOR_NO_PAGA, '⚠️'), md=2),
    ], className='mb-4'),

    # ── TAB LAYOUT ────────────────────────────────────────
    dbc.Tabs([

        # ════ TAB 1: DATOS EXPLORATORIOS ═════════════════
        dbc.Tab(label='📊 Datos & EDA', tab_id='tab-eda', children=[
            dbc.Row([
                dbc.Col(dcc.Graph(figure=fig_target), md=4),
                dbc.Col([
                    html.H5('Distribución de Variable Numérica', className='mt-3'),
                    dcc.Dropdown(
                        id='dd-variable-num',
                        options=[{'label': c, 'value': c} for c in COLS_NUM],
                        value='compras_6m',
                        clearable=False
                    ),
                    dcc.Graph(id='graph-distribucion-num')
                ], md=8)
            ], className='mt-3'),
            dbc.Row([
                dbc.Col([
                    html.H5('Tasa de Pago por Franquicia'),
                    dcc.Dropdown(
                        id='dd-franquicia',
                        options=[{'label': c, 'value': c} for c in COLS_BIN],
                        value='franquicia_mc',
                        clearable=False
                    ),
                    dcc.Graph(id='graph-franquicia')
                ], md=6),
                dbc.Col([
                    html.H5('Correlación con Respuesta Real'),
                    dcc.Graph(id='graph-correlacion')
                ], md=6)
            ], className='mt-3')
        ]),

        # ════ TAB 2: MÉTRICAS DEL MODELO ═════════════════
        dbc.Tab(label='🤖 Métricas del Modelo', tab_id='tab-modelo', children=[
            dbc.Row([
                dbc.Col(dcc.Graph(figure=fig_metricas), md=8),
                dbc.Col([
                    html.H5('Tabla de Métricas', className='mt-3'),
                    dash_table.DataTable(
                        data=metricas_df.round(4).to_dict('records'),
                        columns=[{'name': c, 'id': c} for c in metricas_df.columns],
                        style_table={'overflowX': 'auto'},
                        style_header={'backgroundColor': COLOR_DARK, 'color': 'white', 'fontWeight': 'bold'},
                        style_cell={'textAlign': 'center', 'padding': '8px'},
                        style_data_conditional=[
                            {'if': {'row_index': metricas_df['AUC'].idxmax()},
                             'backgroundColor': '#d5f5e3', 'fontWeight': 'bold'}
                        ]
                    )
                ], md=4)
            ], className='mt-3'),
            dbc.Row([
                dbc.Col([
                    html.H5('Distribución de Probabilidades (Validación)'),
                    dcc.Graph(id='graph-proba-val')
                ], md=6),
                dbc.Col([
                    html.H5('Matriz de Confusión — Mejor Modelo'),
                    dcc.Graph(id='graph-confusion')
                ], md=6)
            ], className='mt-3')
        ]),

        # ════ TAB 3: PREDICCIONES OOS ════════════════════
        dbc.Tab(label='🔮 Predicciones OOS', tab_id='tab-oos', children=[
            dbc.Row([
                dbc.Col(dcc.Graph(figure=fig_proba_oos), md=6),
                dbc.Col(dcc.Graph(figure=fig_segmento),  md=6)
            ], className='mt-3'),
            dbc.Row([
                dbc.Col([
                    html.H5('Filtrar por Segmento de Riesgo:'),
                    dcc.Dropdown(
                        id='dd-segmento',
                        options=[{'label': 'Todos', 'value': 'Todos'}] +
                                [{'label': s, 'value': s}
                                 for s in ['Bajo Riesgo', 'Riesgo Medio', 'Alto Riesgo']],
                        value='Todos',
                        clearable=False
                    ),
                    html.Br(),
                    dash_table.DataTable(
                        id='tabla-oos',
                        columns=[{'name': c, 'id': c} for c in oos_df.columns],
                        page_size=15,
                        style_table={'overflowX': 'auto'},
                        style_header={'backgroundColor': COLOR_DARK, 'color': 'white', 'fontWeight': 'bold'},
                        style_cell={'textAlign': 'center', 'padding': '6px', 'fontSize': '0.85rem'},
                        style_data_conditional=[
                            {'if': {'filter_query': '{prediccion_pago} = 0'},
                             'backgroundColor': '#fde8e8'},
                            {'if': {'filter_query': '{prediccion_pago} = 1'},
                             'backgroundColor': '#e8f8ee'}
                        ],
                        export_format='csv'
                    )
                ])
            ], className='mt-3')
        ])

    ], id='tabs', active_tab='tab-eda'),

    # ── FOOTER ─────────────────────────────────────────────
    html.Hr(),
    html.P('Dashboard generado automáticamente · Modelo de predicción de pago de cuota',
           className='text-muted text-center')

], fluid=True)

# ============================================================
# CALLBACKS
# ============================================================

@app.callback(
    Output('graph-distribucion-num', 'figure'),
    Input('dd-variable-num', 'value')
)
def update_dist(col):
    df_plot = train_df[[col, 'respuesta_real']].dropna()
    df_plot['Clase'] = df_plot['respuesta_real'].map({1.0: 'Paga (1)', 0.0: 'No paga (0)'})
    fig = px.histogram(
        df_plot, x=col, color='Clase', barmode='overlay', nbins=35,
        color_discrete_map={'Paga (1)': COLOR_PAGA, 'No paga (0)': COLOR_NO_PAGA},
        opacity=0.75,
        title=f'Distribución de {col} por Clase'
    )
    return fig


@app.callback(
    Output('graph-franquicia', 'figure'),
    Input('dd-franquicia', 'value')
)
def update_franquicia(col):
    df_cross = pd.crosstab(train_df[col], train_df['respuesta_real'], normalize='index') * 100
    df_cross.columns = ['No paga (0)', 'Paga (1)']
    df_cross = df_cross.reset_index()
    df_long = df_cross.melt(id_vars=col, var_name='Clase', value_name='Pct')
    df_long[col] = df_long[col].map({0.0: f'{col}=0', 1.0: f'{col}=1'})
    fig = px.bar(
        df_long, x=col, y='Pct', color='Clase', barmode='group',
        color_discrete_map={'Paga (1)': COLOR_PAGA, 'No paga (0)': COLOR_NO_PAGA},
        title=f'Tasa de Pago por {col}', text_auto='.1f'
    )
    fig.update_layout(yaxis_title='%', yaxis_range=[0, 105])
    return fig


@app.callback(
    Output('graph-correlacion', 'figure'),
    Input('tabs', 'active_tab')
)
def update_corr(_):
    cols = COLS_NUM + COLS_BIN + ['respuesta_real']
    corr = train_df[cols].corr()['respuesta_real'].drop('respuesta_real').sort_values()
    colors = [COLOR_NO_PAGA if v < 0 else COLOR_PAGA for v in corr.values]
    fig = go.Figure(go.Bar(
        x=corr.values, y=corr.index, orientation='h',
        marker_color=colors
    ))
    fig.update_layout(
        title='Correlación con respuesta_real',
        xaxis_title='Correlación', yaxis_title='Variable'
    )
    fig.add_vline(x=0, line_dash='dash', line_color='black')
    return fig


@app.callback(
    Output('graph-proba-val', 'figure'),
    Input('tabs', 'active_tab')
)
def update_proba_val(_):
    df_plot = val_df.copy()
    df_plot['Clase'] = df_plot['real'].map({1.0: 'Paga (1)', 0.0: 'No paga (0)'})
    fig = px.histogram(
        df_plot, x='probabilidad', color='Clase', barmode='overlay',
        nbins=40, opacity=0.75,
        color_discrete_map={'Paga (1)': COLOR_PAGA, 'No paga (0)': COLOR_NO_PAGA},
        title='Distribución de Probabilidades — Set de Validación'
    )
    fig.add_vline(x=0.5, line_dash='dash', line_color='black', annotation_text='Umbral')
    return fig


@app.callback(
    Output('graph-confusion', 'figure'),
    Input('tabs', 'active_tab')
)
def update_confusion(_):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(val_df['real'], val_df['prediccion'])
    fig = px.imshow(
        cm, text_auto=True,
        x=['Predicho: No paga', 'Predicho: Paga'],
        y=['Real: No paga',     'Real: Paga'],
        color_continuous_scale='Blues',
        title=f'Matriz de Confusión — {mejor_modelo_nombre}'
    )
    fig.update_layout(coloraxis_showscale=False)
    return fig


@app.callback(
    Output('tabla-oos', 'data'),
    Input('dd-segmento', 'value')
)
def filtrar_oos(segmento):
    if segmento == 'Todos':
        return oos_df.to_dict('records')
    return oos_df[oos_df['segmento_riesgo'] == segmento].to_dict('records')


# ============================================================
# EJECUTAR
# ============================================================
if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 Dashboard iniciando...")
    print("   Abre tu navegador en: http://127.0.0.1:8050")
    print("   Presiona Ctrl+C para detener")
    print("="*60 + "\n")
    app.run(debug=True, port=8050)