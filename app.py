import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="DataCo SCM Intelligence | Predicción de Retrasos ERP",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom executive CSS
st.markdown("""
<style>
    .block-container { padding-top: 1.4rem; padding-bottom: 1.5rem; }
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #047857 100%);
        padding: 1.35rem 1.8rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.1rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.18);
    }
    .hero-banner h1 { font-size: 1.65rem; margin: 0 0 0.3rem 0; color: #FFFFFF; font-weight: 800; }
    .hero-banner p { font-size: 0.95rem; margin: 0; color: #E2E8F0; }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #1D4ED8;
        border-radius: 10px;
        padding: 0.85rem 1.05rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
    }
    .kpi-label { font-size: 0.78rem; color: #64748B; font-weight: 600; text-transform: uppercase; }
    .kpi-val { font-size: 1.45rem; color: #0F172A; font-weight: 800; margin-top: 2px; }
    .kpi-sub { font-size: 0.76rem; color: #047857; margin-top: 2px; }
    .pred-box-high {
        background: #FEF2F2; border: 2px solid #DC2626; border-radius: 12px;
        padding: 1rem 1.2rem; text-align: center;
    }
    .pred-box-med {
        background: #FFFBEB; border: 2px solid #D97706; border-radius: 12px;
        padding: 1rem 1.2rem; text-align: center;
    }
    .pred-box-low {
        background: #ECFDF5; border: 2px solid #059669; border-radius: 12px;
        padding: 1rem 1.2rem; text-align: center;
    }
</style>
""", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

@st.cache_resource
def load_artifacts():
    with open(os.path.join(MODELS_DIR, "project_artifacts.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    prep = joblib.load(os.path.join(MODELS_DIR, "preprocessor.joblib"))
    models = {
        "Regresión Logística": joblib.load(os.path.join(MODELS_DIR, "logistic_regression.joblib")),
        "XGBoost Classifier": joblib.load(os.path.join(MODELS_DIR, "xgboost_model.joblib")),
        "Red Neuronal Profunda (MLP)": joblib.load(os.path.join(MODELS_DIR, "mlp_neural_net.joblib")),
    }
    return meta, prep, models

meta, preprocessor, models = load_artifacts()

# Sidebar
with st.sidebar:
    st.markdown("### 🏭 DataCo Smart SCM")
    st.caption("PROYECTO INTEGRADOR — ACA N° 1\nAprendizaje Automático & Redes Neuronales\n**CUN — Especialización en IA**")
    st.divider()
    threshold = st.slider(
        "🎚️ Umbral Operativo de Alerta SLA",
        min_value=0.25, max_value=0.80, value=0.50, step=0.05,
        help="Probabilidad mínima para disparar alerta preventiva de retraso logístico."
    )
    primary_model_name = st.selectbox(
        "🏆 Modelo Rector para Decisión",
        options=["XGBoost Classifier", "Red Neuronal Profunda (MLP)", "Regresión Logística"],
        index=0
    )
    st.divider()
    st.markdown("**Equipo Investigador (Grupo 6):**")
    st.caption(
        "• Jesús Arley Mora Tejada\n"
        "• Elsa Matilde Ojeda Herrera\n"
        "• Angie Juliana Pinilla Flórez\n"
        "• Angela Susana Sandoval Tellez\n"
        "• Edwin Alexander Quimbay Lamprea\n\n"
        "**Docente:** Hamilton Rivera Flor"
    )

# Hero Banner
st.markdown("""
<div class="hero-banner">
    <h1>🚚 Sistema Inteligente de Predicción de Retrasos Logísticos ERP (DataCo Supply Chain)</h1>
    <p>Evaluación comparativa en tiempo real con <b>Regresión Logística</b>, <b>XGBoost</b> y <b>Red Neuronal Profunda (MLP 64→32)</b> entrenados sobre 172.765 despachos globales sin fuga de datos.</p>
</div>
""", unsafe_allow_html=True)

# Top KPI row
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""<div class="kpi-card">
        <div class="kpi-label">Registros ERP Procesados</div>
        <div class="kpi-val">{meta['total_raw_rows']:,}</div>
        <div class="kpi-sub">{meta['active_shipped_rows']:,} envíos efectivos (Train/Test por Orden)</div>
    </div>""", unsafe_allow_html=True)
with k2:
    st.markdown(f"""<div class="kpi-card" style="border-left-color:#DC2626;">
        <div class="kpi-label">Tasa Base de Incumplimiento SLA</div>
        <div class="kpi-val">{meta['global_prior']*100:.1f}%</div>
        <div class="kpi-sub">First Class alcanza 95,3% de retraso histórico</div>
    </div>""", unsafe_allow_html=True)
with k3:
    xgb_m = meta['metrics']['XGBoost Classifier']
    st.markdown(f"""<div class="kpi-card" style="border-left-color:#059669;">
        <div class="kpi-label">Mejor ROC-AUC / PR-AUC (XGBoost)</div>
        <div class="kpi-val">{xgb_m['ROC_AUC']:.4f} / {xgb_m['PR_AUC']:.4f}</div>
        <div class="kpi-sub">F1-Score: {xgb_m['F1_Score']:.4f} | Precisión: {xgb_m['Precision']*100:.1f}%</div>
    </div>""", unsafe_allow_html=True)
with k4:
    mlp_m = meta['metrics']['Red Neuronal Profunda (MLP)']
    st.markdown(f"""<div class="kpi-card" style="border-left-color:#7C3AED;">
        <div class="kpi-label">Mayor Sensibilidad (Red Neuronal MLP)</div>
        <div class="kpi-val">{mlp_m['Recall']*100:.1f}% Recall</div>
        <div class="kpi-sub">F1-Score: {mlp_m['F1_Score']:.4f} | ROC-AUC: {mlp_m['ROC_AUC']:.4f}</div>
    </div>""", unsafe_allow_html=True)

st.write("")
tab_sim, tab_comp, tab_eda = st.tabs([
    "🎯 1. Simulador Predictivo ERP en Tiempo Real",
    "📊 2. Evaluación Comparativa de los 3 Modelos",
    "🌎 3. Inteligencia de Negocio & Diagnóstico SCM"
])

# ==============================================================================
# TAB 1: REAL-TIME SIMULATOR
# ==============================================================================
with tab_sim:
    st.markdown("#### Configure los parámetros de una orden ERP antes de su despacho para estimar el riesgo de entrega tardía")

    # Quick scenario presets
    p_col1, p_col2, p_col3 = st.columns(3)
    if "preset" not in st.session_state:
        st.session_state.preset = "custom"
    with p_col1:
        if st.button("⚡ Escenario Crítico: Envío Urgente First Class (1 día SLA)", use_container_width=True):
            st.session_state.preset = "high"
    with p_col2:
        if st.button("⚖️ Escenario Intermedio: Same Day / Ruta Internacional", use_container_width=True):
            st.session_state.preset = "med"
    with p_col3:
        if st.button("✅ Escenario Estable: Standard Class (4 días SLA)", use_container_width=True):
            st.session_state.preset = "low"

    default_mode_idx = 0 if st.session_state.preset == "high" else (1 if st.session_state.preset == "med" else 3)
    if st.session_state.preset == "custom":
        default_mode_idx = 3

    c_form1, c_form2, c_form3 = st.columns(3)
    with c_form1:
        st.markdown("**📦 Logística y SLA Prometido**")
        shipping_mode = st.selectbox("Modo de Envío (Shipping Mode)", meta['shipping_modes'], index=default_mode_idx)
        default_sched = int(meta['scheduled_days_by_mode'].get(shipping_mode, 4))
        sched_days = st.slider("Días Programados de Despacho (SLA)", min_value=0, max_value=6, value=default_sched)
        market = st.selectbox("Mercado Destino (Market)", meta['markets'], index=2)
        regions_avail = meta['regions_by_market'].get(market, ["Central America"])
        order_region = st.selectbox("Región Logística (Order Region)", regions_avail, index=0)
        countries_avail = meta['countries_by_region'].get(order_region, ["Colombia"])
        order_country = st.selectbox("País Destino", countries_avail, index=0)

    with c_form2:
        st.markdown("**🛒 Detalle Comercial y Producto**")
        dept = st.selectbox("Departamento ERP", meta['departments'], index=3)
        prods_dict = meta['top_products_by_dept'].get(dept, {"Smart watch ": 327.75})
        prod_names = list(prods_dict.keys())
        prod_name = st.selectbox("Producto del Catálogo", prod_names, index=0)
        unit_price = st.number_input("Precio Unitario (USD)", min_value=5.0, max_value=2500.0,
                                     value=float(prods_dict.get(prod_name, 129.99)), step=10.0)
        quantity = st.slider("Cantidad de Unidades del Ítem", min_value=1, max_value=5, value=2)
        discount_rate = st.slider("Tasa de Descuento Aplicada (%)", min_value=0, max_value=25, value=10) / 100.0

    with c_form3:
        st.markdown("**👤 Cliente, Pago y Ventana Temporal**")
        payment_type = st.selectbox("Medio de Pago (Type)", meta['payment_types'], index=1)
        segment = st.selectbox("Segmento CRM Cliente", meta['segments'], index=0)
        order_lines = st.slider("Total de Líneas en la Orden ERP", min_value=1, max_value=10, value=3)
        order_hour = st.slider("Hora de Captura del Pedido (0-23h)", min_value=0, max_value=23, value=16)
        order_dow = st.selectbox("Día de la Semana", options=[0, 1, 2, 3, 4, 5, 6],
                                 format_func=lambda d: ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"][d],
                                 index=4)
        order_month = st.slider("Mes del Año", min_value=1, max_value=12, value=11)

    # Feature engineering matching training pipeline 100%
    item_total = unit_price * quantity * (1.0 - discount_rate)
    profit_ratio = 0.24
    benefit = item_total * profit_ratio
    total_items_order = max(quantity, order_lines * quantity)
    total_sales_order = item_total * max(1.0, order_lines * 0.85)
    is_weekend = 1 if order_dow >= 5 else 0
    is_intl = 0 if order_country in ["Estados Unidos", "EE. UU.", "Puerto Rico"] else 1
    country_rate = meta['country_risk_map'].get(order_country, meta['global_prior'])
    prod_rate = meta['product_risk_map'].get(prod_name, meta['global_prior'])

    input_row = pd.DataFrame([{
        'Days for shipment (scheduled)': sched_days,
        'scheduled_tightness': 1.0 / (sched_days + 1.0),
        'Order Item Quantity': quantity,
        'Order Item Product Price': unit_price,
        'Order Item Discount Rate': discount_rate,
        'Order Item Profit Ratio': profit_ratio,
        'Order Item Total': item_total,
        'Benefit per order': benefit,
        'order_total_items': total_items_order,
        'order_line_count': order_lines,
        'order_total_sales': total_sales_order,
        'Latitude': 18.25,
        'Longitude': -66.03,
        'order_hour': order_hour,
        'order_dayofweek': order_dow,
        'order_month': order_month,
        'is_weekend': is_weekend,
        'hour_sin': float(np.sin(2 * np.pi * order_hour / 24.0)),
        'hour_cos': float(np.cos(2 * np.pi * order_hour / 24.0)),
        'dow_sin': float(np.sin(2 * np.pi * order_dow / 7.0)),
        'dow_cos': float(np.cos(2 * np.pi * order_dow / 7.0)),
        'is_international': is_intl,
        'negative_margin_flag': 1 if benefit < 0 else 0,
        'country_hist_late_rate': country_rate,
        'city_hist_late_rate': country_rate,
        'product_hist_late_rate': prod_rate,
        'customer_order_freq': 4,
        'Shipping Mode': shipping_mode,
        'Type': payment_type,
        'Market': market,
        'Order Region': order_region,
        'Customer Segment': segment,
        'Department Name': dept
    }])

    X_sim = preprocessor.transform(input_row[meta['num_features'] + meta['cat_features']])
    probs = {m_name: float(clf.predict_proba(X_sim)[0, 1]) for m_name, clf in models.items()}

    st.divider()
    st.markdown("#### 🔮 Diagnóstico Predictivo Simultáneo de los 3 Modelos Entrenados")

    mc1, mc2, mc3 = st.columns(3)
    for col_ui, (m_name, prob) in zip([mc1, mc2, mc3], probs.items()):
        is_late = prob >= threshold
        css_cls = "pred-box-high" if prob >= 0.65 else ("pred-box-med" if prob >= threshold else "pred-box-low")
        badge = "🚨 ALTO RIESGO DE RETRASO" if is_late else "✅ ENTREGA A TIEMPO ESTIMADA"
        star = " ⭐ (Modelo Rector)" if m_name == primary_model_name else ""
        with col_ui:
            st.markdown(f"""
            <div class="{css_cls}">
                <div style="font-size:0.86rem;font-weight:700;color:#334155;">{m_name}{star}</div>
                <div style="font-size:2.2rem;font-weight:900;color:#0F172A;margin:6px 0;">{prob*100:.1f}%</div>
                <div style="font-size:0.84rem;font-weight:800;color:#0F172A;">{badge}</div>
                <div style="font-size:0.75rem;color:#475569;margin-top:4px;">Umbral activo: {threshold*100:.0f}% | F1 Test: {meta['metrics'][m_name]['F1_Score']:.4f}</div>
            </div>
            """, unsafe_allow_html=True)

    # Gauge + Prescriptive Action Plan
    g_col, rec_col = st.columns([1.05, 1.35])
    sel_prob = probs[primary_model_name]
    with g_col:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=sel_prob * 100,
            number={'suffix': "%", 'font': {'size': 32}},
            title={'text': f"Probabilidad de Retraso — {primary_model_name}", 'font': {'size': 13}},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "#DC2626" if sel_prob >= threshold else "#059669"},
                'steps': [
                    {'range': [0, threshold * 100], 'color': "#DCFCE7"},
                    {'range': [threshold * 100, 70], 'color': "#FEF3C7"},
                    {'range': [70, 100], 'color': "#FEE2E2"}
                ],
                'threshold': {'line': {'color': "#0F172A", 'width': 4}, 'thickness': 0.8, 'value': threshold * 100}
            }
        ))
        fig_gauge.update_layout(height=250, margin=dict(l=25, r=25, t=45, b=15))
        st.plotly_chart(fig_gauge, use_container_width=True)

    with rec_col:
        st.markdown("#### 📋 Recomendación Prescriptiva para Operaciones SCM / ERP")
        if sel_prob >= 0.70:
            st.error(
                f"**Acción Inmediata Sugerida (Riesgo Crítico {sel_prob*100:.1f}%):**\n"
                f"1. **Reajuste de Promesa SLA:** La modalidad *{shipping_mode}* con ventana de **{sched_days} día(s)** hacia *{order_region}* presenta saturación estructural.\n"
                f"2. **Priorización de Picking (WMS):** Escalar la orden al carril *Fast-Track* en bodega antes del corte de las 14:00 h.\n"
                f"3. **Notificación Proactiva CRM:** Ajustar expectativa de entrega (+1 día hábil) en checkout para evitar reclamación y penalidad."
            )
        elif sel_prob >= threshold:
            st.warning(
                f"**Monitoreo Preventivo Recomendado (Riesgo Moderado {sel_prob*100:.1f}%):**\n"
                f"1. **Consolidación Temprana:** Agrupar las **{order_lines} líneas** de la orden en un único centro de despacho.\n"
                f"2. **Validación de Transportadora:** Confirmar cupo de última milla en *{order_country}* (riesgo histórico país: {country_rate*100:.1f}%)."
            )
        else:
            st.success(
                f"**Despacho Estándar Validado (Riesgo Bajo {sel_prob*100:.1f}%):**\n"
                f"La holgura programada (**{sched_days} días** en *{shipping_mode}*) es consistente con la capacidad real de transporte hacia *{order_country}*. Mantener flujo estándar sin sobrecosto de flete expreso."
            )

# ==============================================================================
# TAB 2: COMPARATIVE EVALUATION OF THE 3 MODELS
# ==============================================================================
with tab_comp:
    st.markdown("#### Comparación Rigurosa en Conjunto de Prueba Independiente (34.272 ítems / 12.580 órdenes no vistas)")
    metrics_rows = []
    for m_name, m_vals in meta['metrics'].items():
        metrics_rows.append({
            "Algoritmo / Familia": m_name,
            "Accuracy": m_vals['Accuracy'],
            "Precision": m_vals['Precision'],
            "Recall (Sensibilidad)": m_vals['Recall'],
            "F1-Score": m_vals['F1_Score'],
            "ROC-AUC": m_vals['ROC_AUC'],
            "PR-AUC": m_vals['PR_AUC'],
            "Brier Loss (↓ mejor)": m_vals['Brier_Score'],
            "Tiempo Entrenamiento (s)": m_vals['Train_Time_s']
        })
    df_met = pd.DataFrame(metrics_rows)
    st.dataframe(df_met, use_container_width=True, hide_index=True)

    ch1, ch2 = st.columns(2)
    with ch1:
        fig_roc = go.Figure()
        palette = {"Regresión Logística": "#2563EB", "XGBoost Classifier": "#059669", "Red Neuronal Profunda (MLP)": "#7C3AED"}
        for m_name, (fpr_l, tpr_l) in meta['roc_curves'].items():
            fig_roc.add_trace(go.Scatter(
                x=fpr_l, y=tpr_l, mode='lines',
                name=f"{m_name} (AUC = {meta['metrics'][m_name]['ROC_AUC']:.4f})",
                line=dict(width=3, color=palette[m_name])
            ))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Azar (0.50)', line=dict(dash='dash', color='#94A3B8')))
        fig_roc.update_layout(title="Curvas ROC Comparativas (Test Set)", xaxis_title="Tasa de Falsos Positivos (FPR)",
                              yaxis_title="Tasa de Verdaderos Positivos (TPR)", height=370, legend=dict(yanchor="bottom", y=0.05, xanchor="right", x=0.98))
        st.plotly_chart(fig_roc, use_container_width=True)

    with ch2:
        feat_s = pd.Series(meta['xgb_top15_features']).sort_values(ascending=True)
        fig_imp = px.bar(
            x=feat_s.values, y=feat_s.index, orientation='h',
            title="Top 15 Variables Predictivas — XGBoost (Gain)",
            labels={'x': 'Importancia Relativa', 'y': 'Variable ERP / Ingeniería'},
            color=feat_s.values, color_continuous_scale='Tealgrn'
        )
        fig_imp.update_layout(height=370, coloraxis_showscale=False)
        st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown("##### Matrices de Confusión y Convergencia de la Red Neuronal MLP (`64 → 32`, ReLU + Adam)")
    cm_c1, cm_c2, cm_c3, mlp_c4 = st.columns(4)
    for ui_c, m_name in zip([cm_c1, cm_c2, cm_c3], meta['metrics'].keys()):
        cm_arr = np.array(meta['metrics'][m_name]['Confusion_Matrix'])
        fig_cm = px.imshow(
            cm_arr, text_auto=True, aspect="auto",
            x=["Pred: A Tiempo", "Pred: Retraso"],
            y=["Real: A Tiempo", "Real: Retraso"],
            color_continuous_scale="Blues" if "Logística" in m_name else ("Greens" if "XGBoost" in m_name else "Purples"),
            title=m_name
        )
        fig_cm.update_layout(height=280, coloraxis_showscale=False, margin=dict(l=10, r=10, t=40, b=10))
        with ui_c:
            st.plotly_chart(fig_cm, use_container_width=True)

    with mlp_c4:
        loss_vals = meta['mlp_history']['loss_curve']
        fig_loss = go.Figure(go.Scatter(
            x=list(range(1, len(loss_vals)+1)), y=loss_vals,
            mode='lines+markers', line=dict(color='#7C3AED', width=2.5), name='Cross-Entropy Loss'
        ))
        fig_loss.update_layout(title="Curva de Pérdida MLP", xaxis_title="Época", yaxis_title="Log-Loss",
                               height=280, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_loss, use_container_width=True)

# ==============================================================================
# TAB 3: BUSINESS INTELLIGENCE & SCM DIAGNOSTICS
# ==============================================================================
with tab_eda:
    st.markdown("#### Hallazgos Estratégicos sobre los 172.765 Despachos Efectivos de DataCo Global")
    e1, e2 = st.columns(2)
    with e1:
        sm_df = pd.DataFrame.from_dict(meta['eda_shipping_mode'], orient='index').reset_index().rename(columns={'index': 'Modo de Envío'})
        sm_df['Tasa Retraso (%)'] = (sm_df['late_rate'] * 100).round(2)
        fig_sm = px.bar(
            sm_df.sort_values('Tasa Retraso (%)'),
            x='Tasa Retraso (%)', y='Modo de Envío', orientation='h',
            text='Tasa Retraso (%)', color='Tasa Retraso (%)',
            color_continuous_scale=['#10B981', '#F59E0B', '#DC2626'],
            title="Paradoja del SLA: Tasa de Retraso por Modo de Envío"
        )
        fig_sm.update_layout(height=340, coloraxis_showscale=False)
        st.plotly_chart(fig_sm, use_container_width=True)
    with e2:
        mk_df = pd.DataFrame.from_dict(meta['eda_market'], orient='index').reset_index().rename(columns={'index': 'Mercado'})
        mk_df['Tasa Retraso (%)'] = (mk_df['late_rate'] * 100).round(2)
        fig_mk = px.bar(
            mk_df.sort_values('orders', ascending=False),
            x='Mercado', y='orders', color='Tasa Retraso (%)',
            text='orders', color_continuous_scale='Blues',
            title="Volumen de Órdenes e Incumplimiento por Mercado Global"
        )
        fig_mk.update_layout(height=340)
        st.plotly_chart(fig_mk, use_container_width=True)

    st.info(
        "**Insight Ejecutivo Clave descubierto por los modelos:** El principal impulsor del incumplimiento logístico en DataCo "
        "no es la distancia geográfica aislada, sino la **subestimación sistemática del SLA prometido en tarifas rápidas**: "
        "*First Class* promete 1 día pero tarda 2,0 días reales (**>95 % de retraso**), y *Second Class* promete 2 días pero tarda 3,99 días (**~79,8 % de retraso**), "
        "mientras *Standard Class* promete 4 días y cumple en 3,99 días (**39,8 % de retraso**). Integrar **XGBoost** en el ERP permite recalibrar dinámicamente "
        "la fecha prometida al cliente en el checkout según la hora del pedido, la densidad de líneas de la orden y el riesgo histórico de la ciudad destino."
    )
