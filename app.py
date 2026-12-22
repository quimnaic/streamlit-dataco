import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="Predicción de Retrasos en Entregas - DataCo",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 1.5rem; }
    .header-box {
        background-color: linear-gradient(135deg, #84BD00 0%, #007A33 100%);
        padding: 1.1rem 1.5rem;
        border-radius: 6px;
        color: #FFFFFF;
        margin-bottom: 1rem;
    }
    .header-box h2 { font-size: 1.4rem; margin: 0 0 0.25rem 0; color: #FFFFFF; font-weight: 700; }
    .header-box p { font-size: 0.9rem; margin: 0; color: #DCE4EF; }
    .result-card {
        border-radius: 6px;
        padding: 0.9rem 1rem;
        border: 1px solid #CBD5E1;
        background-color: #FFFFFF;
    }
    .status-late { color: #B91C1C; font-weight: 700; font-size: 0.85rem; }
    .status-ok { color: #15803D; font-weight: 700; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

@st.cache_resource
def cargar_modelos():
    with open(os.path.join(MODELS_DIR, "project_artifacts.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    prep = joblib.load(os.path.join(MODELS_DIR, "preprocessor.joblib"))
    modelos = {
        "Regresión Logística": joblib.load(os.path.join(MODELS_DIR, "logistic_regression.joblib")),
        "XGBoost Classifier": joblib.load(os.path.join(MODELS_DIR, "xgboost_model.joblib")),
        "Red Neuronal Profunda (MLP)": joblib.load(os.path.join(MODELS_DIR, "mlp_neural_net.joblib")),
    }
    return meta, prep, modelos

meta, preprocessor, models = cargar_modelos()

with st.sidebar:
    st.subheader("DataCo Supply Chain")
    st.caption("ACA 1 - Aprendizaje Automático\nEspecialización en IA (CUN)")
    st.divider()
    threshold = st.slider(
        "Punto de corte para alerta",
        min_value=0.25, max_value=0.80, value=0.50, step=0.05,
        help="Si la probabilidad estimada supera este valor, el pedido se marca con riesgo de retraso."
    )
    primary_model_name = st.selectbox(
        "Modelo de referencia",
        options=["XGBoost Classifier", "Red Neuronal Profunda (MLP)", "Regresión Logística"],
        index=0
    )
    st.divider()
    st.markdown("**Grupo 6:**")
    st.caption(
        "Jesús Arley Mora Tejada\n\n"
        "Elsa Matilde Ojeda Herrera\n\n"
        "Angie Juliana Pinilla Flórez\n\n"
        "Angela Susana Sandoval Tellez\n\n"
        "Edwin Alexander Quimbay Lamprea\n\n"
        "**Docente:** Hamilton Rivera Flor"
    )

st.markdown("""
<div class="header-box">
    <h2>Predicción de retrasos en envíos - DataCo Supply Chain</h2>
    <p>Comparación de Regresión Logística, XGBoost y Red Neuronal MLP sobre 172.765 envíos históricos.</p>
</div>
""", unsafe_allow_html=True)

xgb_m = meta["metrics"]["XGBoost Classifier"]
mlp_m = meta["metrics"]["Red Neuronal Profunda (MLP)"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Registros analizados", f"{meta['active_shipped_rows']:,}", "Excluyendo cancelados")
m2.metric("Retraso histórico", f"{meta['global_prior']*100:.1f}%", "Promedio general")
m3.metric("ROC-AUC (XGBoost)", f"{xgb_m['ROC_AUC']:.4f}", f"F1: {xgb_m['F1_Score']:.4f}")
m4.metric("Recall (Red MLP)", f"{mlp_m['Recall']*100:.1f}%", f"F1: {mlp_m['F1_Score']:.4f}")

tab_sim, tab_comp, tab_eda = st.tabs([
    "Simulador de pedidos",
    "Comparación de modelos",
    "Exploración del dataset"
])

with tab_sim:
    st.write("Ingrese los datos del pedido al momento de la compra para consultar la probabilidad de entrega tardía en los tres modelos.")

    p1, p2, p3 = st.columns(3)
    if "caso_prueba" not in st.session_state:
        st.session_state.caso_prueba = "normal"
    with p1:
        if st.button("Cargar ejemplo: First Class (1 día)", use_container_width=True):
            st.session_state.caso_prueba = "urgente"
    with p2:
        if st.button("Cargar ejemplo: Same Day", use_container_width=True):
            st.session_state.caso_prueba = "mismo_dia"
    with p3:
        if st.button("Cargar ejemplo: Standard Class (4 días)", use_container_width=True):
            st.session_state.caso_prueba = "estandar"

    idx_modo = 0 if st.session_state.caso_prueba == "urgente" else (1 if st.session_state.caso_prueba == "mismo_dia" else 3)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Datos de envío**")
        shipping_mode = st.selectbox("Modo de envío", meta["shipping_modes"], index=idx_modo)
        dias_def = int(meta["scheduled_days_by_mode"].get(shipping_mode, 4))
        sched_days = st.slider("Días programados para entrega", 0, 6, dias_def)
        market = st.selectbox("Mercado", meta["markets"], index=2)
        regiones = meta["regions_by_market"].get(market, ["Central America"])
        order_region = st.selectbox("Región destino", regiones, index=0)
        paises = meta["countries_by_region"].get(order_region, ["Colombia"])
        order_country = st.selectbox("País destino", paises, index=0)

    with col2:
        st.markdown("**Producto y cantidades**")
        dept = st.selectbox("Departamento", meta["departments"], index=3)
        prods_dict = meta["top_products_by_dept"].get(dept, {"Smart watch ": 327.75})
        prod_name = st.selectbox("Producto", list(prods_dict.keys()), index=0)
        unit_price = st.number_input("Precio unitario (USD)", min_value=5.0, max_value=2500.0,
                                     value=float(prods_dict.get(prod_name, 129.99)), step=10.0)
        quantity = st.slider("Unidades del ítem", 1, 5, 2)
        discount_rate = st.slider("Descuento (%)", 0, 25, 10) / 100.0

    with col3:
        st.markdown("**Cliente y fecha de orden**")
        payment_type = st.selectbox("Tipo de pago", meta["payment_types"], index=1)
        segment = st.selectbox("Segmento cliente", meta["segments"], index=0)
        order_lines = st.slider("Ítems totales en la orden", 1, 10, 3)
        order_hour = st.slider("Hora del pedido (0 - 23h)", 0, 23, 16)
        order_dow = st.selectbox("Día de la semana", options=[0, 1, 2, 3, 4, 5, 6],
                                 format_func=lambda d: ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"][d],
                                 index=4)
        order_month = st.slider("Mes", 1, 12, 11)

    # Cálculo de variables derivadas igual que en el entrenamiento
    item_total = unit_price * quantity * (1.0 - discount_rate)
    profit_ratio = 0.24
    benefit = item_total * profit_ratio
    total_items_order = max(quantity, order_lines * quantity)
    total_sales_order = item_total * max(1.0, order_lines * 0.85)
    is_weekend = 1 if order_dow >= 5 else 0
    is_intl = 0 if order_country in ["Estados Unidos", "EE. UU.", "Puerto Rico"] else 1
    country_rate = meta["country_risk_map"].get(order_country, meta["global_prior"])
    prod_rate = meta["product_risk_map"].get(prod_name, meta["global_prior"])

    fila = pd.DataFrame([{
        "Days for shipment (scheduled)": sched_days,
        "scheduled_tightness": 1.0 / (sched_days + 1.0),
        "Order Item Quantity": quantity,
        "Order Item Product Price": unit_price,
        "Order Item Discount Rate": discount_rate,
        "Order Item Profit Ratio": profit_ratio,
        "Order Item Total": item_total,
        "Benefit per order": benefit,
        "order_total_items": total_items_order,
        "order_line_count": order_lines,
        "order_total_sales": total_sales_order,
        "Latitude": 18.25,
        "Longitude": -66.03,
        "order_hour": order_hour,
        "order_dayofweek": order_dow,
        "order_month": order_month,
        "is_weekend": is_weekend,
        "hour_sin": float(np.sin(2 * np.pi * order_hour / 24.0)),
        "hour_cos": float(np.cos(2 * np.pi * order_hour / 24.0)),
        "dow_sin": float(np.sin(2 * np.pi * order_dow / 7.0)),
        "dow_cos": float(np.cos(2 * np.pi * order_dow / 7.0)),
        "is_international": is_intl,
        "negative_margin_flag": 1 if benefit < 0 else 0,
        "country_hist_late_rate": country_rate,
        "city_hist_late_rate": country_rate,
        "product_hist_late_rate": prod_rate,
        "customer_order_freq": 4,
        "Shipping Mode": shipping_mode,
        "Type": payment_type,
        "Market": market,
        "Order Region": order_region,
        "Customer Segment": segment,
        "Department Name": dept
    }])

    X_sim = preprocessor.transform(fila[meta["num_features"] + meta["cat_features"]])
    probs = {nombre: float(clf.predict_proba(X_sim)[0, 1]) for nombre, clf in models.items()}

    st.divider()
    st.subheader("Resultados por modelo")

    rc1, rc2, rc3 = st.columns(3)
    nombres_cortos = {
        "Regresión Logística": "Regresión Logística",
        "XGBoost Classifier": "XGBoost",
        "Red Neuronal Profunda (MLP)": "Red Neuronal (MLP)"
    }
    for col_ui, (m_name, prob) in zip([rc1, rc2, rc3], probs.items()):
        alerta = prob >= threshold
        estado_txt = "Riesgo alto de retraso" if alerta else "Entrega dentro del plazo"
        estado_cls = "status-late" if alerta else "status-ok"
        borde = "#DC2626" if alerta else "#16A34A"
        marca = " (seleccionado)" if m_name == primary_model_name else ""
        with col_ui:
            st.markdown(f"""
            <div class="result-card" style="border-left: 5px solid {borde};">
                <div style="font-size:0.88rem;font-weight:600;color:#334155;">{nombres_cortos[m_name]}{marca}</div>
                <div style="font-size:2rem;font-weight:800;color:#0F172A;margin:4px 0;">{prob*100:.1f}%</div>
                <div class="{estado_cls}">{estado_txt}</div>
                <div style="font-size:0.76rem;color:#64748B;margin-top:4px;">Corte: {threshold*100:.0f}% | F1 en prueba: {meta['metrics'][m_name]['F1_Score']:.4f}</div>
            </div>
            """, unsafe_allow_html=True)

    st.write("")
    g_col, obs_col = st.columns([1.0, 1.4])
    sel_prob = probs[primary_model_name]
    with g_col:
        fig_bar = go.Figure(go.Bar(
            x=[p * 100 for p in probs.values()],
            y=[nombres_cortos[k] for k in probs.keys()],
            orientation="h",
            marker_color=["#B91C1C" if p >= threshold else "#1D4ED8" for p in probs.values()],
            text=[f"{p*100:.1f}%" for p in probs.values()],
            textposition="outside"
        ))
        fig_bar.add_vline(x=threshold * 100, line_dash="dash", line_color="#0F172A")
        fig_bar.update_layout(
            title=dict(text="Probabilidad por modelo (%)", font=dict(size=14)),
            xaxis=dict(range=[0, 125], title="Probabilidad (%)"),
            height=230, margin=dict(l=10, r=35, t=36, b=20)
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with obs_col:
        st.markdown("**Lectura operativa del resultado**")
        if sel_prob >= 0.70:
            st.error(
                f"El modelo seleccionado estima una probabilidad de retraso del **{sel_prob*100:.1f}%**. "
                f"En los datos históricos de DataCo, el envío *{shipping_mode}* con **{sched_days} día(s)** programados "
                f"suele incumplir el plazo prometido. Conviene priorizar el alistamiento en bodega o informar un día hábil adicional al cliente."
            )
        elif sel_prob >= threshold:
            st.warning(
                f"Probabilidad moderada de retraso (**{sel_prob*100:.1f}%**, por encima del corte de {threshold*100:.0f}%). "
                f"Se sugiere revisar el consolidado de las **{order_lines} líneas** del pedido y el despacho hacia *{order_country}* "
                f"(tasa histórica del país: {country_rate*100:.1f}%)."
            )
        else:
            st.success(
                f"Probabilidad baja de retraso (**{sel_prob*100:.1f}%**). "
                f"El margen de **{sched_days} días** en *{shipping_mode}* hacia *{order_country}* es acorde con los tiempos habituales de operación."
            )

with tab_comp:
    st.subheader("Métricas en conjunto de prueba (34.272 envíos / 12.580 órdenes)")
    filas_m = []
    for m_name, v in meta["metrics"].items():
        filas_m.append({
            "Modelo": nombres_cortos[m_name],
            "Accuracy": v["Accuracy"],
            "Precision": v["Precision"],
            "Recall": v["Recall"],
            "F1-Score": v["F1_Score"],
            "ROC-AUC": v["ROC_AUC"],
            "PR-AUC": v["PR_AUC"],
            "Brier Score": v["Brier_Score"],
            "Tiempo (s)": v["Train_Time_s"]
        })
    st.dataframe(pd.DataFrame(filas_m), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_roc = go.Figure()
        colores = {"Regresión Logística": "#2563EB", "XGBoost Classifier": "#15803D", "Red Neuronal Profunda (MLP)": "#6D28D9"}
        for m_name, (fpr_l, tpr_l) in meta["roc_curves"].items():
            fig_roc.add_trace(go.Scatter(
                x=fpr_l, y=tpr_l, mode="lines",
                name=f"{nombres_cortos[m_name]} (AUC = {meta['metrics'][m_name]['ROC_AUC']:.4f})",
                line=dict(width=2.5, color=colores[m_name])
            ))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Referencia (0.50)",
                                     line=dict(dash="dash", color="#94A3B8")))
        fig_roc.update_layout(title="Curvas ROC en prueba", xaxis_title="Falsos Positivos (FPR)",
                              yaxis_title="Verdaderos Positivos (TPR)", height=360)
        st.plotly_chart(fig_roc, use_container_width=True)

    with c2:
        feat_s = pd.Series(meta["xgb_top15_features"]).sort_values(ascending=True)
        fig_imp = px.bar(
            x=feat_s.values, y=feat_s.index, orientation="h",
            title="Variables con mayor peso en XGBoost",
            labels={"x": "Importancia (Gain)", "y": "Variable"}
        )
        fig_imp.update_traces(marker_color="#1B365D")
        fig_imp.update_layout(height=360)
        st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown("**Matrices de confusión y pérdida de entrenamiento de la red MLP**")
    cm1, cm2, cm3, cm4 = st.columns(4)
    for col_cm, m_name in zip([cm1, cm2, cm3], meta["metrics"].keys()):
        cm_arr = np.array(meta["metrics"][m_name]["Confusion_Matrix"])
        fig_cm = px.imshow(
            cm_arr, text_auto=True, aspect="auto",
            x=["Pred: A tiempo", "Pred: Tarde"],
            y=["Real: A tiempo", "Real: Tarde"],
            color_continuous_scale="Blues",
            title=nombres_cortos[m_name]
        )
        fig_cm.update_layout(height=270, coloraxis_showscale=False, margin=dict(l=10, r=10, t=38, b=10))
        with col_cm:
            st.plotly_chart(fig_cm, use_container_width=True)

    with cm4:
        loss_vals = meta["mlp_history"]["loss_curve"]
        fig_loss = go.Figure(go.Scatter(
            x=list(range(1, len(loss_vals) + 1)), y=loss_vals,
            mode="lines+markers", line=dict(color="#6D28D9", width=2)
        ))
        fig_loss.update_layout(title="Pérdida MLP por época", xaxis_title="Época", yaxis_title="Log-Loss",
                               height=270, margin=dict(l=10, r=10, t=38, b=10))
        st.plotly_chart(fig_loss, use_container_width=True)

with tab_eda:
    st.subheader("Comportamiento histórico de los envíos en DataCo")
    e1, e2 = st.columns(2)
    with e1:
        sm_df = pd.DataFrame.from_dict(meta["eda_shipping_mode"], orient="index").reset_index().rename(columns={"index": "Modo de envío"})
        sm_df["Porcentaje retraso"] = (sm_df["late_rate"] * 100).round(1)
        fig_sm = px.bar(
            sm_df.sort_values("Porcentaje retraso"),
            x="Porcentaje retraso", y="Modo de envío", orientation="h",
            text="Porcentaje retraso", title="Porcentaje de retraso según modo de envío"
        )
        fig_sm.update_traces(marker_color="#B91C1C")
        fig_sm.update_layout(height=330)
        st.plotly_chart(fig_sm, use_container_width=True)
    with e2:
        mk_df = pd.DataFrame.from_dict(meta["eda_market"], orient="index").reset_index().rename(columns={"index": "Mercado"})
        mk_df["Porcentaje retraso"] = (mk_df["late_rate"] * 100).round(1)
        fig_mk = px.bar(
            mk_df.sort_values("orders", ascending=False),
            x="Mercado", y="orders", text="orders",
            title="Cantidad de envíos por mercado"
        )
        fig_mk.update_traces(marker_color="#1B365D")
        fig_mk.update_layout(height=330)
        st.plotly_chart(fig_mk, use_container_width=True)

    st.info(
        "Observación principal: los mayores porcentajes de incumplimiento se concentran en First Class (>95%) y Second Class (79,8%), "
        "porque el sistema programa 1 y 2 días respectivamente cuando la operación tarda en promedio 2 y 4 días. "
        "En Standard Class (4 días programados) el retraso baja al 39,8%."
    )
