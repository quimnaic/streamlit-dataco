# Predicción de retrasos en entregas — DataCo Supply Chain (ACA 1)

Proyecto de la asignatura **Aprendizaje Automático** (Especialización en Inteligencia Artificial — CUN).  
**Docente:** Hamilton Rivera Flor  

**Integrantes — Grupo 6:**
- Jesús Arley Mora Tejada
- Elsa Matilde Ojeda Herrera
- Angie Juliana Pinilla Flórez
- Angela Susana Sandoval Tellez
- Edwin Alexander Quimbay Lamprea

## Enlaces
- **Aplicación en Streamlit Cloud:** https://app-dataco-fbkmgcteuvsrnsd2ehzrx2.streamlit.app/
- **Repositorio:** https://github.com/quimnaic/streamlit-dataco

## Contenido del repositorio
- `ACA1_DataCo_SupplyChain_3Modelos_ML_DL.ipynb`: análisis exploratorio, limpieza evitando fuga de datos, creación de variables y comparación entre Regresión Logística, XGBoost y Red Neuronal MLP.
- `app.py` y `requirements.txt`: código de la interfaz en Streamlit.
- `models/`: preprocesador y modelos entrenados en formato `.joblib` junto con las métricas de evaluación.
- `Poster_ACA1_Grupo_6_DataCo_ML.pdf`: póster resumen del proyecto.

## Ejecución en local
```bash
pip install -r requirements.txt
streamlit run app.py
```
