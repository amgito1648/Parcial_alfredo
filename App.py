import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Configuración visual de la página
st.set_page_config(page_title="Clasificador de Flores AI", layout="centered")

st.title("🌿 Sistema de Identificación de Flora")
st.markdown("Sube una foto de una flor para que nuestra red neuronal la identifique.")

# --- REQUERIMIENTO: CATÁLOGO DE CLASES ---
st.sidebar.header("Catálogo de Especies")
clases = ['Margarita', 'Diente de León', 'Rosa', 'Girasol', 'Tulipán']
for c in clases:
    st.sidebar.write(f"✅ {c}")

# --- CARGAR EL MODELO ---
@st.cache_resource
def cargar_modelo():
    # Carga el archivo que descargaste de Colab
    return tf.keras.models.load_model('modelo_flores.keras')

model = cargar_modelo()

# --- REQUERIMIENTO: MÓDULO DE CARGA DE IMAGEN ---
archivo_subido = st.file_uploader("Selecciona una imagen de tu equipo...", type=["jpg", "png", "jpeg"])

if archivo_subido is not None:
    # Mostrar la imagen que el usuario subió
    imagen = Image.open(archivo_subido)
    st.image(imagen, caption="Imagen para analizar", use_container_width=True)
    
    # Preprocesamiento (Ajustar al tamaño que usamos en el entrenamiento: 180x180)
    img_redimensionada = imagen.resize((180, 180))
    img_array = tf.keras.utils.img_to_array(img_redimensionada)
    img_array = tf.expand_dims(img_array, 0) # Crear el batch

    # --- REQUERIMIENTO: PREDICCIÓN Y PROBABILIDADES ---
    with st.spinner('Analizando especie...'):
        predicciones = model.predict(img_array)
        puntajes = predicciones[0] # Lista de probabilidades por flor
        
        clase_ganadora = clases[np.argmax(puntajes)]
        confianza = 100 * np.max(puntajes)

    # Mostrar resultado principal
    st.success(f"### Resultado: **{clase_ganadora}**")
    st.info(f"Nivel de confianza: **{confianza:.2f}%**")

    # --- REQUERIMIENTO: DISTRIBUCIÓN DE PROBABILIDADES ---
    st.write("#### Análisis detallado por especie:")
    # Creamos un diccionario para la gráfica de barras
    datos_grafica = dict(zip(clases, puntajes))
    st.bar_chart(datos_grafica)

    st.write(f"El sistema ha resaltado automáticamente a la **{clase_ganadora}** como la especie más probable según los rasgos visuales detectados.")