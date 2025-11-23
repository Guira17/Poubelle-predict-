import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import os
import time

# --- SOLUTION : Script JavaScript pour éviter l'erreur removeChild ---
st.markdown("""
<script>
// Prévenir les erreurs removeChild
if (window.originalRemoveChild === undefined) {
    window.originalRemoveChild = Node.prototype.removeChild;
    Node.prototype.removeChild = function(child) {
        if (child.parentNode !== this) {
            return child;
        }
        return window.originalRemoveChild.call(this, child);
    }
}
</script>
""", unsafe_allow_html=True)

# --- CONFIGURATION PAGE ---
st.set_page_config(
    page_title="GuiraScan - Détection Intelligente",
    page_icon="🌿",
    layout="wide"
)

# --- SOLUTION : Rechargement périodique ---
if 'last_refresh' not in st.session_state:
    st.session_state.last_refresh = time.time()

# Recharger toutes les heures si besoin
if time.time() - st.session_state.last_refresh > 3600:
    st.session_state.last_refresh = time.time()
    st.experimental_rerun()

st.title("🌿 GuiraScan")
st.subheader("Détection intelligente de remplissage des poubelles par IA")

# --- CHARGEMENT DU MODÈLE ---
@st.cache_resource
def load_my_model():
    try:
        return load_model("poubelle_model_tf212.h5", compile=False)
    except Exception as e:
        st.error(f"Erreur lors du chargement du modèle : {e}")
        return None

model = load_my_model()

# --- UPLOAD IMAGE ---
uploaded_file = st.file_uploader("📤 Téléchargez une image de poubelle", type=["jpg", "png", "jpeg"])

# --- SOLUTION : Utiliser un container pour plus de stabilité ---
image_container = st.container()

with image_container:
    if uploaded_file:
        img = Image.open(uploaded_file)
        st.image(img, caption="Image analysée", use_column_width=True)

        if model:
            # Prétraitement
            img_array = image.img_to_array(img.resize((224, 224)))
            img_array = np.expand_dims(img_array / 255.0, axis=0)

            # Prédiction
            try:
                pred = model.predict(img_array, verbose=0)[0][0]
            except Exception as e:
                st.error(f"Erreur lors de la prédiction : {e}")
                pred = 0.0

            # --- CORRECTION : Inverser la logique de prédiction ---
            # Le modèle semble avoir été entraîné avec les classes inversées
            if pred < 0.5:
                label = "Poubelle PLEINE"  # Changé de VIDE à PLEINE
                confidence = 1 - pred
                st.error(f"⚠️ {label} ({confidence:.1%})")  # Changé de success à error
            else:
                label = "Poubelle VIDE"    # Changé de PLEINE à VIDE
                confidence = pred
                st.success(f"✅ {label} ({confidence:.1%})")  # Changé de error à success

            st.write(f"**Confiance :** {confidence:.1%}")
            
            # --- DEBUG : Afficher la valeur brute de prédiction ---
            with st.expander("🔍 Informations de débogage"):
                st.write(f"Valeur de prédiction brute: {pred:.4f}")
                st.write(f"Seuil: 0.5")
                st.write(f"Interprétation: {pred:.4f} < 0.5 = {pred < 0.5}")

# --- SIDEBAR : TÉLÉCHARGEMENT DU MODÈLE ---
with st.sidebar:
    st.header("Téléchargement du modèle")
    
    # --- SOLUTION : Diagnostic de version ---
    st.write(f"**Version Streamlit :** {st.__version__}")
    
    if os.path.exists("poubelle_model_tf212.h5"):
        st.download_button(
            label="📥 Télécharger le modèle IA",
            data=open("poubelle_model_tf212.h5", "rb").read(),
            file_name="poubelle_model_tf212.h5",
            mime="application/octet-stream"
        )
    else:
        st.warning("Le fichier modèle n'a pas été trouvé !")

# --- SOLUTION : Message de debug optionnel ---
if st.sidebar.checkbox("Afficher les informations de débogage"):
    st.sidebar.write("**Statut :** Application en cours d'exécution")
    st.sidebar.write(f"**Dernier rafraîchissement :** {time.ctime(st.session_state.last_refresh)}")