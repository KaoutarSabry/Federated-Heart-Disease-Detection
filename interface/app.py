
from pathlib import Path

import streamlit as st


# =====================================
# CONFIGURATION
# =====================================

st.set_page_config(
    page_title="CardioFed AI",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================
# IMPORTATION DES PAGES
# =====================================

from dashboard import show_dashboard
from prediction import show_prediction
from federated import show_federated
from performance import show_performance
from about import show_about


# =====================================
# CHARGEMENT DU CSS
# =====================================

BASE_DIR = Path(__file__).resolve().parent

CSS_PATH = BASE_DIR / "assets" / "style.css"

if CSS_PATH.exists():
    css = CSS_PATH.read_text(encoding="utf-8")

    st.markdown(
        f"<style>{css}</style>",
        unsafe_allow_html=True
    )


# =====================================
# MENU LATERAL
# =====================================

with st.sidebar:

    brand_html = (
        '<div style="padding:15px 0 25px 0;">'
        '<div class="brand-name">'
        '♡ CardioFed'
        '</div>'
        '<div class="brand-subtitle">'
        'AI HEALTH PLATFORM'
        '</div>'
        '</div>'
    )

    st.markdown(
        brand_html,
        unsafe_allow_html=True
    )

    st.divider()

    st.caption("ESPACE DE TRAVAIL")

    pages = {
        "Vue générale": show_dashboard,
        "Prédiction": show_prediction,
        "Apprentissage fédéré": show_federated,
        "Performances": show_performance,
        "À propos": show_about
    }

    icons = {
        "Vue générale": "▦",
        "Prédiction": "♡",
        "Apprentissage fédéré": "⬡",
        "Performances": "▥",
        "À propos": "ⓘ"
    }

    page = st.radio(
        "Navigation",
        list(pages.keys()),
        format_func=lambda p: (
            f"{icons[p]}  {p}"
        ),
        label_visibility="collapsed"
    )

    st.divider()

    technology_html = (
        '<div style="'
        'background:#164E63;'
        'padding:18px;'
        'border-radius:12px;">'

        '<div style="'
        'color:#5EEAD4;'
        'font-size:11px;'
        'font-weight:700;'
        'letter-spacing:1px;">'
        'FEDERATED LEARNING'
        '</div>'

        '<div style="'
        'color:#FFFFFF;'
        'font-size:13px;'
        'margin-top:10px;">'
        'PyTorch · Flower · FedAvg'
        '</div>'

        '<div style="'
        'color:#CBD5E1;'
        'font-size:11px;'
        'margin-top:12px;">'
        '<span style="color:#2DD4BF;">●</span> '
        'Prototype expérimental'
        '</div>'

        '</div>'
    )

    st.markdown(
        technology_html,
        unsafe_allow_html=True
    )

    st.write("")

    
    st.caption("MASTER D'EXCELLENCE ADIA")
    st.caption("Systèmes distribués")
    st.caption("Détection d'anomalies cardiaques")
    st.caption("Année universitaire 2026")


# =====================================
# AFFICHAGE DE LA PAGE
# =====================================

try:

    pages[page]()

except Exception as e:

    st.error(
        f"Impossible d'afficher cette page : {e}"
    )


# =====================================
# PIED DE PAGE
# =====================================

st.divider()

st.caption(
    "CardioFed AI © 2026 — Master ADIA | "
    "Prototype universitaire expérimental. "
    "Ne constitue pas un diagnostic médical."
)
