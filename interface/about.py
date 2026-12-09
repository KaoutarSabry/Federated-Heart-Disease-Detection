
import streamlit as st
import pandas as pd


def show_about():

    st.markdown(
        '<div class="page-label">'
        'PROJET UNIVERSITAIRE'
        '</div>',
        unsafe_allow_html=True
    )

    st.title("À propos de CardioFed AI")

    st.markdown("""
        <div class="hero-banner">
            <div class="hero-label">
                MASTER D'EXCELLENCE ADIA • 2026
            </div>
            <h2>CardioFed AI</h2>
            <p>
                Détection des anomalies cardiaques
                par apprentissage fédéré dans
                une architecture distribuée.
            </p>
        </div>
    """, unsafe_allow_html=True)

    a, b, c = st.columns(3)

    a.metric("Projet", "CardioFed AI")
    b.metric("Membres", 3)
    c.metric("Année", "2026")

    st.divider()

    st.subheader("Contexte du projet")

    st.write(
        "Ce projet est réalisé dans le cadre du "
        "module Systèmes distribués "
        "du Master d'Excellence ADIA."
    )

    st.write(
        "L'objectif est de concevoir un système "
        "dans lequel plusieurs clients participent "
        "à l'entraînement d'un modèle intelligent "
        "de détection d'anomalies cardiaques."
    )

    st.subheader("Objectifs principaux")

    st.markdown("""
    - Concevoir une architecture distribuée.
    - Entraîner un modèle sur plusieurs clients.
    - Agréger les paramètres avec FedAvg.
    - Détecter les anomalies par autoencodeur.
    - Évaluer les performances expérimentales.
    - Étudier les coûts de communication.
    - Proposer une interface de démonstration.
    """)

    # Technologies

    st.divider()
    st.subheader("Technologies utilisées")

    technologies = [
        (
            "PyTorch",
            "Construction et entraînement "
            "de l'autoencodeur."
        ),
        (
            "Flower",
            "Orchestration de l'apprentissage "
            "fédéré et agrégation des paramètres."
        ),
        (
            "Streamlit",
            "Interface web et tableau de bord."
        ),
        (
            "Scikit-learn",
            "Normalisation et évaluation."
        ),
        (
            "Plotly",
            "Visualisations interactives."
        ),
        (
            "Git et GitHub",
            "Collaboration et versionnement."
        )
    ]

    for index in range(0, len(technologies), 3):

        columns = st.columns(3)

        for col, (name, description) in zip(
            columns,
            technologies[index:index + 3]
        ):

            with col:

                with st.container(border=True):

                    st.markdown(f"### {name}")
                    st.write(description)

    # Architecture du modèle

    st.divider()
    st.subheader("Architecture de l'autoencodeur")

    st.graphviz_chart("""
        digraph Autoencoder {

            rankdir=LR;
            bgcolor="transparent";

            node [
                shape=box,
                style="rounded,filled",
                fontname="Arial",
                fontcolor="#0F2742",
                color="#0891B2"
            ];

            Input [
                label="Entrée\\n26",
                fillcolor="#DBEAFE"
            ];

            E1 [
                label="Encodeur\\n16",
                fillcolor="#BFDBFE"
            ];

            Z [
                label="Latent\\n8",
                fillcolor="#5EEAD4"
            ];

            D1 [
                label="Décodeur\\n16",
                fillcolor="#BFDBFE"
            ];

            Output [
                label="Sortie\\n26",
                fillcolor="#DBEAFE"
            ];

            Input -> E1 -> Z -> D1 -> Output;
        }
    """)

    st.write(
        "L'autoencodeur apprend à reconstruire "
        "les observations normales. Une erreur "
        "de reconstruction élevée peut signaler "
        "une anomalie."
    )

    st.latex(
        r"MSE=\frac{1}{26}"
        r"\sum_{i=1}^{26}(x_i-\hat{x}_i)^2"
    )

    # Sources des données

    st.divider()
    st.subheader("Jeux de données")

    datasets = pd.DataFrame({
        "Centre": [
            "Cleveland",
            "Hungarian",
            "Switzerland",
            "VA Long Beach"
        ],
        "Source": [
            "UCI Heart Disease"
        ] * 4,
        "Rôle": [
            "Client fédéré"
        ] * 4
    })

    st.dataframe(
        datasets,
        hide_index=True,
        use_container_width=True
    )

    st.markdown(
        "[Consulter le dataset UCI Heart Disease]"
        "(https://archive.ics.uci.edu/dataset/45/heart+disease)"
    )

    # Répartition du travail

    st.divider()
    st.subheader("Équipe et contributions")

    c1, c2, c3 = st.columns(3)

    members = [
        (
            "Membre 1",
            "Intelligence artificielle",
            "Prétraitement, PyTorch, Flower "
            "et entraînement fédéré."
        ),
        (
            "Membre 2",
            "Interface et intégration",
            "Streamlit, prédiction, visualisations "
            "et tableau de bord."
        ),
        (
            "Membre 3",
            "Déploiement et expérimentation",
            "Tests, supervision, déploiement "
            "et coûts de communication."
        )
    ]

    for col, member in zip(
        [c1, c2, c3], members
    ):

        with col:

            with st.container(border=True):

                st.markdown(f"### {member[0]}")

                st.markdown(f"**{member[1]}**")

                st.write(member[2])

    st.caption(
        "Répartition à confirmer avec "
        "les membres de l'équipe."
    )

    # Limites

    st.divider()
    st.subheader("Limites du projet")

    st.warning("""
        Ce prototype présente plusieurs limites :

        - Validation clinique non réalisée.
        - Déséquilibre des classes entre les clients.
        - Risque de fuite d'information lié
          à l'imputation avant la séparation
          entraînement/test.
        - Normalisation commune des données
          avant l'apprentissage fédéré.
        - Taux de faux positifs relativement élevé.
        - Absence de garanties complètes
          de confidentialité.
    """)

    st.subheader("Perspectives d'amélioration")

    st.markdown("""
    - Corriger le pipeline de prétraitement.
    - Optimiser le seuil de détection.
    - Mesurer réellement le trafic réseau.
    - Étudier la tolérance aux pannes.
    - Comparer les stratégies d'agrégation.
    - Améliorer la confidentialité des échanges.
    """)

    st.error(
        "CardioFed AI est un prototype universitaire "
        "expérimental. Il ne doit pas être utilisé "
        "pour établir un diagnostic médical."
    )
