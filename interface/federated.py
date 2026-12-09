
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from utils import BASE_DIR, CLIENTS, get_model


COLORS = ["#1D4ED8", "#0891B2", "#0D9488", "#475569"]


def show_federated():

    st.markdown(
        '<div class="page-label">'
        'INFRASTRUCTURE DISTRIBUÉE'
        '</div>',
        unsafe_allow_html=True
    )

    st.title("Apprentissage fédéré")

    st.markdown("""
        <div class="hero-banner">
            <div class="hero-label">
                DISTRIBUTED ARTIFICIAL INTELLIGENCE
            </div>
            <h2>Apprendre ensemble, sans centraliser
                les données pendant l'entraînement</h2>
            <p>
                Quatre clients entraînent localement
                un autoencodeur. Le serveur Flower
                agrège leurs paramètres avec FedAvg.
            </p>
        </div>
    """, unsafe_allow_html=True)

    # Configuration du projet

    a, b, c, d = st.columns(4)

    a.metric("Clients configurés", 4)
    b.metric("Rounds prévus", 20)
    c.metric("Epochs locales", 2)
    d.metric("Agrégation", "FedAvg")

    st.caption(
        "Configuration annoncée du projet. "
        "Il ne s'agit pas d'un suivi en temps réel."
    )

    # Architecture distribuée

    st.subheader("Architecture du système")

    st.graphviz_chart("""
        digraph FederatedLearning {

            graph [
                bgcolor="transparent",
                rankdir=TB,
                nodesep=0.5,
                ranksep=0.8
            ];

            node [
                shape=box,
                style="rounded,filled",
                fontname="Arial",
                fontsize=12,
                color="#0891B2",
                fillcolor="#E0F2FE",
                fontcolor="#0F2742"
            ];

            edge [
                color="#0891B2",
                fontname="Arial",
                fontsize=10
            ];

            Server [
                label="Serveur Flower\\nAgrégation FedAvg",
                fillcolor="#0F2742",
                fontcolor="white"
            ];

            Global [
                label="Modèle global PyTorch",
                fillcolor="#CCFBF1"
            ];

            Interface [
                label="Interface Streamlit",
                fillcolor="#DBEAFE"
            ];

            C1 [label="Cleveland\\nClient 1"];
            C2 [label="Hungarian\\nClient 2"];
            C3 [label="Switzerland\\nClient 3"];
            C4 [label="VA Long Beach\\nClient 4"];

            Server -> C1 [dir=both];
            Server -> C2 [dir=both];
            Server -> C3 [dir=both];
            Server -> C4 [dir=both];

            Server -> Global [
                label="Sauvegarde"
            ];

            Global -> Interface [
                label="Chargement"
            ];

            {rank=same; C1; C2; C3; C4;}
        }
    """)

    st.info(
        "Pendant l'apprentissage fédéré, les clients "
        "échangent les paramètres du modèle avec le "
        "serveur. Le prétraitement initial utilise "
        "cependant une normalisation commune."
    )

    # Fonctionnement de FedAvg

    st.subheader("Cycle d'un round fédéré")

    columns = st.columns(4)

    stages = [
        (
            "01",
            "Distribution",
            "Le serveur envoie le modèle global."
        ),
        (
            "02",
            "Entraînement local",
            "Chaque client entraîne son autoencodeur."
        ),
        (
            "03",
            "Transmission",
            "Les clients renvoient leurs paramètres."
        ),
        (
            "04",
            "Agrégation",
            "FedAvg construit un nouveau modèle global."
        )
    ]

    for col, (number, title, description) in zip(
        columns, stages
    ):

        with col:

            with st.container(border=True):

                st.markdown(f"### {number}")
                st.markdown(f"**{title}**")
                st.caption(description)

    st.latex(
        r"w_{t+1}=\sum_{k=1}^{K}"
        r"\frac{n_k}{\sum_{j=1}^{K}n_j}w_{t+1}^{k}"
    )

    st.caption(
        "FedAvg calcule une moyenne pondérée "
        "des paramètres locaux selon le nombre "
        "d'exemples utilisés par chaque client."
    )

    # Répartition réelle des données

    st.divider()
    st.subheader("Répartition des données locales")

    rows = []

    for client in CLIENTS:

        prepared = (
            BASE_DIR / "clients" /
            client / "prepared"
        )

        try:

            y_train = np.load(
                prepared / "y_train.npy"
            )

            y_val = np.load(
                prepared / "y_val.npy"
            )

            y_test = np.load(
                prepared / "y_test.npy"
            )

            rows.append({
                "Centre": client.capitalize(),
                "Entraînement": len(y_train),
                "Validation": len(y_val),
                "Test": len(y_test),
                "Normaux train": int(
                    np.sum(y_train == 0)
                ),
                "Anormaux train": int(
                    np.sum(y_train == 1)
                )
            })

        except Exception as e:

            st.warning(
                f"Données indisponibles "
                f"pour {client} : {e}"
            )

    if rows:

        df = pd.DataFrame(rows)

        a, b, c = st.columns(3)

        a.metric(
            "Échantillons d'entraînement",
            int(df["Entraînement"].sum())
        )

        b.metric(
            "Échantillons de validation",
            int(df["Validation"].sum())
        )

        c.metric(
            "Échantillons de test",
            int(df["Test"].sum())
        )

        fig = px.bar(
            df,
            x="Centre",
            y=[
                "Entraînement",
                "Validation",
                "Test"
            ],
            barmode="group",
            color_discrete_sequence=[
                "#1D4ED8",
                "#0891B2",
                "#0D9488"
            ],
            title="Répartition des ensembles de données"
        )

        fig.update_layout(
            template="plotly_white",
            xaxis_title=None,
            yaxis_title="Nombre d'échantillons",
            legend_title=None
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        fig2 = px.bar(
            df,
            x="Centre",
            y=[
                "Normaux train",
                "Anormaux train"
            ],
            barmode="stack",
            color_discrete_sequence=[
                "#0D9488",
                "#D97706"
            ],
            title="Distribution des classes"
        )

        fig2.update_layout(
            template="plotly_white",
            xaxis_title=None,
            yaxis_title="Nombre d'échantillons",
            legend_title=None
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

        st.dataframe(
            df,
            hide_index=True,
            use_container_width=True
        )

    # Checkpoints

    st.divider()
    st.subheader("Modèles et checkpoints")

    model_dir = BASE_DIR / "models"

    checkpoints = []

    for path in sorted(model_dir.glob("*.pth")):

        checkpoints.append({
            "Fichier": path.name,
            "Taille (Ko)": round(
                path.stat().st_size / 1024, 2
            )
        })

    if checkpoints:

        st.dataframe(
            pd.DataFrame(checkpoints),
            hide_index=True,
            use_container_width=True
        )

    st.caption(
        "Les checkpoints présents sur disque peuvent "
        "provenir d'expériences précédentes. Leur "
        "présence ne prouve pas le nombre de rounds "
        "effectivement réalisés lors du dernier entraînement."
    )

    # Estimation du coût de communication

    st.divider()
    st.subheader("Coût théorique de communication")

    try:

        model = get_model()

        parameters = sum(
            p.numel()
            for p in model.parameters()
        )

        model_bytes = sum(
            p.numel() * p.element_size()
            for p in model.parameters()
        )

        a, b = st.columns(2)

        a.metric(
            "Paramètres du modèle",
            f"{parameters:,}"
        )

        b.metric(
            "Taille des paramètres",
            f"{model_bytes / 1024:.2f} Kio"
        )

        clients = st.slider(
            "Nombre de clients participants",
            min_value=1,
            max_value=4,
            value=4
        )

        rounds = st.slider(
            "Nombre de rounds simulés",
            min_value=1,
            max_value=100,
            value=20
        )

        per_round = (
            2 * clients * model_bytes
        )

        total_bytes = per_round * rounds

        a, b, c = st.columns(3)

        a.metric(
            "Volume par round",
            f"{per_round / 1024:.2f} Kio"
        )

        b.metric(
            "Volume total estimé",
            f"{total_bytes / 1024:.2f} Kio"
        )

        c.metric(
            "Échanges de modèles",
            2 * clients * rounds
        )

        st.latex(
            r"C=2\times K\times R\times S"
        )

        simulation = pd.DataFrame({
            "Round": range(1, rounds + 1),
            "Volume cumulé (Kio)": [
                per_round * r / 1024
                for r in range(1, rounds + 1)
            ]
        })

        fig3 = px.area(
            simulation,
            x="Round",
            y="Volume cumulé (Kio)",
            color_discrete_sequence=["#0891B2"]
        )

        fig3.update_layout(
            template="plotly_white",
            title="Évolution théorique du trafic"
        )

        st.plotly_chart(
            fig3,
            use_container_width=True
        )

        st.warning(
            "Estimation théorique uniquement : "
            "elle ne comprend pas les métadonnées, "
            "les en-têtes réseau, la sérialisation, "
            "les messages de contrôle ou les "
            "retransmissions."
        )

    except Exception as e:

        st.error(
            f"Modèle indisponible : {e}"
        )
