
import streamlit as st
import pandas as pd
import plotly.express as px

from utils import BASE_DIR, load_results, THRESHOLD


COLORS = [
    "#1D4ED8",
    "#0891B2",
    "#0D9488",
    "#475569"
]


def show_dashboard():

    st.markdown(
        '<div class="page-label">'
        'PLATEFORME INTELLIGENTE DE SANTÉ'
        '</div>',
        unsafe_allow_html=True
    )

    st.title("Vue générale")

    st.markdown("""
        <div class="hero-banner">
            <div class="hero-label">
                FEDERATED LEARNING • ARTIFICIAL INTELLIGENCE
            </div>
            <h2>Intelligence artificielle distribuée
                au service de la santé</h2>
            <p>
                CardioFed AI est une plateforme expérimentale
                de détection des anomalies cardiaques basée
                sur l'apprentissage fédéré et les autoencodeurs.
            </p>
        </div>
    """, unsafe_allow_html=True)

    try:
        df = load_results()

    except Exception as e:
        st.error(f"Résultats indisponibles : {e}")
        return

    total = int(
        df[["TN", "FP", "FN", "TP"]].sum().sum()
    )

    correct = int(
        df["TN"].sum() + df["TP"].sum()
    )

    accuracy = correct / total if total else 0

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Clients distribués", len(df))
    c2.metric("Échantillons testés", total)
    c3.metric("Accuracy globale", f"{accuracy:.2%}")
    c4.metric("Seuil de détection", f"{THRESHOLD:.4f}")

    st.write("")

    left, right = st.columns([2, 1])

    with left:

        st.subheader("Performances par centre")

        chart_df = df.copy()

        chart_df["Hospital"] = (
            chart_df["Hospital"].str.capitalize()
        )

        fig = px.bar(
            chart_df,
            x="Hospital",
            y="Accuracy",
            color="Hospital",
            text_auto=".1%",
            color_discrete_sequence=COLORS
        )

        fig.update_traces(
            textposition="outside",
            marker_line_width=0
        )

        fig.update_layout(
            template="plotly_white",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font_color="#334155",
            showlegend=False,
            height=360,
            margin=dict(l=20, r=20, t=25, b=20),
            xaxis_title=None,
            yaxis_title="Accuracy",
            yaxis_tickformat=".0%",
            yaxis_range=[0, 1.1],
            bargap=0.35
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.subheader("Résultats des tests")

        tp = int(df["TP"].sum())
        tn = int(df["TN"].sum())
        fp = int(df["FP"].sum())
        fn = int(df["FN"].sum())

        distribution = pd.DataFrame({
            "Résultat": [
                "Vrais positifs",
                "Vrais négatifs",
                "Faux positifs",
                "Faux négatifs"
            ],
            "Nombre": [tp, tn, fp, fn]
        })

        fig = px.pie(
            distribution,
            names="Résultat",
            values="Nombre",
            hole=0.68,
            color="Résultat",
            color_discrete_map={
                "Vrais positifs": "#0D9488",
                "Vrais négatifs": "#2563EB",
                "Faux positifs": "#D97706",
                "Faux négatifs": "#DC2626"
            }
        )

        fig.update_layout(
            template="plotly_white",
            paper_bgcolor="#FFFFFF",
            font_color="#334155",
            height=360,
            margin=dict(l=10, r=10, t=20, b=20),
            legend=dict(
                orientation="h",
                y=-0.15
            ),
            annotations=[
                dict(
                    text=f"{total}<br>Tests",
                    x=0.5,
                    y=0.5,
                    font_size=19,
                    showarrow=False
                )
            ]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    st.subheader("Infrastructure distribuée")

    clients = [
        ("cleveland", "Cleveland"),
        ("hungarian", "Hungarian"),
        ("switzerland", "Switzerland"),
        ("va", "VA Long Beach")
    ]

    columns = st.columns(4)

    for col, (key, name) in zip(columns, clients):

        with col:

            path = (
                BASE_DIR / "clients" / key /
                "prepared" / "preprocessor.joblib"
            )

            with st.container(border=True):

                st.markdown(f"#### 🏥 {name}")

                st.caption("Client fédéré")

                if path.exists():
                    st.success("Préprocesseur disponible")
                else:
                    st.warning("Préprocesseur manquant")

    st.divider()

    st.subheader("Configuration du modèle")

    a, b, c = st.columns(3)

    a.metric("Architecture", "Autoencoder")
    b.metric("Agrégation", "FedAvg")
    c.metric("Dimension d'entrée", "26")

    with st.expander("Consulter les résultats détaillés"):

        st.dataframe(
            df,
            hide_index=True,
            use_container_width=True
        )

    st.info(
        "Les performances présentées proviennent des "
        "résultats expérimentaux sauvegardés. "
        "Elles ne représentent pas une validation clinique."
    )
