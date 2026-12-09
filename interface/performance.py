
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from utils import load_results


def safe_divide(a, b):

    return a / b if b else 0


def show_performance():

    st.markdown(
        '<div class="page-label">'
        'ÉVALUATION EXPÉRIMENTALE'
        '</div>',
        unsafe_allow_html=True
    )

    st.title("Performances du modèle")

    st.markdown(
        "Analyse des performances du modèle global "
        "fédéré sur les ensembles de test."
    )

    try:

        df = load_results().copy()

    except Exception as e:

        st.error(
            f"Résultats indisponibles : {e}"
        )

        return

    df["Hospital"] = (
        df["Hospital"].str.capitalize()
    )

    # Sélection du centre

    hospital = st.selectbox(
        "Périmètre de l'évaluation",
        ["Tous les centres"] +
        df["Hospital"].tolist()
    )

    if hospital == "Tous les centres":

        selected = df

    else:

        selected = df[
            df["Hospital"] == hospital
        ]

    # Matrice de confusion

    tn = int(selected["TN"].sum())
    fp = int(selected["FP"].sum())
    fn = int(selected["FN"].sum())
    tp = int(selected["TP"].sum())

    total = tn + fp + fn + tp

    accuracy = safe_divide(
        tp + tn, total
    )

    precision = safe_divide(
        tp, tp + fp
    )

    recall = safe_divide(
        tp, tp + fn
    )

    specificity = safe_divide(
        tn, tn + fp
    )

    f1 = safe_divide(
        2 * tp,
        2 * tp + fp + fn
    )

    f2 = safe_divide(
        5 * tp,
        5 * tp + 4 * fn + fp
    )

    # Cartes des métriques

    a, b, c, d = st.columns(4)

    a.metric("Accuracy", f"{accuracy:.2%}")
    b.metric("Precision", f"{precision:.2%}")
    c.metric("Recall", f"{recall:.2%}")
    d.metric("F1-score", f"{f1:.2%}")

    e, f, g, h = st.columns(4)

    e.metric("Spécificité", f"{specificity:.2%}")
    f.metric("F2-score", f"{f2:.2%}")
    g.metric("Échantillons testés", total)
    h.metric("Faux négatifs", fn)

    st.divider()

    # Comparaison des centres

    st.subheader("Comparaison des performances")

    metrics = st.multiselect(
        "Métriques à visualiser",
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score",
            "F2-score",
            "ROC-AUC",
            "PR-AUC"
        ],
        default=[
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score"
        ]
    )

    if metrics:

        long_df = selected.melt(
            id_vars="Hospital",
            value_vars=metrics,
            var_name="Métrique",
            value_name="Score"
        )

        fig = px.bar(
            long_df,
            x="Hospital",
            y="Score",
            color="Métrique",
            barmode="group",
            color_discrete_sequence=[
                "#1D4ED8",
                "#0891B2",
                "#0D9488",
                "#6366F1",
                "#64748B",
                "#0F2742",
                "#38BDF8"
            ],
            text_auto=".1%"
        )

        fig.update_traces(
            textposition="outside"
        )

        fig.update_layout(
            template="plotly_white",
            yaxis_range=[0, 1.12],
            yaxis_tickformat=".0%",
            xaxis_title=None,
            legend_title=None,
            height=420
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info(
            "Sélectionnez au moins une métrique."
        )

    # Matrice de confusion

    st.divider()
    st.subheader("Matrice de confusion")

    left, right = st.columns([1.3, 1])

    with left:

        labels = [
            [f"VN : {tn}", f"FP : {fp}"],
            [f"FN : {fn}", f"VP : {tp}"]
        ]

        fig2 = go.Figure(
            data=go.Heatmap(
                z=[[0, 1], [2, 0]],
                x=["Normal", "Anomalie"],
                y=["Normal", "Anomalie"],
                text=labels,
                texttemplate="%{text}",
                textfont=dict(
                    size=19,
                    color="#0F2742"
                ),
                colorscale=[
                    [0.0, "#CCFBF1"],
                    [0.5, "#FEF3C7"],
                    [1.0, "#FECACA"]
                ],
                zmin=0,
                zmax=2,
                showscale=False,
                hoverinfo="text",
                xgap=5,
                ygap=5
            )
        )

        fig2.update_layout(
            template="plotly_white",
            xaxis_title="Classe prédite",
            yaxis_title="Classe réelle",
            height=370
        )

        fig2.update_yaxes(
            autorange="reversed"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    with right:

        with st.container(border=True):

            st.success(
                f"Vrais positifs : {tp}"
            )

            st.success(
                f"Vrais négatifs : {tn}"
            )

            st.warning(
                f"Faux positifs : {fp}"
            )

            st.error(
                f"Faux négatifs : {fn}"
            )

            st.caption(
                "Les couleurs distinguent les "
                "prédictions correctes et les "
                "types d'erreurs."
            )

    # Analyse des prédictions

    st.divider()
    st.subheader("Répartition des résultats")

    distribution = pd.DataFrame({
        "Résultat": [
            "Vrais positifs",
            "Vrais négatifs",
            "Faux positifs",
            "Faux négatifs"
        ],
        "Nombre": [tp, tn, fp, fn]
    })

    fig3 = px.pie(
        distribution,
        names="Résultat",
        values="Nombre",
        hole=0.65,
        color="Résultat",
        color_discrete_map={
            "Vrais positifs": "#0D9488",
            "Vrais négatifs": "#2563EB",
            "Faux positifs": "#D97706",
            "Faux négatifs": "#DC2626"
        }
    )

    fig3.update_layout(
        template="plotly_white",
        annotations=[
            dict(
                text=f"{total}<br>Tests",
                x=0.5,
                y=0.5,
                showarrow=False,
                font_size=20
            )
        ]
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

    # Analyse scientifique

    st.divider()
    st.subheader("Interprétation scientifique")

    st.markdown(
        f"""
        Sur **{total} échantillons de test** :

        - Le modèle identifie correctement
          **{recall:.2%}** des cas anormaux.

        - Parmi les anomalies prédites,
          **{precision:.2%}** correspondent
          réellement à la classe anormale.

        - La spécificité est de
          **{specificity:.2%}**.

        - Le modèle génère **{fp} faux positifs**
          et **{fn} faux négatifs**.
        """
    )

    if specificity < 0.5:

        st.warning(
            "La spécificité est faible. "
            "Le modèle présente une difficulté "
            "à identifier les cas normaux."
        )

    if recall > 0.9:

        st.info(
            "Le rappel élevé traduit une forte "
            "détection des anomalies sur cet "
            "ensemble de test. Cela ne garantit "
            "pas une fiabilité clinique."
        )

    # Tableau des résultats

    st.divider()
    st.subheader("Résultats expérimentaux détaillés")

    st.dataframe(
        selected,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        label="Télécharger les résultats CSV",
        data=selected.to_csv(index=False),
        file_name="cardiofed_evaluation.csv",
        mime="text/csv"
    )

    # Définitions des métriques

    with st.expander(
        "Comprendre les métriques d'évaluation"
    ):

        st.markdown("""
        **Accuracy** : proportion totale des
        prédictions correctes.

        **Precision** : proportion des anomalies
        réelles parmi les anomalies prédites.

        **Recall** : proportion des anomalies
        réelles correctement détectées.

        **Spécificité** : proportion des cas
        normaux correctement identifiés.

        **F1-score** : moyenne harmonique
        de la précision et du rappel.

        **F2-score** : score donnant davantage
        d'importance au rappel.

        **ROC-AUC** : capacité de discrimination
        du modèle entre les deux classes.

        **PR-AUC** : aire sous la courbe
        précision-rappel.
        """)

        st.caption(
            "Les valeurs globales de ROC-AUC et "
            "PR-AUC nécessitent les scores individuels "
            "de prédiction. Elles ne sont pas calculées "
            "à partir des matrices de confusion."
        )
