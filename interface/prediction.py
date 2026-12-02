
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from utils import analyze_patient


def show_prediction():

    st.title("Analyse des anomalies cardiaques")

    st.markdown(
        "Renseignez les caractéristiques d'un "
        "échantillon pour effectuer une analyse "
        "avec le modèle global fédéré."
    )

    st.warning(
        "Prototype universitaire expérimental. "
        "Utilisez des données de démonstration. "
        "Ce système ne constitue pas un diagnostic médical."
    )

    client = st.selectbox(
        "Centre de référence",
        [
            "cleveland",
            "hungarian",
            "switzerland",
            "va"
        ],
        format_func=lambda x: x.capitalize()
    )

    with st.form("patient_form"):

        st.subheader("Caractéristiques générales")

        c1, c2, c3 = st.columns(3)

        with c1:
            age = st.number_input(
                "Âge (années)",
                min_value=18,
                max_value=120,
                value=55
            )

        with c2:
            sex = st.selectbox(
                "Sexe",
                [0, 1],
                format_func=lambda x: {
                    0: "Femme",
                    1: "Homme"
                }[x]
            )

        with c3:
            cp = st.selectbox(
                "Douleur thoracique",
                [1, 2, 3, 4],
                format_func=lambda x: {
                    1: "Angine typique",
                    2: "Angine atypique",
                    3: "Douleur non angineuse",
                    4: "Asymptomatique"
                }[x]
            )

        st.divider()
        st.subheader("Mesures physiologiques")

        c4, c5, c6 = st.columns(3)

        with c4:
            trestbps = st.number_input(
                "Pression artérielle (mmHg)",
                min_value=0,
                max_value=300,
                value=130
            )

        with c5:
            chol = st.number_input(
                "Cholestérol (mg/dL)",
                min_value=0,
                max_value=800,
                value=210
            )

        with c6:
            thalach = st.number_input(
                "Fréquence cardiaque maximale",
                min_value=30,
                max_value=250,
                value=150
            )

        c7, c8, c9 = st.columns(3)

        with c7:
            fbs = st.selectbox(
                "Glycémie à jeun",
                [0, 1],
                format_func=lambda x: {
                    0: "120 mg/dL ou moins",
                    1: "Supérieure à 120 mg/dL"
                }[x]
            )

        with c8:
            restecg = st.selectbox(
                "ECG au repos",
                [0, 1, 2],
                format_func=lambda x: {
                    0: "Normal",
                    1: "Anomalie ST-T",
                    2: "Hypertrophie ventriculaire"
                }[x]
            )

        with c9:
            exang = st.selectbox(
                "Angine induite par l'effort",
                [0, 1],
                format_func=lambda x: {
                    0: "Non",
                    1: "Oui"
                }[x]
            )

        st.divider()
        st.subheader("Caractéristiques complémentaires")

        c10, c11 = st.columns(2)

        with c10:
            oldpeak = st.number_input(
                "Dépression du segment ST",
                min_value=-5.0,
                max_value=10.0,
                value=1.0,
                step=0.1
            )

        with c11:
            slope = st.selectbox(
                "Pente du segment ST",
                [1, 2, 3, None],
                format_func=lambda x: {
                    1: "Ascendante",
                    2: "Horizontale",
                    3: "Descendante",
                    None: "Non renseignée"
                }[x]
            )

        c12, c13 = st.columns(2)

        with c12:
            ca = st.selectbox(
                "Nombre de vaisseaux majeurs",
                [0, 1, 2, 3, None],
                format_func=lambda x: (
                    "Non renseigné"
                    if x is None else str(x)
                )
            )

        with c13:
            thal = st.selectbox(
                "Résultat du test au thallium",
                [3, 6, 7, None],
                format_func=lambda x: {
                    3: "Normal",
                    6: "Défaut fixe",
                    7: "Défaut réversible",
                    None: "Non renseigné"
                }[x]
            )

        submitted = st.form_submit_button(
            "Lancer la prédiction",
            type="primary",
            use_container_width=True
        )

    if submitted:

        patient = {
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal
        }

        try:

            with st.spinner("Analyse en cours..."):

                result = analyze_patient(
                    patient,
                    client
                )

            st.divider()
            st.subheader("Résultat de l'analyse")

            a, b = st.columns(2)

            a.metric(
                "Erreur de reconstruction",
                f"{result['error']:.6f}"
            )

            b.metric(
                "Seuil de détection",
                f"{result['threshold']:.6f}"
            )

            if result["is_anomaly"]:
                st.error("ANOMALIE DÉTECTÉE")
            else:
                st.success(
                    "AUCUNE ANOMALIE DÉTECTÉE"
                )

            # Jauge de reconstruction
            error = result["error"]
            threshold = result["threshold"]

            upper = max(
                error * 1.2,
                threshold * 2
            )

            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=error,
                    title={
                        "text": "Erreur de reconstruction"
                    },
                    gauge={
                        "axis": {
                            "range": [0, upper]
                        },
                        "bar": {
                            "color": "#2563eb"
                        },
                        "steps": [
                            {
                                "range": [0, threshold],
                                "color": "#86efac"
                            },
                            {
                                "range": [threshold, upper],
                                "color": "#fca5a5"
                            }
                        ],
                        "threshold": {
                            "line": {
                                "color": "red",
                                "width": 4
                            },
                            "value": threshold
                        }
                    }
                )
            )

            fig.update_layout(height=350)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            with st.expander(
                "Détails techniques du prétraitement"
            ):

                st.write(
                    "Client de référence :",
                    result["client"]
                )

                st.write(
                    "Caractéristiques originales : 13"
                )

                st.write(
                    "Entrées du modèle : 26"
                )

                st.dataframe(
                    pd.DataFrame({
                        "Entrée": range(1, 27),
                        "Valeur": result[
                            "processed_values"
                        ]
                    }),
                    use_container_width=True,
                    hide_index=True
                )

            st.caption(
                "Le score affiché est une erreur "
                "de reconstruction, et non une "
                "probabilité de maladie cardiaque."
            )

        except Exception as e:

            st.error(
                f"Erreur pendant la prédiction : {e}"
            )
