"""
Point d'entrée de l'application Streamlit BankInsight.

Rôle : définir la navigation multi-pages (Upload / Chat / Anomalies) et câbler
les modules du package `src` à l'interface utilisateur.

Trois pages :
  1. Upload & ingestion   : dépôt de fichiers, indexation, réinitialisation
  2. Chat conversationnel : questions/réponses RAG en streaming + sources citées
  3. Détection d'anomalies : analyse statistique + explication LLM + graphique

Lancement : `streamlit run app.py`
"""

from __future__ import annotations

import os
import tempfile

import pandas as pd
import streamlit as st

from src.ingestion import decouper_documents, ingerer_fichier
from src.llm_client import decrire_configuration

# ---------------------------------------------------------------------------
# Configuration générale de la page
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="BankInsight",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Questions proposées à l'utilisateur au démarrage du chat.
QUESTIONS_SUGGEREES: list[str] = [
    "Combien j'ai dépensé en restaurants ce mois-ci ?",
    "Résume mes flux du mois de juin",
    "Quelle est ma catégorie de dépense principale ?",
    "Y a-t-il des transactions inhabituelles ?",
]


# ---------------------------------------------------------------------------
# Initialisation de l'état de session
# ---------------------------------------------------------------------------
def _init_session() -> None:
    """Initialise les variables persistantes de la session Streamlit."""
    st.session_state.setdefault("messages", [])          # historique de chat
    st.session_state.setdefault("transactions", None)    # DataFrame agrégé
    st.session_state.setdefault("nb_documents", 0)       # nb chunks indexés
    st.session_state.setdefault("fichiers_indexes", [])  # noms des fichiers
    st.session_state.setdefault("question_predefinie", None)


@st.cache_resource(show_spinner="Chargement du moteur d'embeddings (1ère fois)…")
def get_gestionnaire():
    """
    Instancie (une seule fois) le gestionnaire vectoriel.

    `@st.cache_resource` garantit que le modèle d'embeddings — coûteux à charger —
    n'est initialisé qu'une fois et partagé entre toutes les interactions.
    """
    from src.embeddings import GestionnaireVectoriel

    return GestionnaireVectoriel()


def _ajouter_transactions(nouvelles: pd.DataFrame) -> None:
    """Agrège les nouvelles transactions à celles déjà chargées en session."""
    if nouvelles is None or nouvelles.empty:
        return
    actuel = st.session_state["transactions"]
    if actuel is None:
        st.session_state["transactions"] = nouvelles
    else:
        st.session_state["transactions"] = pd.concat(
            [actuel, nouvelles], ignore_index=True
        )


# ===========================================================================
# PAGE 1 — Upload & ingestion
# ===========================================================================
def page_upload() -> None:
    st.header("📥 Upload & ingestion")
    st.caption(
        "Déposez vos relevés bancaires (PDF) et vos exports comptables (Excel/CSV). "
        "Les documents sont découpés, vectorisés et stockés localement dans ChromaDB."
    )

    fichiers = st.file_uploader(
        "Glissez-déposez vos fichiers ici",
        type=["pdf", "csv", "xlsx", "xls"],
        accept_multiple_files=True,
        help="Formats acceptés : PDF, CSV, XLSX.",
    )

    col_a, col_b = st.columns([1, 1])

    with col_a:
        if st.button("🚀 Indexer les fichiers", type="primary", disabled=not fichiers):
            _indexer_fichiers(fichiers)

    with col_b:
        if st.button("🗑️ Réinitialiser la base"):
            get_gestionnaire().reinitialiser()
            st.session_state["nb_documents"] = 0
            st.session_state["fichiers_indexes"] = []
            st.session_state["transactions"] = None
            st.success("Base vectorielle réinitialisée.")

    # --- Indicateurs ---
    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Chunks indexés", st.session_state["nb_documents"])
    nb_tx = 0 if st.session_state["transactions"] is None else len(st.session_state["transactions"])
    c2.metric("Transactions détectées", nb_tx)
    c3.metric("Fichiers", len(st.session_state["fichiers_indexes"]))

    if st.session_state["fichiers_indexes"]:
        st.write("**Fichiers indexés :**")
        for nom in st.session_state["fichiers_indexes"]:
            st.write(f"- `{nom}`")


def _indexer_fichiers(fichiers) -> None:
    """Ingestion + chunking + indexation, avec barre de progression."""
    gestionnaire = get_gestionnaire()
    barre = st.progress(0.0, text="Indexation en cours…")
    total = len(fichiers)

    for i, fichier in enumerate(fichiers, start=1):
        try:
            # Streamlit fournit un objet en mémoire : on l'écrit dans un fichier
            # temporaire pour que pypdf/pandas puissent le lire par chemin.
            suffixe = os.path.splitext(fichier.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffixe) as tmp:
                tmp.write(fichier.getbuffer())
                chemin_tmp = tmp.name

            resultat = ingerer_fichier(chemin_tmp, fichier.name)
            chunks = decouper_documents(resultat["documents"])
            nb = gestionnaire.indexer(chunks)

            st.session_state["nb_documents"] += nb
            if fichier.name not in st.session_state["fichiers_indexes"]:
                st.session_state["fichiers_indexes"].append(fichier.name)
            _ajouter_transactions(resultat["transactions"])

            os.unlink(chemin_tmp)  # nettoyage du fichier temporaire
        except Exception as exc:
            st.error(f"Erreur sur « {fichier.name} » : {exc}")

        barre.progress(i / total, text=f"Indexé : {fichier.name}")

    barre.empty()
    st.success(f"✅ Indexation terminée ({total} fichier(s)).")


# ===========================================================================
# PAGE 2 — Chat conversationnel
# ===========================================================================
def page_chat() -> None:
    st.header("💬 Assistant conversationnel")

    if st.session_state["nb_documents"] == 0:
        st.info("➡️ Commencez par indexer des fichiers dans l'onglet **Upload & ingestion**.")
        return

    # --- Suggestions de questions (au démarrage) ---
    if not st.session_state["messages"]:
        st.caption("Quelques idées de questions :")
        cols = st.columns(2)
        for i, suggestion in enumerate(QUESTIONS_SUGGEREES):
            if cols[i % 2].button(suggestion, key=f"sugg_{i}"):
                st.session_state["question_predefinie"] = suggestion
                st.rerun()

    # --- Affichage de l'historique ---
    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                _afficher_sources(message["sources"])

    # --- Saisie utilisateur (zone de chat ou question prédéfinie) ---
    question = st.chat_input("Posez votre question sur vos finances…")
    if st.session_state["question_predefinie"]:
        question = st.session_state["question_predefinie"]
        st.session_state["question_predefinie"] = None

    if question:
        _traiter_question(question)


def _afficher_sources(sources: list[dict]) -> None:
    """Affiche les sources citées dans un panneau dépliable."""
    with st.expander(f"📎 {len(sources)} source(s) citée(s)"):
        for i, src in enumerate(sources, start=1):
            localisation = src["source"]
            if src.get("page"):
                localisation += f" — page {src['page']}"
            st.markdown(f"**[Source {i}]** `{localisation}`")
            st.caption(src["extrait"])


def _traiter_question(question: str) -> None:
    """Pipeline complet d'un tour de chat : retrieval + streaming + sources."""
    from src.rag_chain import ChaineRAG

    # 1) Affiche la question de l'utilisateur.
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # 2) Construit la chaîne RAG (gère l'absence de clé API proprement).
    try:
        chaine = ChaineRAG(get_gestionnaire(), k=4)
    except Exception as exc:
        st.error(f"Configuration LLM invalide : {exc}")
        return

    # 3) Retrieval : on récupère les sources AVANT de streamer la réponse.
    documents = chaine.recuperer(question)
    historique = st.session_state["messages"][:-1]  # tours précédents

    # 4) Génération en streaming token par token.
    with st.chat_message("assistant"):
        try:
            flux = chaine.repondre_en_streaming(question, documents, historique)
            reponse = st.write_stream(flux)
        except Exception as exc:
            st.error(f"Erreur lors de la génération : {exc}")
            return

        # 5) Prépare et affiche les sources.
        sources = [
            {
                "source": doc.metadata.get("source", "inconnu"),
                "page": doc.metadata.get("page"),
                "extrait": doc.page_content[:300]
                + ("…" if len(doc.page_content) > 300 else ""),
            }
            for doc in documents
        ]
        _afficher_sources(sources)

    # 6) Mémorise la réponse dans l'historique.
    st.session_state["messages"].append(
        {"role": "assistant", "content": reponse, "sources": sources}
    )


# ===========================================================================
# PAGE 3 — Détection d'anomalies
# ===========================================================================
def page_anomalies() -> None:
    st.header("🔎 Détection d'anomalies")

    transactions = st.session_state["transactions"]
    if transactions is None or transactions.empty:
        st.info(
            "➡️ Aucune transaction disponible. Indexez un relevé (PDF) ou un fichier "
            "CSV/Excel de transactions dans l'onglet **Upload & ingestion**."
        )
        return

    st.caption(
        "Analyse statistique des montants et fréquences, avec explication en "
        "langage naturel par le LLM pour chaque anomalie détectée."
    )

    # Import local : le module d'anomalies charge numpy/plotly à la demande.
    from src.anomaly_detection import (
        construire_graphique,
        detecter_anomalies,
        expliquer_anomalies,
    )

    seuil = st.slider(
        "Sensibilité (seuil de z-score)",
        min_value=1.5,
        max_value=4.0,
        value=2.5,
        step=0.1,
        help="Plus le seuil est bas, plus la détection est stricte.",
    )

    resultat = detecter_anomalies(transactions, seuil_zscore=seuil)
    anomalies = resultat[resultat["est_anomalie"]]

    c1, c2 = st.columns(2)
    c1.metric("Transactions analysées", len(resultat))
    c2.metric("Anomalies détectées", len(anomalies))

    # --- Graphique timeline ---
    st.plotly_chart(construire_graphique(resultat), use_container_width=True)

    if anomalies.empty:
        st.success("Aucune anomalie détectée avec ce seuil. ✅")
        return

    # --- Tableau des anomalies ---
    st.subheader("Transactions signalées")
    st.dataframe(
        anomalies[["date", "libelle", "categorie", "montant", "raison"]],
        use_container_width=True,
        hide_index=True,
    )

    # --- Explication LLM ---
    st.subheader("🧠 Explications de l'assistant")
    if st.button("Générer les explications", type="primary"):
        try:
            with st.spinner("Analyse en cours…"):
                explications = expliquer_anomalies(anomalies)
            for exp in explications:
                st.markdown(f"- {exp}")
        except Exception as exc:
            st.error(f"Impossible de générer les explications : {exc}")


# ===========================================================================
# Navigation principale
# ===========================================================================
def main() -> None:
    _init_session()

    with st.sidebar:
        st.title("🏦 BankInsight")
        st.caption("Assistant RAG pour relevés bancaires & comptabilité")
        page = st.radio(
            "Navigation",
            ["📥 Upload & ingestion", "💬 Chat", "🔎 Anomalies"],
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("**LLM actif**")
        st.code(decrire_configuration(), language="text")
        st.caption(f"Chunks indexés : {st.session_state['nb_documents']}")

    if page.startswith("📥"):
        page_upload()
    elif page.startswith("💬"):
        page_chat()
    else:
        page_anomalies()


if __name__ == "__main__":
    main()
