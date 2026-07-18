"""
Module de réponses par templates — mode démo, 100% gratuit.

Rôle : générer des réponses en langage naturel aux questions de l'utilisateur
SANS appeler de LLM externe (aucune clé API, aucun coût d'inférence). Adapté
à une démo publique où l'on ne veut jamais être facturé.

Les réponses combinent :
  - des calculs déterministes sur le DataFrame de transactions (montants,
    catégories, dates) pour les questions chiffrées ;
  - les documents les plus pertinents retrouvés par recherche vectorielle
    (déjà gratuite, embeddings locaux) en repli pour les questions ouvertes.
"""

from __future__ import annotations

import unicodedata
from typing import Optional

import pandas as pd
from langchain_core.documents import Document

MOTS_CLES_ANOMALIE = ["anomal", "inhabituel", "suspect", "bizarre", "fraude"]
MOTS_CLES_RESUME = ["resum", "bilan", "flux du mois", "vue d'ensemble"]
MOTS_CLES_CATEGORIE_PRINCIPALE = [
    "categorie principale",
    "categorie de depense principale",
    "plus grosse depense",
]
MOTS_CLES_DEPENSE = ["combien", "depense", "cout", "montant"]


def _sans_accents(texte: str) -> str:
    """Normalise une chaîne pour une comparaison insensible aux accents/casse."""
    nfkd = unicodedata.normalize("NFKD", texte.lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _formater_montant(montant: float) -> str:
    return f"{montant:,.2f}€".replace(",", " ").replace(".", ",")


def _detecter_categorie(question: str, transactions: pd.DataFrame) -> Optional[str]:
    """Cherche si l'une des catégories connues est mentionnée dans la question."""
    if "categorie" not in transactions.columns:
        return None
    q = _sans_accents(question)
    for categorie in transactions["categorie"].dropna().unique():
        if _sans_accents(str(categorie)) in q:
            return categorie
    return None


def _reponse_depense_categorie(transactions: pd.DataFrame, categorie: str) -> str:
    sous_ensemble = transactions[
        (transactions["categorie"] == categorie) & (transactions["montant"] < 0)
    ]
    if sous_ensemble.empty:
        return f"Je ne trouve aucune dépense dans la catégorie « {categorie} »."
    total = sous_ensemble["montant"].abs().sum()
    nb = len(sous_ensemble)
    return (
        f"Vous avez dépensé **{_formater_montant(total)}** en « {categorie} » "
        f"sur {nb} transaction(s)."
    )


def _reponse_resume(transactions: pd.DataFrame) -> str:
    credits = transactions[transactions["montant"] > 0]["montant"].sum()
    debits = transactions[transactions["montant"] < 0]["montant"].sum()
    debut = pd.to_datetime(transactions["date"]).min().date()
    fin = pd.to_datetime(transactions["date"]).max().date()
    return (
        f"Sur la période du {debut} au {fin} ({len(transactions)} transactions) :\n"
        f"- Total crédits : **{_formater_montant(credits)}**\n"
        f"- Total débits : **{_formater_montant(abs(debits))}**\n"
        f"- Solde net : **{_formater_montant(credits + debits)}**"
    )


def _reponse_categorie_principale(transactions: pd.DataFrame) -> str:
    debits = transactions[transactions["montant"] < 0].copy()
    if debits.empty or "categorie" not in debits.columns:
        return "Je ne trouve pas assez d'informations sur les catégories de dépenses."
    debits["montant"] = debits["montant"].abs()
    par_categorie = debits.groupby("categorie")["montant"].sum().sort_values(ascending=False)
    if par_categorie.empty:
        return "Je ne trouve pas assez d'informations sur les catégories de dépenses."
    top, montant = par_categorie.index[0], par_categorie.iloc[0]
    return (
        f"Votre catégorie de dépense principale est **« {top} »**, "
        f"avec {_formater_montant(montant)} dépensés."
    )


def _reponse_anomalies(transactions: pd.DataFrame) -> str:
    from src.anomaly_detection import detecter_anomalies

    resultat = detecter_anomalies(transactions)
    anomalies = resultat[resultat["est_anomalie"]]
    if anomalies.empty:
        return "Aucune transaction inhabituelle détectée sur cette période. ✅"
    lignes = "\n".join(
        f"- {pd.to_datetime(row['date']).date()} — {row['libelle']} "
        f"({_formater_montant(abs(row['montant']))}) : {row['raison']}"
        for _, row in anomalies.head(5).iterrows()
    )
    return (
        f"J'ai détecté **{len(anomalies)} transaction(s) inhabituelle(s)** "
        f"(voir l'onglet Anomalies pour l'analyse complète) :\n{lignes}"
    )


def _reponse_depuis_sources(documents: list[Document]) -> str:
    """Repli générique : présente les passages les plus pertinents trouvés."""
    if not documents:
        return (
            "Je ne trouve pas d'information pertinente dans les documents indexés "
            "pour répondre à cette question."
        )
    extraits = "\n".join(f"- {doc.page_content}" for doc in documents[:4])
    return (
        "Voici les informations les plus pertinentes trouvées dans vos documents "
        f"(recherche sémantique) :\n{extraits}"
    )


def repondre_question(
    question: str,
    transactions: Optional[pd.DataFrame],
    documents: list[Document],
) -> str:
    """
    Génère une réponse déterministe à la question, sans appel LLM.

    Ordre de priorité : anomalies > résumé > catégorie principale >
    dépense par catégorie > repli sur les sources retrouvées par recherche
    sémantique.
    """
    q = _sans_accents(question)

    if transactions is not None and not transactions.empty:
        if any(mot in q for mot in MOTS_CLES_ANOMALIE):
            return _reponse_anomalies(transactions)
        if any(mot in q for mot in MOTS_CLES_RESUME):
            return _reponse_resume(transactions)
        if any(mot in q for mot in MOTS_CLES_CATEGORIE_PRINCIPALE):
            return _reponse_categorie_principale(transactions)
        categorie = _detecter_categorie(question, transactions)
        if categorie and any(mot in q for mot in MOTS_CLES_DEPENSE):
            return _reponse_depense_categorie(transactions, categorie)

    return _reponse_depuis_sources(documents)
