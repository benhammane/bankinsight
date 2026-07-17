"""
Module de détection d'anomalies sur les transactions.

Rôle : identifier les transactions "hors norme" par une analyse statistique,
puis demander au LLM d'expliquer EN LANGAGE NATUREL pourquoi chaque anomalie
détectée est suspecte.

Trois familles de signaux sont combinées :
  1. Montant   : z-score élevé (montant très éloigné de la moyenne des dépenses)
  2. Horaire   : opération à une heure inhabituelle (nuit, ex : 2h-5h du matin)
  3. Bénéficiaire : virement vers un IBAN externe (destinataire renseigné)

La partie statistique est déterministe et explicable ; le LLM n'intervient que
pour verbaliser le risque, jamais pour décider ce qui est une anomalie.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# --- Paramètres de détection ---
SEUIL_ZSCORE_DEFAUT: float = 2.5   # au-delà, un montant est jugé aberrant
HEURE_NUIT_DEBUT: int = 0          # plage horaire "nuit" (inclus)
HEURE_NUIT_FIN: int = 5            # plage horaire "nuit" (exclus)


def _heure_en_int(valeur: object) -> int | None:
    """Convertit une heure 'HH:MM' en heure entière (0-23), ou None si invalide."""
    if valeur is None:
        return None
    texte = str(valeur).strip()
    if not texte or texte.lower() == "none" or ":" not in texte:
        return None
    try:
        return int(texte.split(":")[0])
    except (ValueError, IndexError):
        return None


def detecter_anomalies(
    transactions: pd.DataFrame, seuil_zscore: float = SEUIL_ZSCORE_DEFAUT
) -> pd.DataFrame:
    """
    Analyse les transactions et marque les anomalies.

    Le z-score est calculé UNIQUEMENT sur les débits (dépenses), car c'est là que
    se trouvent les fraudes/erreurs recherchées ; mélanger salaire et dépenses
    fausserait la moyenne.

    Args:
        transactions : DataFrame au schéma canonique (voir ingestion.COLONNES_TRANSACTION).
        seuil_zscore : au-delà de cette valeur absolue, le montant est anormal.

    Returns:
        Une copie du DataFrame enrichie de trois colonnes :
          - `zscore`       : score statistique du montant (débits uniquement)
          - `est_anomalie` : booléen
          - `raison`       : explication courte et factuelle du déclenchement
    """
    df = transactions.copy().reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # --- 1) Signal montant : z-score sur les débits ---
    debits = df[df["montant"] < 0]["montant"].abs()
    moyenne = debits.mean() if not debits.empty else 0.0
    ecart_type = debits.std(ddof=0) if len(debits) > 1 else 0.0

    def _zscore(montant: float) -> float:
        if montant >= 0 or ecart_type == 0:
            return 0.0
        return (abs(montant) - moyenne) / ecart_type

    df["zscore"] = df["montant"].apply(_zscore)

    # --- Construction du drapeau + raison, ligne par ligne ---
    raisons: list[str] = []
    drapeaux: list[bool] = []
    for _, ligne in df.iterrows():
        motifs: list[str] = []

        # (1) Montant aberrant
        if abs(ligne["zscore"]) >= seuil_zscore:
            motifs.append(
                f"montant inhabituel ({abs(ligne['montant']):.0f}€, "
                f"z-score {ligne['zscore']:.1f})"
            )

        # (2) Horaire nocturne
        heure = _heure_en_int(ligne.get("heure"))
        if heure is not None and HEURE_NUIT_DEBUT <= heure < HEURE_NUIT_FIN:
            motifs.append(f"opération nocturne ({heure:02d}h)")

        # (3) Virement vers un IBAN externe renseigné
        iban = ligne.get("iban")
        if iban is not None and str(iban).strip() not in ("", "None", "nan"):
            motifs.append(f"virement vers un IBAN externe ({str(iban).strip()})")

        drapeaux.append(bool(motifs))
        raisons.append(" ; ".join(motifs) if motifs else "")

    df["est_anomalie"] = drapeaux
    df["raison"] = raisons
    return df


def construire_graphique(df: pd.DataFrame) -> go.Figure:
    """
    Construit la timeline Plotly des transactions, anomalies surlignées en rouge.

    Les débits sont affichés en valeur absolue pour une lecture plus intuitive
    de l'amplitude des dépenses dans le temps.
    """
    normales = df[~df["est_anomalie"]]
    anomalies = df[df["est_anomalie"]]

    figure = go.Figure()

    # Transactions normales (bleu)
    figure.add_trace(
        go.Scatter(
            x=normales["date"],
            y=normales["montant"].abs(),
            mode="markers",
            name="Normales",
            marker=dict(color="#2563eb", size=8),
            text=normales["libelle"],
            hovertemplate="%{text}<br>%{y:.2f}€<br>%{x|%d/%m/%Y}<extra></extra>",
        )
    )

    # Anomalies (rouge, plus grosses)
    figure.add_trace(
        go.Scatter(
            x=anomalies["date"],
            y=anomalies["montant"].abs(),
            mode="markers",
            name="Anomalies",
            marker=dict(color="#dc2626", size=14, symbol="x"),
            text=anomalies["libelle"],
            hovertemplate="⚠️ %{text}<br>%{y:.2f}€<br>%{x|%d/%m/%Y}<extra></extra>",
        )
    )

    figure.update_layout(
        title="Transactions dans le temps (anomalies en rouge)",
        xaxis_title="Date",
        yaxis_title="Montant (€)",
        template="plotly_white",
        height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return figure


# ---------------------------------------------------------------------------
# Explication en langage naturel par le LLM
# ---------------------------------------------------------------------------
PROMPT_SYSTEME_ANOMALIE = """Tu es un analyste anti-fraude bancaire. On te fournit \
une transaction jugée statistiquement anormale ainsi que le motif technique du \
déclenchement. Explique en UNE à DEUX phrases, en français clair et non alarmiste, \
pourquoi cette transaction mérite une vérification. Ne réclame aucune information \
supplémentaire, base-toi uniquement sur les données fournies."""


def expliquer_anomalies(anomalies: pd.DataFrame, limite: int = 10) -> list[str]:
    """
    Demande au LLM d'expliquer chaque anomalie en langage naturel.

    Args:
        anomalies : sous-ensemble du DataFrame où `est_anomalie` est vrai.
        limite    : nombre maximum d'anomalies expliquées (maîtrise du coût/temps).

    Returns:
        Une liste de chaînes Markdown, une par anomalie (préfixée date + libellé).
    """
    # Import local : on ne charge le client LLM que si l'utilisateur demande
    # explicitement les explications (évite d'exiger une clé API pour le reste).
    from langchain_core.messages import HumanMessage, SystemMessage

    from src.llm_client import obtenir_modele_chat

    llm = obtenir_modele_chat(temperature=0.0, streaming=False)
    explications: list[str] = []

    for _, ligne in anomalies.head(limite).iterrows():
        description = (
            f"Date : {pd.to_datetime(ligne['date']).date()}\n"
            f"Libellé : {ligne['libelle']}\n"
            f"Catégorie : {ligne.get('categorie')}\n"
            f"Montant : {ligne['montant']:.2f}€\n"
            f"Motif technique : {ligne['raison']}"
        )
        messages = [
            SystemMessage(content=PROMPT_SYSTEME_ANOMALIE),
            HumanMessage(content=description),
        ]
        reponse = llm.invoke(messages)
        titre = f"**{pd.to_datetime(ligne['date']).date()} — {ligne['libelle']}**"
        explications.append(f"{titre} : {reponse.content.strip()}")

    return explications
