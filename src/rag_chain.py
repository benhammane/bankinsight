"""
Module de la chaîne RAG (Retrieval Augmented Generation) — mode démo.

Rôle : orchestrer le pipeline de réponse :
  1. récupérer les chunks les plus pertinents dans ChromaDB (retrieval,
     embeddings locaux gratuits)
  2. générer une réponse par templates déterministes à partir des
     transactions et des sources retrouvées (voir `src.demo_assistant`)
  3. exposer les sources citées (fichier + extrait d'origine)

Aucun appel à une API LLM payante n'est effectué : ce module tourne sans
clé API et sans coût d'inférence, adapté à une démo publique.
"""

from __future__ import annotations

from typing import Iterator, Optional

import pandas as pd
from langchain_core.documents import Document

from src.demo_assistant import repondre_question
from src.embeddings import GestionnaireVectoriel


class ChaineRAG:
    """
    Chaîne RAG réutilisable : retrieval (recherche sémantique) + génération
    de réponse par templates, restituée en streaming pour l'UI.
    """

    def __init__(
        self,
        gestionnaire: GestionnaireVectoriel,
        transactions: Optional[pd.DataFrame] = None,
        k: int = 4,
    ) -> None:
        self.gestionnaire = gestionnaire
        self.transactions = transactions
        self.k = k

    def recuperer(self, question: str) -> list[Document]:
        """Étape Retrieval : renvoie les k chunks les plus pertinents."""
        return self.gestionnaire.recuperer(question, k=self.k)

    def repondre_en_streaming(
        self,
        question: str,
        documents: list[Document],
        historique: list[dict] | None = None,
    ) -> Iterator[str]:
        """
        Étape Génération : construit la réponse par templates et la restitue
        mot par mot pour conserver l'effet de streaming dans l'interface.

        `historique` n'est pas exploité (les réponses par templates sont
        stateless) ; le paramètre est conservé pour garder la même
        signature côté appelant (page de chat).
        """
        reponse = repondre_question(question, self.transactions, documents)
        mots = reponse.split(" ")
        for i, mot in enumerate(mots):
            yield mot + (" " if i < len(mots) - 1 else "")
