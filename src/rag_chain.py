"""
Module de la chaîne RAG (Retrieval Augmented Generation).

Rôle : orchestrer le pipeline de réponse :
  1. récupérer les chunks les plus pertinents dans ChromaDB (retrieval)
  2. construire un prompt enrichi de ce contexte + l'historique de conversation
  3. interroger le LLM (Claude / OpenAI) en streaming
  4. exposer les sources citées (fichier + extrait d'origine)

C'est le cœur "RAG" du projet : le LLM ne répond jamais de mémoire, il s'appuie
uniquement sur les documents indexés de l'utilisateur, et cite ses sources.
"""

from __future__ import annotations

from typing import Iterator

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.embeddings import GestionnaireVectoriel
from src.llm_client import obtenir_modele_chat

# ---------------------------------------------------------------------------
# Prompt système : cadre le comportement du modèle
# ---------------------------------------------------------------------------
# Consignes clés : répondre UNIQUEMENT à partir du contexte fourni, citer les
# sources par leur numéro, et admettre l'absence d'information plutôt qu'inventer.
PROMPT_SYSTEME = """Tu es BankInsight, un assistant financier qui répond aux \
questions de l'utilisateur sur SES relevés bancaires et documents comptables.

Règles impératives :
1. Réponds UNIQUEMENT à partir du CONTEXTE fourni ci-dessous. N'invente aucun \
chiffre, aucune transaction.
2. Si l'information n'est pas dans le contexte, dis-le clairement \
(« Je ne trouve pas cette information dans les documents fournis. »).
3. Cite tes sources en fin de phrase avec leur numéro, par exemple : [Source 1].
4. Pour les questions chiffrées (totaux, moyennes), calcule à partir des \
transactions du contexte et montre le détail si utile.
5. Réponds en français, de façon concise et professionnelle.
"""


def _formater_contexte(documents: list[Document]) -> str:
    """
    Met en forme les chunks récupérés en un bloc de contexte numéroté.

    Chaque source est préfixée par [Source N] avec son fichier d'origine : le
    modèle peut ainsi référencer précisément l'origine de chaque information.
    """
    blocs: list[str] = []
    for i, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "document inconnu")
        page = doc.metadata.get("page")
        localisation = f"{source}, page {page}" if page else source
        blocs.append(f"[Source {i}] ({localisation})\n{doc.page_content}")
    return "\n\n".join(blocs)


class ChaineRAG:
    """
    Chaîne RAG réutilisable : retrieval + génération en streaming + sources.

    On sépare volontairement `recuperer()` et `repondre_en_streaming()` afin que
    l'interface puisse d'abord afficher/retenir les sources, puis streamer la
    réponse token par token.
    """

    def __init__(self, gestionnaire: GestionnaireVectoriel, k: int = 4) -> None:
        self.gestionnaire = gestionnaire
        self.k = k
        # Le modèle est instancié à la volée (streaming activé).
        self._llm = obtenir_modele_chat(temperature=0.0, streaming=True)

    def recuperer(self, question: str) -> list[Document]:
        """Étape Retrieval : renvoie les k chunks les plus pertinents."""
        return self.gestionnaire.recuperer(question, k=self.k)

    def _construire_messages(
        self,
        question: str,
        documents: list[Document],
        historique: list[dict] | None = None,
    ) -> list:
        """
        Assemble la liste de messages envoyée au LLM :
        system (règles) + historique + contexte + question courante.
        """
        contexte = _formater_contexte(documents)
        messages: list = [SystemMessage(content=PROMPT_SYSTEME)]

        # On rejoue l'historique de la conversation pour garder le fil.
        for tour in historique or []:
            if tour["role"] == "user":
                messages.append(HumanMessage(content=tour["content"]))
            elif tour["role"] == "assistant":
                messages.append(AIMessage(content=tour["content"]))

        # La question courante est enrichie du contexte récupéré.
        messages.append(
            HumanMessage(
                content=(
                    f"CONTEXTE :\n{contexte}\n\n"
                    f"QUESTION : {question}\n\n"
                    "Réponds en t'appuyant sur le contexte et cite les sources."
                )
            )
        )
        return messages

    def repondre_en_streaming(
        self,
        question: str,
        documents: list[Document],
        historique: list[dict] | None = None,
    ) -> Iterator[str]:
        """
        Étape Génération : streame la réponse du LLM token par token.

        `documents` est passé en argument (et non re-récupéré) pour que l'appelant
        ait déjà les sources en main avant/pendant l'affichage de la réponse.
        """
        messages = self._construire_messages(question, documents, historique)
        for morceau in self._llm.stream(messages):
            # Chaque `morceau` est un AIMessageChunk : on ne renvoie que le texte.
            if morceau.content:
                yield morceau.content
