"""
Module de gestion des embeddings et de la base vectorielle.

Rôle : transformer les chunks de texte en vecteurs numériques (embeddings) à
l'aide du modèle local `all-MiniLM-L6-v2` (sentence-transformers), puis les
stocker/rechercher dans ChromaDB (base vectorielle locale persistée sur disque).

Choix technique : embeddings 100 % locaux et gratuits => aucune clé API requise
pour la vectorisation. Cela rend la démo autonome et le déploiement gratuit
(seul le LLM de réponse consomme une API).
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

# --- Constantes ---
MODELE_EMBEDDINGS: str = "all-MiniLM-L6-v2"   # 384 dimensions, rapide, multilingue correct
DOSSIER_CHROMA: str = "chroma_db"             # persistance sur disque
NOM_COLLECTION: str = "bankinsight"


class EmbeddingsLocaux(Embeddings):
    """
    Adaptateur LangChain autour de `sentence-transformers`.

    On implémente l'interface `Embeddings` de LangChain (méthodes `embed_documents`
    et `embed_query`) directement à partir du modèle SentenceTransformer. Cela
    évite toute dépendance à une API distante : le modèle est téléchargé une fois
    puis exécuté localement sur CPU.
    """

    def __init__(self, nom_modele: str = MODELE_EMBEDDINGS) -> None:
        # Import local : le chargement de sentence-transformers est coûteux, on ne
        # le déclenche qu'à la première instanciation réelle.
        from sentence_transformers import SentenceTransformer

        self._modele = SentenceTransformer(nom_modele)

    def embed_documents(self, textes: list[str]) -> list[list[float]]:
        """Vectorise une liste de documents (appelé lors de l'indexation)."""
        vecteurs = self._modele.encode(
            textes,
            normalize_embeddings=True,  # normalisation L2 => similarité cosinus fiable
            show_progress_bar=False,
        )
        return vecteurs.tolist()

    def embed_query(self, texte: str) -> list[float]:
        """Vectorise une requête utilisateur (appelé lors de la recherche)."""
        vecteur = self._modele.encode(
            texte,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vecteur.tolist()


class GestionnaireVectoriel:
    """
    Encapsule la base vectorielle ChromaDB : indexation, recherche, réinitialisation.

    Une seule instance suffit pour toute la session applicative. Le modèle
    d'embeddings n'est chargé qu'une fois (attribut partagé), car son chargement
    initial (téléchargement + init) est l'opération la plus lente.
    """

    def __init__(
        self,
        dossier: str = DOSSIER_CHROMA,
        fonction_embeddings: Optional[Embeddings] = None,
    ) -> None:
        self.dossier = dossier
        # Injection possible d'un faux embeddings pour les tests unitaires.
        self.embeddings: Embeddings = fonction_embeddings or EmbeddingsLocaux()
        self._store = self._ouvrir_store()

    def _ouvrir_store(self) -> Chroma:
        """(Ré)ouvre la collection Chroma persistée sur disque."""
        return Chroma(
            collection_name=NOM_COLLECTION,
            embedding_function=self.embeddings,
            persist_directory=self.dossier,
        )

    # --- Indexation ---
    def indexer(self, documents: list[Document]) -> int:
        """
        Ajoute des documents à la base vectorielle et retourne le nombre indexé.

        Chaque document est embeddé puis stocké avec ses métadonnées (source, page…),
        ce qui permettra de retrouver et citer l'origine de l'information.
        """
        if not documents:
            return 0
        self._store.add_documents(documents)
        return len(documents)

    # --- Recherche ---
    def recuperer(self, requete: str, k: int = 4) -> list[Document]:
        """
        Recherche les `k` chunks les plus proches sémantiquement de la requête.

        C'est l'étape "Retrieval" du RAG : on ne renvoie que le contexte pertinent
        au LLM, ce qui réduit le coût et les hallucinations.
        """
        return self._store.similarity_search(requete, k=k)

    def get_retriever(self, k: int = 4):
        """Retourne un retriever LangChain (interface standard pour les chaînes RAG)."""
        return self._store.as_retriever(search_kwargs={"k": k})

    # --- État / maintenance ---
    def compter(self) -> int:
        """Retourne le nombre de vecteurs actuellement indexés."""
        try:
            return self._store._collection.count()
        except Exception:
            return 0

    def reinitialiser(self) -> None:
        """
        Vide entièrement la base vectorielle (bouton « Réinitialiser la base »).

        On supprime le dossier de persistance puis on rouvre une collection vierge,
        garantissant qu'aucun ancien vecteur ne subsiste.
        """
        try:
            self._store.delete_collection()
        except Exception:
            pass
        # Suppression physique du dossier pour repartir totalement à neuf.
        chemin = Path(self.dossier)
        if chemin.exists():
            shutil.rmtree(chemin, ignore_errors=True)
        self._store = self._ouvrir_store()
