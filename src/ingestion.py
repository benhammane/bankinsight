"""
Module d'ingestion des documents.

Rôle : charger les fichiers déposés par l'utilisateur (PDF de relevés bancaires,
fichiers Excel/CSV de comptabilité), en extraire le texte et les découper en
"chunks" exploitables par la base vectorielle.

Deux sorties possibles pour chaque fichier :
  - `documents` : une liste de `Document` LangChain (texte + métadonnées de source),
    destinée à la vectorisation pour le RAG.
  - `transactions` : un `DataFrame` normalisé (si le fichier contient des
    transactions bancaires), destiné à la détection d'anomalies.

Ce module ne fait AUCUN appel réseau : il transforme des fichiers bruts en
objets Python prêts à l'emploi.
"""

from __future__ import annotations

import os
import re
from typing import Optional, TypedDict

import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

# ---------------------------------------------------------------------------
# Schéma canonique d'une transaction
# ---------------------------------------------------------------------------
# On normalise TOUTES les sources (CSV, Excel, PDF) vers ces colonnes afin que
# la détection d'anomalies reçoive toujours la même structure.
COLONNES_TRANSACTION: list[str] = [
    "date",       # datetime : date de l'opération
    "heure",      # str "HH:MM" ou None : heure de l'opération (utile pour détecter 4h du matin)
    "libelle",    # str : description de l'opération
    "categorie",  # str ou None : catégorie de dépense
    "montant",    # float : montant signé (négatif = débit, positif = crédit)
    "iban",       # str ou None : IBAN destinataire éventuel
    "source",     # str : nom du fichier d'origine (traçabilité)
]

# Paramètres de chunking : un chunk de ~1000 caractères avec 150 de recouvrement
# est un bon compromis pour des relevés bancaires (contexte suffisant sans diluer
# la pertinence de la recherche vectorielle).
TAILLE_CHUNK: int = 1000
RECOUVREMENT_CHUNK: int = 150


class ResultatIngestion(TypedDict):
    """Résultat structuré de l'ingestion d'un fichier."""

    documents: list[Document]           # chunks prêts pour la vectorisation
    transactions: Optional[pd.DataFrame]  # transactions normalisées (ou None)


# ---------------------------------------------------------------------------
# Détection du type de fichier
# ---------------------------------------------------------------------------
def _extension(nom_fichier: str) -> str:
    """Retourne l'extension du fichier en minuscules (sans le point)."""
    return os.path.splitext(nom_fichier)[1].lower().lstrip(".")


# ---------------------------------------------------------------------------
# Chargement PDF
# ---------------------------------------------------------------------------
def charger_pdf(chemin: str, nom_fichier: str) -> list[Document]:
    """
    Extrait le texte d'un relevé PDF, page par page.

    Chaque page devient un `Document` distinct dont les métadonnées conservent
    le nom du fichier et le numéro de page : c'est ce qui permettra, plus tard,
    de CITER LA SOURCE (fichier + page) dans les réponses du RAG.
    """
    try:
        lecteur = PdfReader(chemin)
    except Exception as exc:  # PDF illisible / corrompu
        raise ValueError(f"Impossible de lire le PDF '{nom_fichier}' : {exc}") from exc

    documents: list[Document] = []
    for num_page, page in enumerate(lecteur.pages, start=1):
        texte = page.extract_text() or ""
        if not texte.strip():
            continue  # on ignore les pages vides (scans sans OCR, etc.)
        documents.append(
            Document(
                page_content=texte,
                metadata={
                    "source": nom_fichier,
                    "type": "pdf",
                    "page": num_page,
                },
            )
        )
    return documents


# ---------------------------------------------------------------------------
# Chargement des fichiers tabulaires (CSV / Excel)
# ---------------------------------------------------------------------------
def _normaliser_colonnes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Uniformise les noms de colonnes (minuscules, sans accents/espaces) pour
    reconnaître les colonnes quelle que soit leur casse d'origine.
    """
    correspondances = {
        "date": "date",
        "heure": "heure",
        "libelle": "libelle",
        "libellé": "libelle",
        "description": "libelle",
        "categorie": "categorie",
        "catégorie": "categorie",
        "montant": "montant",
        "amount": "montant",
        "iban": "iban",
        "iban_destinataire": "iban",
        "beneficiaire": "iban",
    }
    renommage = {}
    for col in df.columns:
        cle = str(col).strip().lower()
        if cle in correspondances:
            renommage[col] = correspondances[cle]
    return df.rename(columns=renommage)


def _dataframe_vers_transactions(
    df: pd.DataFrame, nom_fichier: str
) -> Optional[pd.DataFrame]:
    """
    Tente de convertir un DataFrame quelconque vers le schéma canonique de
    transactions. Retourne None si le fichier ne ressemble pas à des transactions
    (colonnes 'date' et 'montant' absentes).
    """
    df = _normaliser_colonnes(df)
    if "date" not in df.columns or "montant" not in df.columns:
        return None  # ce n'est pas une table de transactions

    tx = pd.DataFrame()
    tx["date"] = pd.to_datetime(df["date"], errors="coerce")
    tx["heure"] = df["heure"].astype(str) if "heure" in df.columns else None
    tx["libelle"] = df["libelle"].astype(str) if "libelle" in df.columns else ""
    tx["categorie"] = df["categorie"].astype(str) if "categorie" in df.columns else None
    # Nettoyage du montant : on accepte les virgules décimales et les symboles €.
    tx["montant"] = (
        df["montant"]
        .astype(str)
        .str.replace("€", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
    tx["montant"] = pd.to_numeric(tx["montant"], errors="coerce")
    tx["iban"] = df["iban"].astype(str) if "iban" in df.columns else None
    tx["source"] = nom_fichier

    # On élimine les lignes inexploitables (date ou montant manquant).
    tx = tx.dropna(subset=["date", "montant"]).reset_index(drop=True)
    return tx[COLONNES_TRANSACTION] if not tx.empty else None


def _transactions_vers_documents(
    tx: pd.DataFrame, nom_fichier: str
) -> list[Document]:
    """
    Convertit chaque transaction en une phrase lisible (un Document par ligne).

    Choix RAG important : plutôt que de vectoriser un gros bloc CSV brut, on crée
    UN document par transaction, rédigé en langage naturel. La recherche
    vectorielle est ainsi bien plus pertinente (« combien chez le restaurant ? »
    matche les lignes de type restaurant), et chaque source citée correspond à
    une opération précise.
    """
    documents: list[Document] = []
    for _, ligne in tx.iterrows():
        sens = "crédit" if ligne["montant"] >= 0 else "débit"
        phrase = (
            f"Le {ligne['date'].date()}, {sens} de {abs(ligne['montant']):.2f}€ "
            f"— {ligne['libelle']}"
        )
        if ligne.get("categorie") and str(ligne["categorie"]) != "None":
            phrase += f" (catégorie : {ligne['categorie']})"
        if ligne.get("heure") and str(ligne["heure"]) != "None":
            phrase += f" à {ligne['heure']}"
        if ligne.get("iban") and str(ligne["iban"]) != "None":
            phrase += f" vers l'IBAN {ligne['iban']}"

        documents.append(
            Document(
                page_content=phrase,
                metadata={
                    "source": nom_fichier,
                    "type": "transaction",
                    "date": str(ligne["date"].date()),
                    "montant": float(ligne["montant"]),
                },
            )
        )
    return documents


def charger_csv(chemin: str, nom_fichier: str) -> ResultatIngestion:
    """Charge un CSV : produit des documents lisibles + les transactions normalisées."""
    try:
        # On tente d'abord le séparateur automatique (virgule ou point-virgule).
        df = pd.read_csv(chemin, sep=None, engine="python")
    except Exception as exc:
        raise ValueError(f"Impossible de lire le CSV '{nom_fichier}' : {exc}") from exc

    transactions = _dataframe_vers_transactions(df, nom_fichier)
    if transactions is not None:
        documents = _transactions_vers_documents(transactions, nom_fichier)
    else:
        # Fichier tabulaire non transactionnel : on vectorise son contenu brut.
        documents = [
            Document(
                page_content=df.to_csv(index=False),
                metadata={"source": nom_fichier, "type": "csv"},
            )
        ]
    return {"documents": documents, "transactions": transactions}


def charger_excel(chemin: str, nom_fichier: str) -> ResultatIngestion:
    """
    Charge un Excel multi-feuilles : chaque feuille est ingérée séparément.

    Les feuilles ressemblant à des transactions alimentent la détection
    d'anomalies ; les autres (ex : bilan comptable) sont simplement vectorisées.
    """
    try:
        feuilles = pd.read_excel(chemin, sheet_name=None)  # dict {nom_feuille: df}
    except Exception as exc:
        raise ValueError(f"Impossible de lire l'Excel '{nom_fichier}' : {exc}") from exc

    documents: list[Document] = []
    transactions_globales: list[pd.DataFrame] = []

    for nom_feuille, df in feuilles.items():
        source_feuille = f"{nom_fichier} › {nom_feuille}"
        tx = _dataframe_vers_transactions(df, source_feuille)
        if tx is not None:
            transactions_globales.append(tx)
            documents.extend(_transactions_vers_documents(tx, source_feuille))
        else:
            # Feuille "métier" (charges, produits, factures) : on la décrit ligne à ligne.
            for _, ligne in df.iterrows():
                contenu = " | ".join(
                    f"{col} : {val}" for col, val in ligne.items() if pd.notna(val)
                )
                if contenu.strip():
                    documents.append(
                        Document(
                            page_content=f"[{nom_feuille}] {contenu}",
                            metadata={
                                "source": source_feuille,
                                "type": "excel",
                                "feuille": nom_feuille,
                            },
                        )
                    )

    transactions = (
        pd.concat(transactions_globales, ignore_index=True)
        if transactions_globales
        else None
    )
    return {"documents": documents, "transactions": transactions}


# ---------------------------------------------------------------------------
# Extraction des transactions depuis un PDF (best effort)
# ---------------------------------------------------------------------------
# Format attendu dans le relevé PDF généré (voir data/sample) :
#   2026-06-03 | 14:32 | CARREFOUR MARKET | courses | -45.20
_MOTIF_LIGNE_PDF = re.compile(
    r"(?P<date>\d{4}-\d{2}-\d{2})\s*\|\s*"
    r"(?P<heure>\d{2}:\d{2})\s*\|\s*"
    r"(?P<libelle>[^|]+?)\s*\|\s*"
    r"(?P<categorie>[^|]+?)\s*\|\s*"
    r"(?P<montant>-?\d+[.,]\d{2})"
)


def extraire_transactions_pdf(
    documents: list[Document], nom_fichier: str
) -> Optional[pd.DataFrame]:
    """
    Tente d'extraire des transactions depuis le texte d'un PDF de relevé.

    On s'appuie sur un motif regex correspondant au format tabulaire du relevé.
    Si aucune ligne ne correspond, on renvoie None (le PDF reste utilisable pour
    le RAG, mais pas pour la détection d'anomalies).
    """
    lignes: list[dict] = []
    for doc in documents:
        for m in _MOTIF_LIGNE_PDF.finditer(doc.page_content):
            montant = float(m.group("montant").replace(",", "."))
            lignes.append(
                {
                    "date": pd.to_datetime(m.group("date")),
                    "heure": m.group("heure"),
                    "libelle": m.group("libelle").strip(),
                    "categorie": m.group("categorie").strip(),
                    "montant": montant,
                    "iban": None,
                    "source": nom_fichier,
                }
            )
    if not lignes:
        return None
    return pd.DataFrame(lignes)[COLONNES_TRANSACTION]


# ---------------------------------------------------------------------------
# Point d'entrée unifié
# ---------------------------------------------------------------------------
def ingerer_fichier(chemin: str, nom_fichier: str) -> ResultatIngestion:
    """
    Ingestion d'un fichier quel que soit son format (dispatch par extension).

    Retourne toujours un `ResultatIngestion` (documents + transactions éventuelles).
    Lève `ValueError` si le format n'est pas supporté ou si le fichier est illisible.
    """
    ext = _extension(nom_fichier)

    if ext == "pdf":
        documents = charger_pdf(chemin, nom_fichier)
        transactions = extraire_transactions_pdf(documents, nom_fichier)
        return {"documents": documents, "transactions": transactions}

    if ext == "csv":
        return charger_csv(chemin, nom_fichier)

    if ext in ("xlsx", "xls"):
        return charger_excel(chemin, nom_fichier)

    raise ValueError(
        f"Format non supporté pour '{nom_fichier}' (.{ext}). "
        "Formats acceptés : PDF, CSV, XLSX."
    )


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def decouper_documents(documents: list[Document]) -> list[Document]:
    """
    Découpe les documents volumineux en chunks de taille homogène.

    Les documents courts (une transaction = une phrase) ne sont pas fractionnés :
    le splitter ne coupe que ce qui dépasse `TAILLE_CHUNK`. Les métadonnées de
    source sont automatiquement propagées à chaque chunk.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=TAILLE_CHUNK,
        chunk_overlap=RECOUVREMENT_CHUNK,
        separators=["\n\n", "\n", ". ", " ", ""],  # coupe aux frontières naturelles
    )
    return splitter.split_documents(documents)
