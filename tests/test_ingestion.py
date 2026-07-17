"""
Tests unitaires du module d'ingestion.

Rôle : garantir que le chargement et le chunking des documents se comportent
comme attendu (transactions correctement normalisées, métadonnées de source
présentes, formats non supportés rejetés).

Ces tests n'exigent AUCUNE clé API ni réseau : ils portent uniquement sur la
transformation de fichiers, ce qui les rend rapides et déterministes.
"""

from __future__ import annotations

import os
import tempfile

import pandas as pd
import pytest

from src.ingestion import (
    COLONNES_TRANSACTION,
    decouper_documents,
    ingerer_fichier,
)


def _ecrire_csv_temporaire(contenu: str) -> str:
    """Écrit un CSV temporaire et retourne son chemin."""
    fichier = tempfile.NamedTemporaryFile(
        delete=False, suffix=".csv", mode="w", encoding="utf-8", newline=""
    )
    fichier.write(contenu)
    fichier.close()
    return fichier.name


def test_ingestion_csv_transactions() -> None:
    """Un CSV de transactions doit produire des documents ET un DataFrame normalisé."""
    csv = (
        "date,heure,libelle,categorie,montant,iban_destinataire\n"
        "2026-06-03,14:32,CARREFOUR,courses,-45.20,\n"
        "2026-06-25,09:00,SALAIRE,revenu,2500.00,\n"
    )
    chemin = _ecrire_csv_temporaire(csv)
    try:
        resultat = ingerer_fichier(chemin, "transactions_test.csv")
    finally:
        os.unlink(chemin)

    # Deux transactions => deux documents (un par ligne).
    assert len(resultat["documents"]) == 2

    transactions = resultat["transactions"]
    assert transactions is not None
    assert list(transactions.columns) == COLONNES_TRANSACTION
    assert len(transactions) == 2

    # Le montant doit être correctement parsé en float signé.
    assert transactions.iloc[0]["montant"] == pytest.approx(-45.20)
    assert transactions.iloc[1]["montant"] == pytest.approx(2500.00)

    # La métadonnée de source doit être présente (indispensable pour la citation).
    assert resultat["documents"][0].metadata["source"] == "transactions_test.csv"


def test_montant_avec_virgule_et_euro() -> None:
    """Le nettoyage doit accepter la virgule décimale et le symbole €."""
    csv = "date,libelle,montant\n2026-06-10,ESSENCE,\"-62,90 €\"\n"
    chemin = _ecrire_csv_temporaire(csv)
    try:
        resultat = ingerer_fichier(chemin, "montant_test.csv")
    finally:
        os.unlink(chemin)

    transactions = resultat["transactions"]
    assert transactions is not None
    assert transactions.iloc[0]["montant"] == pytest.approx(-62.90)


def test_format_non_supporte() -> None:
    """Un format inconnu doit lever une ValueError explicite."""
    with pytest.raises(ValueError):
        ingerer_fichier("peu_importe.txt", "notes.txt")


def test_decoupage_conserve_les_metadonnees() -> None:
    """Le chunking ne doit pas perdre les métadonnées de source."""
    csv = "date,libelle,montant\n2026-06-01,TEST,-10.00\n"
    chemin = _ecrire_csv_temporaire(csv)
    try:
        resultat = ingerer_fichier(chemin, "meta_test.csv")
    finally:
        os.unlink(chemin)

    chunks = decouper_documents(resultat["documents"])
    assert len(chunks) >= 1
    assert all("source" in c.metadata for c in chunks)


def test_csv_non_transactionnel_reste_vectorisable() -> None:
    """Un CSV sans colonnes date/montant ne produit pas de transactions mais reste indexable."""
    csv = "produit,stock\nStylo,120\nCahier,45\n"
    chemin = _ecrire_csv_temporaire(csv)
    try:
        resultat = ingerer_fichier(chemin, "inventaire.csv")
    finally:
        os.unlink(chemin)

    assert resultat["transactions"] is None
    assert len(resultat["documents"]) >= 1
