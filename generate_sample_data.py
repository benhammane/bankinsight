"""
Génère des données bancaires fictives dans data/sample/ pour démontrer BankInsight
sans avoir à fournir de vrais relevés.

Produit trois fichiers représentant le même mois de transactions, sous trois
formats différents (pour exercer les trois chemins d'ingestion) :
  - transactions.csv    : CSV standard
  - transactions.xlsx    : Excel avec deux feuilles (transactions + bilan)
  - releve_bancaire.pdf  : PDF au format tabulaire attendu par l'extracteur regex

Quelques anomalies volontaires sont injectées (montant aberrant, heure nocturne,
virement vers IBAN externe) pour que la détection d'anomalies ait matière à
s'exercer.
"""

from __future__ import annotations

import os
import random
from datetime import datetime, timedelta

import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas

random.seed(42)

DOSSIER_SORTIE = os.path.join(os.path.dirname(__file__), "data", "sample")

COMMERCANTS = [
    ("CARREFOUR MARKET", "courses"),
    ("MONOPRIX", "courses"),
    ("SNCF CONNECT", "transport"),
    ("UBER", "transport"),
    ("NETFLIX.COM", "abonnements"),
    ("SPOTIFY", "abonnements"),
    ("PHARMACIE CENTRALE", "sante"),
    ("RESTAURANT LE BISTROT", "restaurant"),
    ("AMAZON.FR", "shopping"),
    ("FNAC", "shopping"),
    ("TOTAL ENERGIES", "essence"),
    ("EDF", "energie"),
    ("FREE MOBILE", "telecom"),
    ("DECATHLON", "sport"),
]


def generer_transactions(mois: int = 6, annee: int = 2026) -> pd.DataFrame:
    """Génère un mois de transactions plausibles avec quelques anomalies."""
    lignes: list[dict] = []
    date_debut = datetime(annee, mois, 1)
    nb_jours = 30

    # --- Salaire (crédit régulier en début de mois) ---
    lignes.append(
        {
            "date": date_debut.strftime("%Y-%m-%d"),
            "heure": "08:00",
            "libelle": "VIREMENT SALAIRE - EMPLOYEUR SA",
            "categorie": "salaire",
            "montant": 2850.00,
        }
    )

    # --- Dépenses courantes réparties sur le mois ---
    for jour in range(1, nb_jours + 1):
        date = date_debut + timedelta(days=jour - 1)
        if random.random() < 0.6:  # ~60% de chance d'une dépense ce jour-là
            commercant, categorie = random.choice(COMMERCANTS)
            montant = -round(random.uniform(8, 120), 2)
            heure = f"{random.randint(8, 21):02d}:{random.randint(0, 59):02d}"
            lignes.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "heure": heure,
                    "libelle": commercant,
                    "categorie": categorie,
                    "montant": montant,
                }
            )

    # --- Loyer (débit fixe et récurrent) ---
    lignes.append(
        {
            "date": date_debut.replace(day=5).strftime("%Y-%m-%d"),
            "heure": "09:00",
            "libelle": "PRLV LOYER - AGENCE IMMOBILIERE",
            "categorie": "logement",
            "montant": -750.00,
        }
    )

    # --- Anomalies volontaires ---
    # 1) Montant aberrant (très supérieur à la moyenne des dépenses)
    lignes.append(
        {
            "date": date_debut.replace(day=12).strftime("%Y-%m-%d"),
            "heure": "15:42",
            "libelle": "ELECTROMENAGER PREMIUM SARL",
            "categorie": "shopping",
            "montant": -2400.00,
        }
    )
    # 2) Opération nocturne suspecte
    lignes.append(
        {
            "date": date_debut.replace(day=18).strftime("%Y-%m-%d"),
            "heure": "03:17",
            "libelle": "RETRAIT DAB - GARE CENTRALE",
            "categorie": "retrait",
            "montant": -300.00,
        }
    )
    # 3) Virement vers IBAN externe inconnu
    lignes.append(
        {
            "date": date_debut.replace(day=22).strftime("%Y-%m-%d"),
            "heure": "23:05",
            "libelle": "VIREMENT SEPA - BENEFICIAIRE INCONNU",
            "categorie": "virement",
            "montant": -890.00,
            "iban": "DE89370400440532013000",
        }
    )
    # 4) Montant aberrant + nocturne combinés
    lignes.append(
        {
            "date": date_debut.replace(day=27).strftime("%Y-%m-%d"),
            "heure": "02:48",
            "libelle": "CASINO EN LIGNE BETLUCK",
            "categorie": "loisirs",
            "montant": -1150.00,
        }
    )

    df = pd.DataFrame(lignes)
    if "iban" not in df.columns:
        df["iban"] = None
    df = df.sort_values("date").reset_index(drop=True)
    return df[["date", "heure", "libelle", "categorie", "montant", "iban"]]


def ecrire_csv(df: pd.DataFrame, chemin: str) -> None:
    df.to_csv(chemin, index=False)


def ecrire_excel(df: pd.DataFrame, chemin: str) -> None:
    """Écrit un Excel à deux feuilles : transactions détaillées + résumé mensuel."""
    total_credits = df[df["montant"] > 0]["montant"].sum()
    total_debits = df[df["montant"] < 0]["montant"].sum()
    bilan = pd.DataFrame(
        {
            "poste": ["Total crédits", "Total débits", "Solde net"],
            "montant": [total_credits, total_debits, total_credits + total_debits],
        }
    )
    with pd.ExcelWriter(chemin, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="transactions", index=False)
        bilan.to_excel(writer, sheet_name="bilan", index=False)


def ecrire_pdf(df: pd.DataFrame, chemin: str) -> None:
    """
    Écrit un relevé PDF au format tabulaire attendu par le regex d'extraction
    (src/ingestion.py::_MOTIF_LIGNE_PDF) :
        AAAA-MM-JJ | HH:MM | LIBELLE | categorie | -montant
    """
    c = canvas.Canvas(chemin, pagesize=A4)
    largeur, hauteur = A4
    marge = 2 * cm
    y = hauteur - marge

    c.setFont("Helvetica-Bold", 14)
    c.drawString(marge, y, "Relevé de compte — BankInsight Démo")
    y -= 1 * cm
    c.setFont("Helvetica", 9)
    c.drawString(marge, y, f"Période : {df['date'].min()} au {df['date'].max()}")
    y -= 1.2 * cm

    c.setFont("Courier", 8)
    for _, ligne in df.iterrows():
        heure = ligne["heure"] if pd.notna(ligne["heure"]) else "00:00"
        categorie = ligne["categorie"] if pd.notna(ligne["categorie"]) else "autre"
        texte = (
            f"{ligne['date']} | {heure} | {ligne['libelle']} | "
            f"{categorie} | {ligne['montant']:.2f}"
        )
        c.drawString(marge, y, texte)
        y -= 0.5 * cm
        if y < marge:
            c.showPage()
            c.setFont("Courier", 8)
            y = hauteur - marge

    c.save()


def main() -> None:
    os.makedirs(DOSSIER_SORTIE, exist_ok=True)
    df = generer_transactions()

    chemin_csv = os.path.join(DOSSIER_SORTIE, "transactions.csv")
    chemin_xlsx = os.path.join(DOSSIER_SORTIE, "transactions.xlsx")
    chemin_pdf = os.path.join(DOSSIER_SORTIE, "releve_bancaire.pdf")

    ecrire_csv(df, chemin_csv)
    ecrire_excel(df, chemin_xlsx)
    ecrire_pdf(df, chemin_pdf)

    print(f"✅ {len(df)} transactions générées dans {DOSSIER_SORTIE}")
    print(f"   - {os.path.basename(chemin_csv)}")
    print(f"   - {os.path.basename(chemin_xlsx)}")
    print(f"   - {os.path.basename(chemin_pdf)}")
    print(f"   Anomalies injectées : 4 (montant aberrant x2, nocturne x2, IBAN externe x1)")


if __name__ == "__main__":
    main()
