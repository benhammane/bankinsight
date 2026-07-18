# 🏦 BankInsight

Assistant conversationnel RAG pour relevés bancaires et documents comptables.
Déposez vos PDF/CSV/Excel, posez des questions en langage naturel avec sources
citées, et laissez la détection d'anomalies repérer les transactions suspectes.

**Mode démo 100 % gratuit** — aucune clé API, aucun coût d'inférence : les
réponses (chat + explications d'anomalies) sont générées par des templates
déterministes à partir des transactions et de la recherche sémantique locale,
sans jamais appeler de LLM externe. Idéal pour un lien de démo public sans
risque de facturation.

## ✨ Fonctionnalités

- **Ingestion multi-format** — PDF (relevés), CSV et Excel (exports comptables)
- **Chat en streaming** — questions/réponses par templates avec citation des sources exactes (fichier + page/extrait)
- **Détection d'anomalies** — analyse statistique (z-score, horaires nocturnes, IBAN externes) + explications en langage naturel générées par templates
- **100 % local et gratuit** — `sentence-transformers` + ChromaDB tournent sur CPU ; aucune clé API, aucun appel réseau facturé, nulle part dans l'application

## 🧱 Stack technique

| Composant | Choix |
|---|---|
| Interface | Streamlit |
| Retrieval | LangChain (Document, text splitters) |
| Base vectorielle | ChromaDB (persistée sur disque) |
| Embeddings | `all-MiniLM-L6-v2` (local, gratuit) |
| Génération de réponses | Templates déterministes (`src/demo_assistant.py`) — aucun LLM |
| Visualisation | Plotly |

## 🚀 Démarrage local

```bash
# 1. Cloner et se placer dans le dossier
cd BankInsight

# 2. Créer et activer l'environnement virtuel (Python 3.11)
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. (Optionnel) Générer des données bancaires fictives pour tester
python generate_sample_data.py

# 5. Lancer l'application
streamlit run app.py
```

Aucune configuration requise — pas de fichier `.env`, pas de clé API.
L'application est accessible sur `http://localhost:8501`.

### Tester avec les données d'exemple

`generate_sample_data.py` génère un mois de transactions fictives dans
`data/sample/` sous trois formats (`transactions.csv`, `transactions.xlsx`,
`releve_bancaire.pdf`), avec 4 anomalies volontairement injectées (montant
aberrant, opération nocturne, virement vers IBAN externe) pour démontrer la
détection.

## 🧪 Tests

```bash
pytest
```

## ☁️ Déploiement (Streamlit Community Cloud)

BankInsight est une application Streamlit avec état local (ChromaDB persisté
sur disque) : elle se déploie sur **Streamlit Community Cloud** (gratuit), pas
sur des plateformes serverless comme Vercel/Netlify qui n'offrent pas de
process Python long-running ni de disque persistant.

1. Pousser le repo sur GitHub
2. Sur [share.streamlit.io](https://share.streamlit.io), créer une nouvelle app pointant vers `app.py`
3. Dans **Advanced settings**, sélectionner **Python 3.11** (important — un runtime plus récent peut casser l'installation des dépendances)
4. Aucun secret à renseigner (mode démo sans clé API)
5. Déployer — l'URL générée (`*.streamlit.app`) peut ensuite être référencée comme lien de projet depuis un portfolio (ex. carte projet sur un site Next.js/Vercel)

## 📁 Structure du projet

```
BankInsight/
├── app.py                      # Point d'entrée Streamlit (3 pages)
├── generate_sample_data.py     # Génération de données bancaires fictives
├── src/
│   ├── ingestion.py             # Chargement PDF/CSV/Excel + chunking
│   ├── embeddings.py            # Embeddings locaux + ChromaDB
│   ├── rag_chain.py             # Chaîne RAG (retrieval + génération par templates)
│   ├── demo_assistant.py        # Réponses par templates déterministes (sans LLM)
│   └── anomaly_detection.py     # Détection statistique + explications par templates
├── tests/
│   └── test_ingestion.py
├── data/sample/                 # Données d'exemple générées
└── requirements.txt
```

## 🔐 Confidentialité

Les fichiers uploadés sont traités en mémoire/temporaire puis vectorisés dans
ChromaDB en local (ou sur l'instance de déploiement). Aucune donnée n'est
envoyée à un tiers : ni pour l'indexation (embeddings locaux), ni pour les
réponses (générées par templates, sans appel API externe).
