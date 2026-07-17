# 🏦 BankInsight

Assistant conversationnel RAG pour relevés bancaires et documents comptables.
Déposez vos PDF/CSV/Excel, posez des questions en langage naturel avec sources
citées, et laissez la détection d'anomalies repérer les transactions suspectes.

## ✨ Fonctionnalités

- **Ingestion multi-format** — PDF (relevés), CSV et Excel (exports comptables)
- **Chat RAG en streaming** — questions/réponses avec citation des sources exactes (fichier + page/extrait)
- **Détection d'anomalies** — analyse statistique (z-score, horaires nocturnes, IBAN externes) + explications en langage naturel par le LLM
- **100 % local pour les embeddings** — `sentence-transformers` + ChromaDB tournent sur CPU, aucune clé API requise pour l'indexation
- **LLM interchangeable** — Claude (Anthropic) par défaut, bascule possible vers OpenAI via `.env`

## 🧱 Stack technique

| Composant | Choix |
|---|---|
| Interface | Streamlit |
| Orchestration RAG | LangChain |
| Base vectorielle | ChromaDB (persistée sur disque) |
| Embeddings | `all-MiniLM-L6-v2` (local, gratuit) |
| LLM | Claude `claude-sonnet-4-5` (ou GPT-4o-mini en fallback) |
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

# 4. Configurer les clés API
cp .env.example .env
# renseigner ANTHROPIC_API_KEY (ou OPENAI_API_KEY) dans .env

# 5. (Optionnel) Générer des données bancaires fictives pour tester
python generate_sample_data.py

# 6. Lancer l'application
streamlit run app.py
```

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
3. Dans **Settings → Secrets**, renseigner les variables du `.env` (`LLM_PROVIDER`, `ANTHROPIC_API_KEY`, …)
4. Déployer — l'URL générée (`*.streamlit.app`) peut ensuite être référencée comme lien de projet depuis un portfolio (ex. carte projet sur un site Next.js/Vercel)

## 📁 Structure du projet

```
BankInsight/
├── app.py                      # Point d'entrée Streamlit (3 pages)
├── generate_sample_data.py     # Génération de données bancaires fictives
├── src/
│   ├── ingestion.py             # Chargement PDF/CSV/Excel + chunking
│   ├── embeddings.py            # Embeddings locaux + ChromaDB
│   ├── rag_chain.py             # Chaîne RAG (retrieval + génération streaming)
│   ├── anomaly_detection.py     # Détection statistique + explications LLM
│   └── llm_client.py            # Abstraction fournisseur LLM (Anthropic/OpenAI)
├── tests/
│   └── test_ingestion.py
├── data/sample/                 # Données d'exemple générées
└── requirements.txt
```

## 🔐 Confidentialité

Les fichiers uploadés sont traités en mémoire/temporaire puis vectorisés dans
ChromaDB en local (ou sur l'instance de déploiement) — aucune donnée n'est
envoyée à un tiers, à l'exception du texte transmis au LLM pour générer les
réponses (Anthropic ou OpenAI, selon la configuration).
