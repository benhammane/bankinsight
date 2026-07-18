"""
BankInsight — Package source.

Ce package regroupe la logique métier de l'application :
- ingestion       : chargement et découpage (chunking) des documents PDF/Excel/CSV
- embeddings      : génération des embeddings et gestion de la base vectorielle ChromaDB
- rag_chain       : chaîne RAG (Retrieval Augmented Generation) avec citation des sources
- anomaly_detection : détection statistique d'anomalies + explication par templates
- demo_assistant  : réponses par templates déterministes (mode démo, sans LLM ni coût)
"""

__version__ = "1.0.0"
