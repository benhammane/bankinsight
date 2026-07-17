"""
Module d'abstraction du client LLM.

Rôle : fournir une interface unique pour interroger le LLM, quel que soit le
fournisseur choisi via la variable d'environnement `LLM_PROVIDER` :
  - "anthropic" (défaut) -> Claude `claude-sonnet-4-5`
  - "openai"             -> GPT-4o-mini (fallback)

Cette abstraction évite de coupler le reste du code (RAG, anomalies) à un SDK
particulier : on ne manipule qu'un objet `BaseChatModel` de LangChain.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel

# Charge les variables du fichier .env dès l'import du module.
load_dotenv()

# --- Valeurs par défaut (surchargées par le .env) ---
FOURNISSEUR_DEFAUT: str = "anthropic"
MODELE_ANTHROPIC_DEFAUT: str = "claude-sonnet-4-5"
MODELE_OPENAI_DEFAUT: str = "gpt-4o-mini"


class ConfigurationLLMError(RuntimeError):
    """Erreur levée quand la configuration LLM est incomplète (clé API manquante)."""


def _fournisseur_actif() -> str:
    """Retourne le fournisseur LLM configuré, normalisé en minuscules."""
    return os.getenv("LLM_PROVIDER", FOURNISSEUR_DEFAUT).strip().lower()


def obtenir_modele_chat(temperature: float = 0.0, streaming: bool = True) -> BaseChatModel:
    """
    Construit et retourne le modèle de chat LangChain selon `LLM_PROVIDER`.

    Args:
        temperature : créativité du modèle. 0 = réponses factuelles et
                      déterministes (idéal pour du RAG sur des chiffres).
        streaming   : active la génération token par token (chat en temps réel).

    Raises:
        ConfigurationLLMError : si la clé API du fournisseur choisi est absente.
    """
    fournisseur = _fournisseur_actif()

    if fournisseur == "anthropic":
        cle = os.getenv("ANTHROPIC_API_KEY")
        if not cle:
            raise ConfigurationLLMError(
                "ANTHROPIC_API_KEY manquante. Renseignez-la dans le fichier .env."
            )
        # Import local : on ne charge le SDK que si ce fournisseur est utilisé.
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=os.getenv("ANTHROPIC_MODEL", MODELE_ANTHROPIC_DEFAUT),
            temperature=temperature,
            streaming=streaming,
            api_key=cle,
            max_tokens=1024,
        )

    if fournisseur == "openai":
        cle = os.getenv("OPENAI_API_KEY")
        if not cle:
            raise ConfigurationLLMError(
                "OPENAI_API_KEY manquante. Renseignez-la dans le fichier .env."
            )
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", MODELE_OPENAI_DEFAUT),
            temperature=temperature,
            streaming=streaming,
            api_key=cle,
        )

    raise ConfigurationLLMError(
        f"Fournisseur LLM inconnu : '{fournisseur}'. "
        "Valeurs acceptées : 'anthropic' ou 'openai'."
    )


def decrire_configuration() -> str:
    """
    Retourne une chaîne lisible décrivant la configuration active.
    Utile pour l'afficher dans la barre latérale de l'application.
    """
    fournisseur = _fournisseur_actif()
    if fournisseur == "anthropic":
        modele = os.getenv("ANTHROPIC_MODEL", MODELE_ANTHROPIC_DEFAUT)
    elif fournisseur == "openai":
        modele = os.getenv("OPENAI_MODEL", MODELE_OPENAI_DEFAUT)
    else:
        modele = "inconnu"
    return f"{fournisseur} · {modele}"
