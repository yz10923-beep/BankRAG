"""All settings in one place, read from the environment (.env is loaded once)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DEEPSEEK_BASE = "https://api.deepseek.com"


@dataclass(frozen=True)
class Settings:
    raw_dir: Path = ROOT / "data" / "raw"
    index_dir: Path = ROOT / "data" / "index"
    runs_dir: Path = ROOT / "runs"
    questions: Path = ROOT / "eval" / "questions.jsonl"

    deepseek_key: str = os.getenv("DEEPSEEK_API_KEY", "")

    # Local embedding model (sentence-transformers, CPU). bge-zh expects this prefix on
    # queries, not on passages.
    embed_model: str = os.getenv("BANKRAG_EMBED_MODEL", "BAAI/bge-small-zh-v1.5")
    query_instruction: str = os.getenv("BANKRAG_QUERY_INSTRUCTION",
                                       "为这个句子生成表示以用于检索相关文章：")
    chat_model: str = os.getenv("BANKRAG_CHAT_MODEL", "deepseek-chat")
    rerank_model: str = os.getenv("BANKRAG_RERANK_MODEL", "deepseek-chat")
    judge_model: str = os.getenv("BANKRAG_JUDGE_MODEL", "deepseek-chat")


SETTINGS = Settings()
