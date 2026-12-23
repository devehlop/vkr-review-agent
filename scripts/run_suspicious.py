"""Отзывы с признаками, требующими проверки человеком: копии текстов и проверка по базе примеров.

Это не определение накрутки: размеченных примеров нет, точность не измерялась.
Нужен файл с отзывами. Эмбеддинги считаются локально (--embedder local, по умолчанию)
или в GigaChat; решение по отзывам принимает GigaChat (один запрос на пакет отзывов).
Пример:
    python scripts/run_suspicious.py data/synthetic_reviews.csv --product "Куртка" \
        --category "женская одежда"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from review_agent.ingest.loader import загрузить  # noqa: E402
from review_agent.llm.embeddings import GigaChatEmbedder, LocalEmbedder  # noqa: E402
from review_agent.llm.gateway import LLMGateway  # noqa: E402
from review_agent.llm.gigachat import GigaChatClient  # noqa: E402
from review_agent.pipeline.suspicious import проверить_отзывы  # noqa: E402
from review_agent.preprocess.cleaner import предобработать  # noqa: E402


def main(аргументы: list[str] | None = None, клиент=None, эмбеддер=None) -> int:
    р = argparse.ArgumentParser(description="Найти отзывы, которые стоит проверить человеку")
    р.add_argument("файл", help="CSV или XLSX с отзывами")
    р.add_argument("--product", required=True)
    р.add_argument("--category", default="женская одежда")
    р.add_argument("--out", default="data/suspicious.json")
    р.add_argument("--batch", type=int, default=8, help="отзывов в одном запросе")
    р.add_argument("--model", default="GigaChat-2-Pro")
    р.add_argument("--embedder", choices=("local", "gigachat"), default="local",
                   help="local: модель на вашем компьютере (бесплатно); gigachat: нужен платный пакет")
    р.add_argument("--embeddings-model", default=None,
                   help="название модели эмбеддингов (по умолчанию: e5-small для local, Embeddings для gigachat)")
    р.add_argument("--db", default=".cache/llm.sqlite")
    а = р.parse_args(аргументы)

    if not Path(а.файл).is_file():
        print(f"Файл не найден: {а.файл}", file=sys.stderr)
        return 2
    if а.batch < 1:
        print("--batch должен быть не меньше 1", file=sys.stderr)
        return 2

    предобработка = предобработать(загрузить(а.файл, product=а.product))

    Path(а.db).parent.mkdir(parents=True, exist_ok=True)
    gc = клиент or GigaChatClient(model=а.model)
    шлюз = LLMGateway(gc, db_path=а.db)
    if эмбеддер is None:
        эмбеддер = (GigaChatEmbedder(gc, а.embeddings_model or "Embeddings") if а.embedder == "gigachat"
                    else LocalEmbedder(а.embeddings_model) if а.embeddings_model else LocalEmbedder())
    итог = проверить_отзывы(шлюз, эмбеддер, предобработка.reviews, категория=а.category,
                            копии=предобработка.suspicious_ids, размер_пакета=а.batch)

    Path(а.out).parent.mkdir(parents=True, exist_ok=True)
    Path(а.out).write_text(json.dumps(итог.в_словарь(), ensure_ascii=False, indent=1), encoding="utf-8")
    print("Проверка:", итог.stats, "\n")
    print("Признаки, требующие проверки человеком (отзывы из анализа не удаляются):")
    for п in итог.suspicious:
        print(f"- отзыв {п.review_id} [{', '.join(п.sources)}]: {'; '.join(п.reasons)}")
    if итог.unchecked:
        print("\nНе проверены моделью:", ", ".join(итог.unchecked))
    for шаг, ошибка in шлюз.ошибки():
        print(f"  ошибка [{шаг}]: {ошибка}")
    s = шлюз.stats()
    print(f"\nСохранено в {а.out}. Вызовов: {s['calls']} (из кэша {s['cache_hits']}, "
          f"ошибок {s['errors']}), токенов: {s['tokens_in']} + {s['tokens_out']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
