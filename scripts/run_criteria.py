"""Таблица критериев вида товара: свои критерии для куртки, обуви, платья.

Конвейер: загрузка CSV/XLSX → предобработка → таблица критериев (GigaChat) → data/criteria/.
Если таблица для вида товара уже есть, она переиспользуется без запроса к модели;
пересоставить можно ключом --rebuild. --taxonomy-out сохраняет таблицу в виде справочника
для run_extract.py и следующих шагов.

Пример:
    export GIGACHAT_CREDENTIALS=...   # ключ авторизации, не вставлять в команду
    export GIGACHAT_CA_BUNDLE=~/Downloads/russian_ca_bundle.pem
    python scripts/run_criteria.py data/reviews.csv --product "Куртка" --kind "куртка" \
        --category "женская одежда" --taxonomy-out data/taxonomy_jacket.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from review_agent.ingest.loader import загрузить  # noqa: E402
from review_agent.llm.gateway import LLMGateway, LLMGatewayError  # noqa: E402
from review_agent.llm.gigachat import GigaChatClient  # noqa: E402
from review_agent.pipeline.criteria import ПАПКА_КРИТЕРИЕВ, ТаблицаКритериев, получить_таблицу  # noqa: E402


def main(аргументы: list[str] | None = None, клиент=None) -> int:
    р = argparse.ArgumentParser(description="Составить таблицу критериев вида товара")
    р.add_argument("файл", help="CSV или XLSX с отзывами (без персональных данных)")
    р.add_argument("--product", required=True, help="название товара")
    р.add_argument("--kind", required=True, help="вид товара, например «куртка»")
    р.add_argument("--category", default="", help="категория, например «женская одежда»")
    р.add_argument("--dir", default=str(ПАПКА_КРИТЕРИЕВ), help="папка с таблицами критериев")
    р.add_argument("--rebuild", action="store_true", help="составить заново, даже если таблица есть")
    р.add_argument("--taxonomy-out", help="сохранить ещё и как справочник для следующих шагов")
    р.add_argument("--sample", type=int, default=150, help="размер выборки отзывов для модели")
    р.add_argument("--seed", type=int, default=42)
    р.add_argument("--model", default="GigaChat-2-Pro")
    р.add_argument("--db", default=".cache/llm.sqlite", help="кэш и журнал вызовов модели")
    а = р.parse_args(аргументы)

    if not Path(а.файл).is_file():
        print(f"Файл не найден: {а.файл}. Укажите путь к вашей выгрузке отзывов (CSV или XLSX).",
              file=sys.stderr)
        return 2

    отзывы = загрузить(а.файл, product=а.product)
    Path(а.db).parent.mkdir(parents=True, exist_ok=True)
    шлюз = None
    try:
        таблица = None if а.rebuild else ТаблицаКритериев.загрузить(а.kind, а.dir)
        новая = таблица is None          # за готовой таблицей к модели не ходим, ключ не нужен
        if новая:
            шлюз = LLMGateway(клиент or GigaChatClient(model=а.model), db_path=а.db)
            таблица, _ = получить_таблицу(
                шлюз, отзывы, вид=а.kind, категория=а.category, пересоставить=True,
                папка=а.dir, размер_выборки=а.sample, seed=а.seed)
    except (LLMGatewayError, RuntimeError, ValueError) as ошибка:
        print(f"Таблица критериев не составлена: {ошибка}", file=sys.stderr)
        return 1

    print(f"\nТаблица «{таблица.kind}»: {len(таблица.criteria)} критериев, "
          + ("составлена заново." if новая else "взята готовая (пересоставить: --rebuild)."))
    if таблица.source:
        print(f"Кто составил: {таблица.source}.")
    for к in таблица.criteria:
        print(f"  • {к.name} [{к.group}; {к.origin}]: {к.description}")
    for предупреждение in таблица.предупреждения():
        print(f"  Внимание: {предупреждение}")
    if таблица.unconfirmed:
        print(f"  Не подтверждено цитатой и помечено «типично»: {таблица.unconfirmed}")
    if а.taxonomy_out:
        Path(а.taxonomy_out).parent.mkdir(parents=True, exist_ok=True)
        таблица.в_справочник(а.category).сохранить(а.taxonomy_out)
        print(f"Справочник сохранён в {а.taxonomy_out}")
    if шлюз is None:
        return 0
    s = шлюз.stats()
    print(f"\nВызовов: {s['calls']} (из кэша {s['cache_hits']}, ошибок {s['errors']}), "
          f"токенов: {s['tokens_in']} + {s['tokens_out']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
