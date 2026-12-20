"""Выборка отзывов RuReviews на один вид товара для прогона конвейера.

Зачем: в RuReviews нет названия товара, артикула, оценки и даты, только текст
отзыва и класс тональности. Поэтому весь набор (около 85 тысяч отзывов на разную
одежду) нельзя подать в конвейер как «отзывы на один товар». Скрипт отбирает
отзывы, в которых назван нужный вид товара (например, «куртка»), и сохраняет
их в формате входа конвейера (как data/synthetic_reviews.csv).

Как отбирается выборка:
1. Тот же файл, очистка, удаление персональных данных и дублей, что в
   scripts/prepare_rureviews.py: номера отзывов (rr00123) совпадают с номерами
   в выборках для разметки.
2. Отзыв подходит, если в нём есть слово, начинающееся на одну из основ вида
   товара (у «куртки»: «куртк», «ветровк»). Поиск по началу слова, без учёта
   регистра, «ё» считается за «е».
3. По умолчанию выбрасываются отзывы, где назван и другой вид товара из
   словаря ниже («куртка и шапка», «вместо куртки прислали пальто»): неясно,
   к какой вещи относятся претензии. Флаг --keep-mixed оставляет их.
4. Выбрасываются отзывы, попавшие в выборки для разметки (data/annotation/),
   чтобы демонстрационный прогон и оценка качества не пересекались.
5. Из подходящих берётся случайная выборка нужного размера (seed 2026),
   классы тональности не выравниваются.

Запуск из корня репозитория:
    python scripts/sample_rureviews.py --product куртка
    python scripts/sample_rureviews.py --product платье --size 300 --out data/rureviews_dress.csv
    python scripts/sample_rureviews.py --list        # какие виды товара есть и сколько отзывов
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from collections import Counter
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import prepare_rureviews as rr  # noqa: E402

ROOT = rr.ROOT
ANNOTATION_DIR = ROOT / "data" / "annotation"
DEFAULT_OUT = ROOT / "data" / "rureviews_sample.csv"
DEFAULT_SIZE = 200
SEED = 2026

# Вид товара → основы слов (начало слова, нижний регистр, «е» вместо «ё»).
# Основа — фрагмент регулярного выражения, поэтому можно исключить окончания.
# Основы выбраны так, чтобы не цеплять частые слова другого смысла:
# например, нет основы «рем» (ремень / ремонт) и «час» (часы / часто).
PRODUCT_STEMS: dict[str, tuple[str, ...]] = {
    # пуховик и ветровка — тоже куртки: «куртка-пуховик» не считается двумя товарами
    "куртка": ("куртк", "курточ", "ветровк", "бомбер", "пуховик"),
    "пальто": ("пальто",),
    "платье": ("плать",),
    "кофта": ("кофт",),
    "свитер": ("свитер",),
    "толстовка": ("толстовк", "худи", "свитшот"),
    "кардиган": ("кардиган",),
    "блузка": ("блуз",),
    "рубашка": ("рубашк",),
    "футболка": ("футболк",),
    "юбка": ("юбк",),
    "брюки": ("брюк",),
    "джинсы": (r"джинс(?!ов)",),        # без «джинсовая куртка»
    "леггинсы": ("леггинс", "легинс", "лосин"),
    "костюм": ("костюм",),
    "комбинезон": ("комбинезон",),
    "пижама": ("пижам",),
    "халат": ("халат",),
    "жилет": ("жилет",),
    "шапка": ("шапк",),
    "шарф": ("шарф",),
    "носки": ("носк", "носоч"),
    "колготки": ("колготк",),
    "трусы": ("трус",),
    "бюстгальтер": ("бюстгальтер", "лифчик"),
    "купальник": ("купальник",),
}


def normalize(text: str) -> str:
    return text.lower().replace("ё", "е")


def compile_patterns(stems: dict[str, tuple[str, ...]]) -> dict[str, re.Pattern]:
    """Для каждого вида товара одно выражение: слово начинается на одну из основ."""
    return {name: re.compile(r"(?<![^\W\d_])(?:" + "|".join(s) + ")")
            for name, s in stems.items()}


PATTERNS = compile_patterns(PRODUCT_STEMS)


def mentioned_products(text: str, patterns: dict[str, re.Pattern] = PATTERNS) -> set[str]:
    """Какие виды товара названы в отзыве."""
    t = normalize(text)
    return {name for name, p in patterns.items() if p.search(t)}


def annotation_ids(folder: Path = ANNOTATION_DIR) -> set[str]:
    """Номера отзывов из выборок для разметки (fewshot, mini, test)."""
    ids: set[str] = set()
    for path in sorted(folder.glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as f:
            ids.update(row["review_id"] for row in csv.DictReader(f) if row.get("review_id"))
    return ids


def select(reviews: list[dict], product: str, *, size: int = DEFAULT_SIZE, keep_mixed: bool = False,
           exclude_ids: set[str] = frozenset(), seed: int = SEED) -> tuple[list[dict], dict[str, int]]:
    """Отбирает отзывы на один вид товара. Возвращает выборку и счётчики для отчёта."""
    if product not in PATTERNS:
        raise ValueError(f"Неизвестный вид товара «{product}». Есть: {', '.join(PRODUCT_STEMS)}")
    stats = {"всего после очистки": len(reviews), "назван товар": 0, "назван и другой товар": 0,
             "в выборках для разметки": 0}
    matched: list[dict] = []
    for r in reviews:
        found = mentioned_products(r["text"])
        if product not in found:
            continue
        stats["назван товар"] += 1
        if len(found) > 1:
            stats["назван и другой товар"] += 1
            if not keep_mixed:
                continue
        if r["review_id"] in exclude_ids:
            stats["в выборках для разметки"] += 1
            continue
        matched.append(r)
    stats["подходит"] = len(matched)
    rng = random.Random(seed)
    chosen = rng.sample(matched, min(size, len(matched)))
    chosen.sort(key=lambda r: r["review_id"])
    stats["в выборке"] = len(chosen)
    for label, n in sorted(Counter(r["label"] for r in chosen).items()):
        stats[f"  из них {label}"] = n
    return chosen, stats


def save_csv(rows: list[dict], path: Path) -> None:
    """Сохраняет в формате входа конвейера.

    Колонки «id» и «Отзыв» загрузчик узнаёт сам. «Тональность» — класс из
    RuReviews (получен из оценки покупателя); загрузчик её не читает, она нужна,
    чтобы сверить результат агента. Оценки и даты в RuReviews нет, поэтому
    таких колонок нет, а не заполнены выдуманными значениями.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "Отзыв", "Тональность"])
        for r in rows:
            w.writerow([r["review_id"], r["text"], r["label"]])


def count_products(reviews: list[dict]) -> list[tuple[str, int, int]]:
    """Сколько отзывов называет каждый вид товара: всего и без других видов."""
    total, only = Counter(), Counter()
    for r in reviews:
        found = mentioned_products(r["text"])
        total.update(found)
        if len(found) == 1:
            only.update(found)
    return sorted(((p, total[p], only[p]) for p in PRODUCT_STEMS), key=lambda x: -x[1])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--product", help=f"вид товара: {', '.join(PRODUCT_STEMS)}")
    p.add_argument("--size", type=int, default=DEFAULT_SIZE, help="сколько отзывов взять")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="куда сохранить CSV")
    p.add_argument("--keep-mixed", action="store_true", help="оставить отзывы, где назван и другой товар")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--list", action="store_true", help="показать виды товара и число отзывов")
    p.add_argument("--raw", type=Path, default=rr.RAW_DIR / rr.FILE, help="файл RuReviews")
    a = p.parse_args(argv)
    if not a.list and not a.product:
        p.error("укажите --product или --list")
    product = normalize(a.product or "").strip()
    if not a.list and product not in PRODUCT_STEMS:
        print(f"Неизвестный вид товара «{a.product}». Есть: {', '.join(PRODUCT_STEMS)}", file=sys.stderr)
        return 2

    if a.raw == rr.RAW_DIR / rr.FILE:
        rr.download(a.raw)
    reviews, clean_stats = rr.load_reviews(a.raw)
    print("Очистка:", ", ".join(f"{k} {v}" for k, v in clean_stats.items()))

    if a.list:
        print(f"\n{'вид товара':<14}{'назван':>8}{'только он':>11}")
        for name, total, only in count_products(reviews):
            print(f"{name:<14}{total:>8}{only:>11}")
        return 0

    rows, stats = select(reviews, product, size=a.size, keep_mixed=a.keep_mixed,
                         exclude_ids=annotation_ids(), seed=a.seed)
    for k, v in stats.items():
        print(f"{k}: {v}")
    if not rows:
        print("Подходящих отзывов нет.", file=sys.stderr)
        return 1
    if len(rows) < a.size:
        print(f"Подходящих отзывов меньше, чем просили: {len(rows)} из {a.size}.")
    save_csv(rows, a.out)
    print(f"\nСохранено {len(rows)} отзывов в {a.out}")
    print(f"Название товара для конвейера: «{product.capitalize()}»")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
