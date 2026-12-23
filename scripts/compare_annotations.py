"""Согласованность двух независимых разметок: каппа Коэна и список расхождений.

Пример:
    python scripts/compare_annotations.py data/annotation/mini.xlsx mini_second.xlsx \
        --annotation-complete
Отчёт JSON и Markdown: runs/eval/.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

КОРЕНЬ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(КОРЕНЬ / "src"))

from review_agent.evaluation import annotation  # noqa: E402
from review_agent.evaluation.agreement import в_markdown, сравнить  # noqa: E402

СПРАВОЧНИК = КОРЕНЬ / "eval" / "taxonomy_clothing_v1.json"


def main(аргументы: list[str] | None = None) -> int:
    р = argparse.ArgumentParser(description="Сравнить две разметки одной выборки")
    р.add_argument("первый", help="разметка первого человека (CSV или XLSX)")
    р.add_argument("второй", help="разметка второго человека")
    р.add_argument("--annotation-complete", action="store_true",
                   help="обе разметки закончены: пустые строки означают «нет аспектов»")
    р.add_argument("--out-dir", default=str(КОРЕНЬ / "runs" / "eval"))
    а = р.parse_args(аргументы)

    атрибуты = annotation.загрузить_атрибуты(СПРАВОЧНИК)
    try:
        первая, вторая = (annotation.прочитать(п, атрибуты) for п in (а.первый, а.второй))
        предупреждения = []
        for разметка in (первая, вторая):
            предупреждения += annotation.проверить_полноту(разметка, а.annotation_complete)
        отчёт = сравнить(первая, вторая, [x.code for x in атрибуты])
    except annotation.ОшибкаРазметки as e:
        print(e, file=sys.stderr)
        return 2
    отчёт["warnings"] = предупреждения + отчёт["warnings"]

    сейчас = datetime.now()
    папка = Path(а.out_dir)
    папка.mkdir(parents=True, exist_ok=True)
    основа = папка / f"agreement_{сейчас:%Y%m%d_%H%M%S_%f}"
    основа.with_suffix(".json").write_text(json.dumps(отчёт, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    текст = в_markdown(отчёт, атрибуты)
    основа.with_suffix(".md").write_text(текст, encoding="utf-8")
    print(текст)
    print(f"\nСохранено: {основа}.json и .md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
