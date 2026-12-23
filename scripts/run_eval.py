"""Оценка извлечения аспектов и тональности на ручной разметке (ПН-3…ПН-5).

Примеры:
    python scripts/run_eval.py --sample test --method llm
    python scripts/run_eval.py --sample mini --method dict --annotation-complete
Отчёт JSON и Markdown: runs/eval/. Для --method llm нужны GIGACHAT_CREDENTIALS и
GIGACHAT_CA_BUNDLE. Коды возврата: 0 — отчёт сделан (выполнены пороги или нет — в отчёте),
2 — разметки нет, она неполная или с ошибками, 3 — модель не ответила.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

КОРЕНЬ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(КОРЕНЬ / "src"))

from review_agent.evaluation import annotation, baseline, report  # noqa: E402
from review_agent.evaluation.predict import предсказать_моделью  # noqa: E402
from review_agent.llm.gateway import LLMGateway  # noqa: E402
from review_agent.llm.gigachat import GigaChatClient, GigaChatError  # noqa: E402
from review_agent.pipeline.extract import ВЕРСИЯ_ПРОМПТА  # noqa: E402

СПРАВОЧНИК = КОРЕНЬ / "eval" / "taxonomy_clothing_v1.json"


def main(аргументы: list[str] | None = None, клиент=None) -> int:
    р = argparse.ArgumentParser(description="Оценить качество на ручной разметке")
    р.add_argument("--sample", required=True, choices=("test", "mini", "fewshot"))
    р.add_argument("--method", default="llm", choices=("llm", "dict"),
                   help="llm — модель (словарь считается рядом для ПН-5); dict — только словарь")
    р.add_argument("--file", help="конкретный файл разметки вместо data/annotation/<выборка>")
    р.add_argument("--annotation-complete", action="store_true",
                   help="разметка закончена: пустые строки означают «нет аспектов»")
    р.add_argument("--data-dir", default=str(КОРЕНЬ / "data" / "annotation"))
    р.add_argument("--out-dir", default=str(КОРЕНЬ / "runs" / "eval"))
    р.add_argument("--batch", type=int, default=15, help="предложений в одном запросе")
    р.add_argument("--bootstrap", type=int, default=1000, help="повторов бутстрепа")
    р.add_argument("--seed", type=int, default=2026)
    р.add_argument("--model", default="GigaChat-2-Pro")
    р.add_argument("--structured", action="store_true", help="строгий JSON-режим GigaChat")
    р.add_argument("--db", default=str(КОРЕНЬ / ".cache" / "llm.sqlite"))
    а = р.parse_args(аргументы)

    атрибуты = annotation.загрузить_атрибуты(СПРАВОЧНИК)
    коды = [x.code for x in атрибуты]
    try:
        разметка = (annotation.прочитать(а.file, атрибуты) if а.file
                    else annotation.найти_выборку(а.data_dir, а.sample, атрибуты))
        предупреждения = annotation.проверить_полноту(разметка, а.annotation_complete)
    except annotation.ОшибкаРазметки as e:
        print(e, file=sys.stderr)
        return 2
    чужие = [с.id for с in разметка.строки if not с.id.startswith(f"{а.sample}-")]
    if чужие:
        print(f"{разметка.путь.name}: это не выборка {а.sample} (например, id «{чужие[0]}»)",
              file=sys.stderr)
        return 2

    эталон = разметка.отметки()
    предложения = {с.id: с.sentence for с in разметка.строки}
    общее = {"повторов": а.bootstrap, "seed": а.seed}
    словарь = report.посчитать(эталон, baseline.предсказать_словарём(предложения, коды), коды,
                               тональность=False, **общее)
    результаты, система, статистика, extra = {"dict": словарь}, None, None, {}

    if а.method == "llm":
        try:
            клиент = клиент or GigaChatClient(model=а.model, structured_output=а.structured)
        except GigaChatError as e:
            print(e, file=sys.stderr)
            return 3
        Path(а.db).parent.mkdir(parents=True, exist_ok=True)
        шлюз = LLMGateway(клиент, db_path=а.db)
        пред, статистика = предсказать_моделью(шлюз, предложения, атрибуты, размер_пакета=а.batch)
        if статистика["sentences_skipped"] == len(предложения):
            print("Модель не ответила ни по одному предложению, метрики не считаются.", file=sys.stderr)
            for шаг, ошибка in шлюз.ошибки():
                print(f"  ошибка [{шаг}]: {ошибка}", file=sys.stderr)
            return 3
        if статистика["sentences_skipped"]:
            предупреждения.append(f"Модель не ответила по {статистика['sentences_skipped']} "
                                  "предложениям: в метриках там нет ни одного аспекта.")
        система = результаты["llm"] = report.посчитать(эталон, пред, коды, **общее)
        extra = {"model": getattr(клиент, "model", "unknown"), "prompt": ВЕРСИЯ_ПРОМПТА,
                 "batch": а.batch, "extraction": статистика, "llm_calls": шлюз.stats(),
                 "predictions": пред}

    сейчас = datetime.now()
    пороги = report.проверить_пороги(
        система, словарь, report.почему_нельзя(list(эталон), статистика))
    отчёт = {"date": сейчас.isoformat(timespec="seconds"), "sample": а.sample, "method": а.method,
             "gold_file": разметка.путь.name, "sentences": len(эталон), "warnings": предупреждения,
             "thresholds": пороги, "results": результаты, **extra}

    папка = Path(а.out_dir)
    папка.mkdir(parents=True, exist_ok=True)
    основа = папка / f"{а.sample}_{а.method}_{сейчас:%Y%m%d_%H%M%S_%f}"
    основа.with_suffix(".json").write_text(json.dumps(отчёт, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    текст = report.в_markdown(отчёт, атрибуты)
    основа.with_suffix(".md").write_text(текст, encoding="utf-8")
    print(текст)
    print(f"\nСохранено: {основа}.json и .md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
