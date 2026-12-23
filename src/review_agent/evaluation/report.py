"""Сводка метрик, сравнение с порогами ТЗ (ПН-3…ПН-5) и отчёты в Markdown."""
from __future__ import annotations

from review_agent.evaluation.annotation import Атрибут
from review_agent.evaluation.metrics import (бутстреп_f1, метрики_аспектов, метрики_тональности,
                                             строгие_метрики)

ПОРОГ_F1 = 0.70            # ПН-3
ПОРОГ_MACRO_F1 = 0.75      # ПН-4
РАЗМЕР_TEST = 300
ДОПУСК_ПРОПУСКОВ = 0.02    # доля предложений без ответа модели, при которой пороги ещё оцениваются

ВЫПОЛНЕНО, НЕ_ВЫПОЛНЕНО, НЕЛЬЗЯ = "выполнено", "не выполнено", "нельзя оценить"


def посчитать(эталон: dict, пред: dict, коды: list[str], *, повторов: int, seed: int,
              тональность: bool = True) -> dict:
    """Все метрики одного метода."""
    return {"aspects": метрики_аспектов(эталон, пред, коды),
            "f1_ci95": бутстреп_f1(эталон, пред, повторов=повторов, seed=seed),
            "sentiment": метрики_тональности(эталон, пред) if тональность else None,
            "strict": строгие_метрики(эталон, пред) if тональность else None}


def почему_нельзя(ids: list[str], статистика: dict | None) -> str:
    """Причина, по которой пороги ТЗ неприменимы к этому запуску, или пустая строка."""
    if len(ids) != РАЗМЕР_TEST or not all(и.startswith("test-") for и in ids):
        return f"пороги заданы для выборки test из {РАЗМЕР_TEST} предложений (сейчас {len(ids)})"
    if статистика is None:
        return "пороги относятся к системе с моделью, а не к словарному методу"
    пропущено = статистика["sentences_skipped"]
    if пропущено > ДОПУСК_ПРОПУСКОВ * len(ids):
        return f"модель не ответила по {пропущено} предложениям из {len(ids)}"
    return ""


def _порог(код: str, что: str, значение: float | None, граница: float | None, причина: str,
           *, строго: bool = False) -> dict:
    if not причина and (значение is None or граница is None):
        причина = "метрика не определена"
    if причина:
        статус = НЕЛЬЗЯ
    else:
        статус = ВЫПОЛНЕНО if (значение > граница if строго else значение >= граница) else НЕ_ВЫПОЛНЕНО
    return {"code": код, "what": что, "value": None if причина else значение,
            "threshold": граница, "status": статус, "reason": причина}


def проверить_пороги(система: dict | None, словарь: dict, причина: str) -> list[dict]:
    f1 = система["aspects"]["micro"]["f1"] if система else None
    macro = система["sentiment"]["macro_f1"] if система else None
    return [
        _порог("ПН-3", f"micro-F1 аспектов ≥ {ПОРОГ_F1}", f1, ПОРОГ_F1, причина),
        _порог("ПН-4", f"macro-F1 тональности ≥ {ПОРОГ_MACRO_F1}", macro, ПОРОГ_MACRO_F1, причина),
        _порог("ПН-5", "micro-F1 аспектов выше, чем у словаря", f1,
               словарь["aspects"]["micro"]["f1"], причина, строго=True),
    ]


def число(x: float | None) -> str:
    return "не определено" if x is None else f"{x:.3f}"


def _таблица(заголовки: list[str], строки: list[list]) -> list[str]:
    return ["| " + " | ".join(заголовки) + " |", "|" + "---|" * len(заголовки),
            *("| " + " | ".join(str(x) for x in с) + " |" for с in строки), ""]


def в_markdown(отчёт: dict, атрибуты: list[Атрибут]) -> str:
    """Markdown-отчёт по результату scripts/run_eval.py."""
    названия = {а.code: а.name for а in атрибуты}
    т = [f"# Оценка качества: выборка {отчёт['sample']}, метод {отчёт['method']}", "",
         f"Дата: {отчёт['date']}. Файл разметки: {отчёт['gold_file']}, "
         f"предложений: {отчёт['sentences']}.", ""]
    if отчёт.get("model"):
        т += [f"Модель: {отчёт['model']}, промпт: {отчёт['prompt']}.", ""]
    for предупреждение in отчёт["warnings"]:
        т += [f"**Внимание.** {предупреждение}", ""]
    т += ["## Пороги ТЗ", ""]
    т += _таблица(["Требование", "Что проверяется", "Значение", "Порог", "Статус"],
                  [[п["code"], п["what"], "—" if п["value"] is None else число(п["value"]),
                    число(п["threshold"]),
                    п["status"] + (f" ({п['reason']})" if п["reason"] else "")]
                   for п in отчёт["thresholds"]])
    for имя, заголовок in (("llm", "Модель"), ("dict", "Словарный метод")):
        м = отчёт["results"].get(имя)
        if not м:
            continue
        микро, ди = м["aspects"]["micro"], м["f1_ci95"]
        т += [f"## {заголовок}", "",
              f"Аспекты (micro): precision {число(микро['precision'])}, recall {число(микро['recall'])}, "
              f"F1 {число(микро['f1'])} (95% интервал бутстрепом: {число(ди['low'])} – "
              f"{число(ди['high'])}; повторов {ди['repeats']}, seed {ди['seed']}).", ""]
        т += _таблица(["Атрибут", "В эталоне", "Найдено", "Precision", "Recall", "F1"],
                      [[названия[к], x["tp"] + x["fn"], x["tp"] + x["fp"], число(x["precision"]),
                        число(x["recall"]), число(x["f1"])]
                       for к, x in м["aspects"]["by_attribute"].items()])
        if м["sentiment"]:
            s = м["sentiment"]
            т += [f"Тональность на совпавших парах ({s['pairs']}): accuracy {число(s['accuracy'])}, "
                  f"macro-F1 {число(s['macro_f1'])} (классы: {', '.join(map(str, s['classes'])) or 'нет'}).",
                  "", f"Строгий F1 (атрибут и тональность): {число(м['strict']['f1'])}.", ""]
    return "\n".join(т)
