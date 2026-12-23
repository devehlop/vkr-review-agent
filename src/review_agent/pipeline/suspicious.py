"""Подозрительные отзывы: RAG по базе признаков и примеров (замечание руководителя, 23.12.2026).

Результат — не определение накрутки, а список отзывов с признаками, требующими проверки
человеком. Точность не измерялась: размеченных примеров накрутки нет.

1. Retrieval: эмбеддинги отзыва сравниваются по косинусному сходству с примерами и
   описаниями признаков из knowledge/suspicious_v1.json (numpy, без векторной БД).
   Векторы базы считаются один раз за прогон. Примеры берутся поровну из подозрительных и
   обычных, чтобы модель видела обе стороны и не склонялась к «подозрительный».
2. Generation: модель получает отзывы вместе с найденными записями и отвечает по схеме.
3. Проверка кодом: признак должен быть среди переданных в запросе; «подозрительный»
   без такого признака не принимается.

Экономия вызовов: отзывы отправляются пакетами (по умолчанию 8 в запросе), а признаки и
примеры, общие для пакета, передаются один раз. Предварительного отбора кандидатов нет:
без размеченных данных порог отбора нечем проверить, и он молча пропускал бы отзывы,
не похожие на выдуманные примеры. Поэтому проверяются все переданные отзывы.

Модель должна получать только отзывы после preprocess.cleaner.предобработать (там
скрываются контакты). Метка копий (шинглы) объединяется с результатом; отзывы не удаляются.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from review_agent.ingest.loader import Отзыв
from review_agent.llm.base import Message
from review_agent.llm.embeddings import Embedder
from review_agent.llm.gateway import LLMGateway, LLMGatewayError
from review_agent.prompts import загрузить_промпт

ВЕРСИЯ_ПРОМПТА = "suspicious_v1"
ВЕРСИЯ_БАЗЫ = "suspicious_v1"
_ПАПКА_БАЗЫ = Path(__file__).resolve().parents[1] / "knowledge"
МАКС_СИМВОЛОВ = 1500          # длиннее этого отзыв обрезается перед отправкой в модель
ПРИЧИНА_КОПИИ = "почти одинаковый текст с другим отзывом"

СХЕМА = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {
        "type": "object",
        "properties": {"n": {"type": "integer"}, "suspicious": {"type": "boolean"},
                       "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                       "signs": {"type": "array", "items": {"type": "string"}},
                       "explanation": {"type": "string"}},
        "required": ["n", "suspicious", "confidence", "signs", "explanation"]}}},
    "required": ["items"],
}


@dataclass
class Подозрительный:
    review_id: str
    sources: list[str]                  # «копия» и/или «rag»
    reasons: list[str]                  # по одной причине на источник
    signs: list[str] = field(default_factory=list)
    confidence: float | None = None     # только для rag
    explanation: str = ""


@dataclass
class РезультатПодозрительных:
    suspicious: list[Подозрительный] = field(default_factory=list)
    unchecked: list[str] = field(default_factory=list)       # модель не дала решения
    stats: dict = field(default_factory=dict)

    def в_словарь(self) -> dict:
        """Содержимое suspicious.json (тексты отзывов сюда не пишутся)."""
        return {"note": "Признаки, требующие проверки человеком, а не доказательство накрутки.",
                "knowledge": ВЕРСИЯ_БАЗЫ, "prompt": ВЕРСИЯ_ПРОМПТА, "stats": self.stats,
                "suspicious": [asdict(п) for п in self.suspicious], "unchecked": self.unchecked}


def загрузить_базу(путь: str | Path | None = None) -> dict:
    путь = Path(путь) if путь else _ПАПКА_БАЗЫ / f"{ВЕРСИЯ_БАЗЫ}.json"
    return json.loads(путь.read_text(encoding="utf-8"))


def ближайшие(вектор, матрица, k: int) -> list[int]:
    """Номера k строк матрицы с наибольшим косинусным сходством с вектором."""
    матрица = np.asarray(матрица, dtype=float)
    вектор = np.asarray(вектор, dtype=float)
    нормы = np.linalg.norm(матрица, axis=1) * np.linalg.norm(вектор)
    сходство = np.divide(матрица @ вектор, нормы, out=np.zeros(len(матрица)), where=нормы > 0)
    return [int(i) for i in np.argsort(-сходство, kind="stable")[:k]]


def _текст(о: Отзыв) -> str:
    """Отзыв одной строкой: переносы убраны, чтобы текст не выглядел частью промпта."""
    поля = (("Достоинства: ", о.pros), ("Недостатки: ", о.cons), ("", о.text))
    return " ".join(" ".join(метка + значение for метка, значение in поля if значение).split())


def _подобрать(векторы, база: dict, векторы_примеров, векторы_признаков,
               примеров_на_класс: int, признаков: int) -> list[tuple[list[dict], list[str]]]:
    """Для каждого отзыва: похожие примеры и id близких признаков."""
    классы: dict[str, list[int]] = {}
    for i, п in enumerate(база["examples"]):
        классы.setdefault(п["label"], []).append(i)
    найдено = []
    for в in векторы:
        примеры = [база["examples"][номера[j]] for номера in классы.values()
                   for j in ближайшие(в, [векторы_примеров[i] for i in номера], примеров_на_класс)]
        ids = [база["signs"][i]["id"] for i in ближайшие(в, векторы_признаков, признаков)]
        ids += [s for п in примеры for s in п["signs"]]
        найдено.append((примеры, sorted(set(ids))))
    return найдено


def _промпт(пакет: list[tuple[Отзыв, list[dict], list[str]]], база: dict,
            категория: str) -> tuple[str, set[str]]:
    """Текст запроса и id признаков, переданных в нём модели."""
    переданные = {s for _, _, ids in пакет for s in ids}
    признаки = "\n".join(f"{s['id']}: {s['name']}. {s['description']}"
                         for s in база["signs"] if s["id"] in переданные)
    нужные = {п["id"] for _, примеры, _ in пакет for п in примеры}
    примеры = "\n".join(
        f"{п['id']} ({п['label']}, оценка {п['rating']}): «{п['text']}» "
        f"Признаки: {', '.join(п['signs']) or 'нет'}. {п['explanation']}"
        for п in база["examples"] if п["id"] in нужные)
    строки = []
    for n, (о, найденные, ids) in enumerate(пакет, 1):
        # Вместо id отзыва — порядковый номер: id приходит из файла пользователя
        строка = json.dumps({"n": n, "rating": о.rating, "examples": [п["id"] for п in найденные],
                             "signs": ids, "text": _текст(о)[:МАКС_СИМВОЛОВ]}, ensure_ascii=False)
        строки.append(строка.replace("<<<", "«").replace(">>>", "»"))   # метки не подделать
    промпт = загрузить_промпт(ВЕРСИЯ_ПРОМПТА).format(
        категория=категория, признаки=признаки, примеры=примеры, отзывы="\n".join(строки))
    return промпт, переданные


def проверить_отзывы(шлюз: LLMGateway, эмбеддер: Embedder, отзывы: list[Отзыв], *, категория: str,
                     копии: set[str] | None = None, база: dict | None = None,
                     размер_пакета: int = 8, примеров_на_класс: int = 2,
                     признаков: int = 3) -> РезультатПодозрительных:
    """Проверяет отзывы после предобработки. копии — id из найти_подозрительные (шинглы).

    Сбой эмбеддингов или модели не прерывает анализ: отзывы остаются в unchecked.
    """
    копии = копии or set()
    база = база or загрузить_базу()
    названия = {s["id"]: s["name"] for s in база["signs"]}
    итог = РезультатПодозрительных()
    с = {"reviews": len(отзывы), "checked": 0, "unchecked": 0, "flagged_rag": 0, "flagged_copy": 0,
         "suspicious": 0, "batches": 0, "batches_failed": 0, "unknown_signs_dropped": 0,
         "rejected_without_signs": 0, "truncated": 0, "embedding_error": ""}
    итог.stats = с

    найдено = []
    if отзывы:
        try:
            векторы_базы = эмбеддер.embed(
                [п["text"] for п in база["examples"]]
                + [f"{s['name']}. {s['description']}" for s in база["signs"]])
            n = len(база["examples"])
            найдено = _подобрать(эмбеддер.embed([_текст(о) for о in отзывы]), база,
                                 векторы_базы[:n], векторы_базы[n:], примеров_на_класс, признаков)
        except Exception as ошибка:        # нет модели эмбеддингов, квота, сеть
            с["embedding_error"] = f"{type(ошибка).__name__}: {ошибка}"[:200]

    решения: dict[str, tuple[list[str], float, str]] = {}
    проверенные: set[int] = set()
    for начало in range(0, len(найдено), размер_пакета):
        пакет = [(о, *н) for о, н in zip(отзывы[начало:начало + размер_пакета],
                                         найдено[начало:начало + размер_пакета])]
        с["batches"] += 1
        с["truncated"] += sum(len(_текст(о)) > МАКС_СИМВОЛОВ for о, _, _ in пакет)
        промпт, переданные = _промпт(пакет, база, категория)
        try:
            r = шлюз.complete("suspicious", [Message("user", промпт)], schema=СХЕМА,
                              temperature=0.0, max_tokens=200 + 250 * len(пакет))
        except LLMGatewayError:
            с["batches_failed"] += 1
            continue
        номера = [э["n"] for э in r.data["items"]]
        for э in r.data["items"]:
            # Чужой номер не относится ни к одному отзыву; повторный — решение неоднозначно
            if not 1 <= э["n"] <= len(пакет) or номера.count(э["n"]) > 1:
                continue
            о = пакет[э["n"] - 1][0]
            проверенные.add(начало + э["n"] - 1)
            if not э["suspicious"]:
                continue
            действительные = [s for s in dict.fromkeys(э["signs"]) if s in переданные]
            с["unknown_signs_dropped"] += len(set(э["signs"]) - переданные)
            if not действительные:
                с["rejected_without_signs"] += 1
                continue
            решения[о.id] = (действительные, float(э["confidence"]), э["explanation"].strip())

    for номер, о in enumerate(отзывы):
        if номер not in проверенные:
            итог.unchecked.append(о.id)
        запись = Подозрительный(о.id, [], [])
        if о.id in копии:
            запись.sources.append("копия")
            запись.reasons.append(ПРИЧИНА_КОПИИ)
        if о.id in решения:
            запись.signs, запись.confidence, запись.explanation = решения[о.id]
            запись.sources.append("rag")
            запись.reasons.append("признаки: " + ", ".join(названия[s] for s in запись.signs)
                                  + (f". {запись.explanation}" if запись.explanation else ""))
        if запись.sources:
            итог.suspicious.append(запись)

    с["checked"], с["unchecked"] = len(проверенные), len(итог.unchecked)
    с["flagged_rag"] = sum("rag" in п.sources for п in итог.suspicious)
    с["flagged_copy"] = sum("копия" in п.sources for п in итог.suspicious)
    с["suspicious"] = len(итог.suspicious)
    return итог
