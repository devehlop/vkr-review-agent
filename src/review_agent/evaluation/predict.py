"""Предсказания системы на выборке: тот же шаг извлечения, что и в конвейере."""
from __future__ import annotations

from review_agent.evaluation.annotation import Атрибут
from review_agent.llm.gateway import LLMGateway
from review_agent.pipeline.extract import извлечь_аспекты
from review_agent.pipeline.taxonomy import Атрибут as АтрибутСправочника, Справочник
from review_agent.preprocess.cleaner import Предложение
from review_agent.preprocess.pii import скрыть_пд

ЧИСЛО = {"positive": 1, "negative": -1, "neutral": 0}


def свести_тональности(значения: set[int]) -> int:
    """Одно значение на пару (предложение, атрибут), как в разметке.

    Модель может назвать атрибут дважды с разной тональностью. Нейтральная уступает
    оценочной; если есть и плюс, и минус, ставится 0 (правило 8 инструкции).
    """
    оценки = значения - {0}
    return оценки.pop() if len(оценки) == 1 else 0


def предсказать_моделью(шлюз: LLMGateway, предложения: dict[str, str], атрибуты: list[Атрибут],
                        *, размер_пакета: int = 15) -> tuple[dict[str, dict[str, int]], dict]:
    """Возвращает ({id: {код: тональность}}, статистику извлечения)."""
    справочник = Справочник("одежда", [АтрибутСправочника(а.name, list(а.features)) for а in атрибуты],
                            "clothing_v1")
    входные = [Предложение(ид, 0, скрыть_пд(текст), "text", "", True)   # контакты не отправляем
               for ид, текст in предложения.items()]
    итог = извлечь_аспекты(шлюз, входные, справочник, размер_пакета=размер_пакета)

    код_по_названию = {а.name: а.code for а in атрибуты}
    собрано: dict[tuple[str, str], set[int]] = {}
    for м in итог.mentions:
        собрано.setdefault((м.review_id, код_по_названию[м.attribute]), set()).add(ЧИСЛО[м.sentiment])
    пред: dict[str, dict[str, int]] = {ид: {} for ид in предложения}
    for (ид, код), значения in собрано.items():
        пред[ид][код] = свести_тональности(значения)
    статистика = {**итог.stats, "mixed_sentiment": sum({-1, 1} <= з for з in собрано.values())}
    return пред, статистика
