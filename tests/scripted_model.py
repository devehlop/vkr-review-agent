"""Заглушка модели для сквозных тестов: отвечает по простым правилам вместо GigaChat.

В отличие от FakeLLMClient, не требует заранее знать порядок вызовов: шаг конвейера
определяется по тексту промпта. Используется в тестах полного прогона и для проверки
интерфейса без ключа.
"""
from __future__ import annotations

import json
import re

from review_agent.llm.base import LLMResponse

# (подстрока в предложении, атрибут, тональность)
ПРАВИЛА = [
    ("молни", "Фурнитура", "negative"), ("заеда", "Фурнитура", "negative"),
    ("маломер", "Размер и посадка", "negative"), ("в размер", "Размер и посадка", "positive"),
    ("коробк", "Упаковка", "negative"),
    ("тёпл", "Материал", "positive"), ("тепл", "Материал", "positive"),
]


# (критерий, группа) для таблицы критериев по видам товара
КРИТЕРИИ_ВИДОВ = {
    "куртка": [("Материал", "специфичный"), ("Фурнитура", "специфичный"), ("Непродуваемость", "специфичный"),
               ("Размер и посадка", "общий"), ("Упаковка", "общий"), ("Цена", "общий")],
    "платье": [("Просвечивание", "специфичный"), ("Посадка по фигуре", "специфичный"),
               ("Длина", "специфичный"), ("Размер и посадка", "общий"), ("Упаковка", "общий"),
               ("Цена", "общий")],
}


def _критерии(п: str) -> dict:
    """Первый критерий подтверждён настоящим фрагментом, второй — выдуманным."""
    вид = re.search(r"^Вид товара: (.+)$", п, re.M).group(1).lower()
    первый = re.search(r"^1\. (.+)$", п.split("<отзывы>\n", 1)[1], re.M).group(1)
    фрагмент = первый.removeprefix("Достоинства: ").removeprefix("Недостатки: ")[:20]
    критерии = []
    for i, (имя, группа) in enumerate(КРИТЕРИИ_ВИДОВ.get(вид, КРИТЕРИИ_ВИДОВ["куртка"])):
        к = {"name": имя, "description": f"всё про «{имя.lower()}»", "pluses": ["хорошо"],
             "minuses": ["плохо"], "group": группа, "origin": "типично"}
        if i < 2:
            к.update(origin="из отзывов", quote={"n": 1, "text": фрагмент if i == 0 else "такого в отзыве нет"})
        критерии.append(к)
    return {"criteria": критерии}


class ScriptedLLMClient:
    def __init__(self, оценка_критика: int = 5):
        self.оценка_критика = оценка_критика
        self.шаги: list[str] = []

    def chat(self, messages, *, temperature=0.2, max_tokens=1024, json_schema=None) -> LLMResponse:
        промпт = messages[-1].content if hasattr(messages[-1], "content") else messages[-1]["content"]
        return LLMResponse(text=json.dumps(self._ответ(промпт), ensure_ascii=False), model="scripted")

    def _ответ(self, п: str) -> dict:
        if "Составь таблицу критериев" in п:
            self.шаги.append("criteria")
            return _критерии(п)
        if "БАЗА ПРИЗНАКОВ" in п:          # первым: в тексте отзывов могут быть слова из других промптов
            self.шаги.append("suspicious")
            блок = п.split("<<<НАЧАЛО>>>\n", 1)[1].split("\n<<<КОНЕЦ>>>", 1)[0]
            элементы = []
            for о in map(json.loads, блок.splitlines()):
                оплачен = "за баллы" in о["text"]
                элементы.append({"n": о["n"], "suspicious": оплачен, "confidence": 0.8,
                                 "signs": ["s03"] if оплачен else [],
                                 "explanation": "Оценка за баллы" if оплачен else ""})
            return {"items": элементы}
        if "двухуровневый справочник" in п:
            self.шаги.append("taxonomy")
            return {"attributes": [{"name": и, "features": ["признак"]} for и in
                                   ("Фурнитура", "Размер и посадка", "Упаковка", "Материал")]}
        if "Предложения:\n" in п and '"items"' in п:
            self.шаги.append("extract")
            элементы = []
            for строка in п.split("Предложения:\n", 1)[1].strip().splitlines():
                номер, текст = строка.split(". ", 1)
                низ = текст.lower()
                элементы.append({"i": int(номер), "mentions": [
                    {"attribute": а, "sentiment": т} for ключ, а, т in ПРАВИЛА if ключ in низ]})
            return {"items": элементы}
        if "Тема претензий:" in п:
            self.шаги.append("issue_title")
            тема = re.search(r"Тема претензий: (.+?)\.\n", п).group(1)
            return {"title": f"Жалобы: {тема.lower()}"}
        if "Покупатели хвалят" in п and "Предложи продавцу" in п:   # не критик сильных сторон
            self.шаги.append("strength")
            первая = re.search(r"^1\. (.+)$", п, re.M).group(1)
            тема = re.search(r"Характеристика: (.+)$", п, re.M).group(1)
            return {"recommendations": [{
                "action": f"Написать в заголовке и описании про {тема.lower()}: «{первая[:25]}»",
                "type": "карточка товара", "rationale": "Это хвалят в отзывах",
                "expected_effect": "Покупатель сразу видит достоинство", "effort": 1,
                "quotes": [{"n": 1, "text": первая[:25]}]}]}
        if "Предложи продавцу" in п:
            self.шаги.append("recommend")
            первая = re.search(r"^1\. (.+)$", п, re.M).group(1)
            return {"recommendations": [{
                "action": "Проверить партию и заменить слабую деталь у поставщика", "type": "товар",
                "rationale": "Жалобы повторяются", "expected_effect": "Меньше возвратов", "effort": 2,
                "quotes": [{"n": 1, "text": первая[:25]}]}]}
        if "Оцени рекомендацию" in п:
            self.шаги.append("critic")
            о = self.оценка_критика
            return {"scores": dict.fromkeys(("specificity", "grounding", "feasibility", "novelty"), о),
                    "comment": "" if о >= 4 else "слишком общо"}
        raise AssertionError("Неизвестный запрос: " + п[:120])
