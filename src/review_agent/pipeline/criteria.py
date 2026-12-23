"""Таблица критериев вида товара (замечание руководителя: у разных вещей свои критерии).

Модель составляет таблицу по виду товара («куртка», «платье») и выборке отзывов.
Пометке «из отзывов» код не верит: модель прикладывает номер отзыва и фрагмент,
и если фрагмента в этом отзыве нет, критерий помечается «типично для вида товара».

Одна таблица на вид товара хранится в data/criteria/ и переиспользуется, чтобы прогоны
были сравнимы. Цитаты отзывов в файл не записываются. Для анализа таблица
превращается в обычный Справочник (pipeline/taxonomy.py).
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from review_agent.ingest.loader import Отзыв
from review_agent.llm.base import Message
from review_agent.llm.gateway import LLMGateway
from review_agent.pipeline.recommend import проверить_цитаты
from review_agent.pipeline.taxonomy import МАКС_ДЛИНА_ОТЗЫВА, Атрибут, Справочник, выбрать_выборку
from review_agent.preprocess.cleaner import предобработать
from review_agent.prompts import загрузить_промпт

ВЕРСИЯ_ПРОМПТА = "criteria_v1"
ПАПКА_КРИТЕРИЕВ = Path(__file__).resolve().parents[3] / "data" / "criteria"

ОБЩИЙ, СПЕЦИФИЧНЫЙ = "общий", "специфичный для вида товара"
ГРУППЫ = (СПЕЦИФИЧНЫЙ, ОБЩИЙ)
ИЗ_ОТЗЫВОВ, ТИПИЧНО = "из отзывов", "типично для вида товара"
ОТ_ПРОДАВЦА = "добавлен продавцом"          # строки, которых модель не предлагала
ПРОИСХОЖДЕНИЯ = (ИЗ_ОТЗЫВОВ, ТИПИЧНО, ОТ_ПРОДАВЦА)

МИН_КРИТЕРИЕВ, МАКС_КРИТЕРИЕВ, МИН_СПЕЦИФИЧНЫХ = 6, 14, 3
МИН_ДЛИНА_ФРАГМЕНТА = 4                    # «не», «и» есть почти в любом отзыве
МАКС_ДЛИНА_ВИДА = 60

_СТРОКИ = {"type": "array", "items": {"type": "string"}}
СХЕМА = {
    "type": "object",
    "properties": {"criteria": {
        # с запасом сверху: лишние критерии отрезает код, а не повторный запрос
        "type": "array", "minItems": МИН_КРИТЕРИЕВ, "maxItems": 20,
        "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "minLength": 1},
                "description": {"type": "string"},
                "pluses": _СТРОКИ,
                "minuses": _СТРОКИ,
                "group": {"enum": ["общий", "специфичный"]},
                "origin": {"enum": ["из отзывов", "типично"]},
                "quote": {"type": ["object", "null"],
                          "properties": {"n": {"type": "integer"}, "text": {"type": "string"}}},
            },
            "required": ["name", "description", "pluses", "minuses", "group", "origin"],
        },
    }},
    "required": ["criteria"],
}


def ключ_названия(текст: str) -> str:
    """Для сравнения названий: без регистра, «ё» как «е», пробелы и «_» схлопнуты."""
    текст = unicodedata.normalize("NFKC", текст or "").lower().replace("ё", "е")
    return re.sub(r"[\s_]+", " ", текст).strip()


def имя_файла(вид: str) -> str:
    """Безопасное имя файла по виду товара: его вводит пользователь.

    В имя попадают только буквы, цифры, «_» и «-», поэтому выйти из папки нельзя.
    Если что-то пришлось выбросить, добавляется хеш, чтобы разные виды не совпали.
    """
    ключ = ключ_названия(вид)
    основа = re.sub(r"[^\w-]+", "_", ключ).strip("_-")
    if not основа:
        raise ValueError("Укажите вид товара буквами, например «куртка»")
    if len(ключ) > МАКС_ДЛИНА_ВИДА or re.search(r"[^\w\- ]", ключ) or основа != ключ.replace(" ", "_"):
        основа = f"{основа[:МАКС_ДЛИНА_ВИДА]}-{hashlib.sha1(ключ.encode('utf-8')).hexdigest()[:8]}"
    return f"{основа}.json"


@dataclass
class Критерий:
    name: str
    description: str = ""
    pluses: list[str] = field(default_factory=list)
    minuses: list[str] = field(default_factory=list)
    group: str = СПЕЦИФИЧНЫЙ
    origin: str = ТИПИЧНО


def убрать_повторы(критерии: list[Критерий]) -> list[Критерий]:
    """Объединяет критерии с одинаковым названием, пустые названия пропускает."""
    по_имени: dict[str, Критерий] = {}
    for к in критерии:
        название = " ".join(к.name.split())
        if not название:
            continue
        цель = по_имени.setdefault(ключ_названия(название),
                                   Критерий(название, к.description.strip(), [], [], к.group, к.origin))
        цель.description = цель.description or к.description.strip()
        if к.origin == ИЗ_ОТЗЫВОВ:           # подтверждённое происхождение не теряем
            цель.origin = ИЗ_ОТЗЫВОВ
        for куда, что in ((цель.pluses, к.pluses), (цель.minuses, к.minuses)):
            for признак in (п.strip() for п in что):
                if признак and ключ_названия(признак) not in {ключ_названия(x) for x in куда}:
                    куда.append(признак)
    return list(по_имени.values())


@dataclass
class ТаблицаКритериев:
    kind: str                              # вид товара: «куртка»
    criteria: list[Критерий]
    prompt_version: str = ВЕРСИЯ_ПРОМПТА
    source: str = "модель"                 # кто составил: модель, продавец, черновик разработки
    unconfirmed: int = 0                   # сколько «из отзывов» не подтвердилось; в файл не пишется

    def предупреждения(self) -> list[str]:
        итог = []
        if not МИН_КРИТЕРИЕВ <= len(self.criteria) <= МАКС_КРИТЕРИЕВ:
            итог.append(f"Критериев {len(self.criteria)}, ожидается от {МИН_КРИТЕРИЕВ} "
                        f"до {МАКС_КРИТЕРИЕВ}.")
        специфичных = sum(к.group == СПЕЦИФИЧНЫЙ for к in self.criteria)
        if специфичных < МИН_СПЕЦИФИЧНЫХ:
            итог.append(f"Критериев, специфичных для вида товара, только {специфичных}: "
                        f"ожидается не меньше {МИН_СПЕЦИФИЧНЫХ}.")
        return итог

    def в_справочник(self, категория: str = "") -> Справочник:
        """Справочник для extract и следующих шагов: описание и признаки идут в признаки."""
        атрибуты = []
        for к in self.criteria:
            признаки = [п for п in [к.description, *к.pluses, *к.minuses] if п]
            атрибуты.append(Атрибут(к.name, признаки or [к.name]))
        название = f"{категория}, вид товара: {self.kind}" if категория else self.kind
        return Справочник(название, атрибуты, self.prompt_version)

    def в_словарь(self) -> dict:
        # поля перечислены явно: в файл не должно попасть ничего из текстов отзывов
        return {"kind": self.kind, "prompt_version": self.prompt_version, "source": self.source,
                "criteria": [{"name": к.name, "description": к.description, "pluses": к.pluses,
                              "minuses": к.minuses, "group": к.group, "origin": к.origin}
                             for к in self.criteria]}

    def сохранить(self, папка: str | Path = ПАПКА_КРИТЕРИЕВ) -> Path:
        путь = Path(папка) / имя_файла(self.kind)
        путь.parent.mkdir(parents=True, exist_ok=True)
        путь.write_text(json.dumps(self.в_словарь(), ensure_ascii=False, indent=2), encoding="utf-8")
        return путь

    @classmethod
    def загрузить(cls, вид: str, папка: str | Path = ПАПКА_КРИТЕРИЕВ) -> "ТаблицаКритериев | None":
        """Сохранённая таблица вида товара или None. Испорченный файл даёт ValueError."""
        путь = Path(папка) / имя_файла(вид)
        if not путь.is_file():
            return None
        try:
            д = json.loads(путь.read_text(encoding="utf-8"))
            критерии = [Критерий(str(к["name"]), str(к.get("description", "")),
                                 [str(п) for п in к.get("pluses", [])],
                                 [str(п) for п in к.get("minuses", [])],
                                 к["group"] if к.get("group") in ГРУППЫ else СПЕЦИФИЧНЫЙ,
                                 к["origin"] if к.get("origin") in ПРОИСХОЖДЕНИЯ else ТИПИЧНО)
                        for к in д["criteria"]]
            return cls(str(д["kind"]), убрать_повторы(критерии), д.get("prompt_version", ""),
                       д.get("source", ""))
        except (KeyError, TypeError, AttributeError, ValueError) as ошибка:
            raise ValueError(f"Файл таблицы критериев {путь.name} испорчен: {ошибка}") from ошибка


def _без_меток(текст: str) -> str:
    """Одна строка без «<» и «>»: отзыв не может закрыть блок данных в промпте."""
    return " ".join(текст.replace("<", "‹").replace(">", "›").split())


def _части_отзыва(о: Отзыв) -> list[tuple[str, str]]:
    """(подпись, текст) полей отзыва в пределах длины, которую увидит модель."""
    части, осталось = [], МАКС_ДЛИНА_ОТЗЫВА
    for подпись, текст in (("Достоинства: ", о.pros), ("Недостатки: ", о.cons), ("", о.text)):
        текст = _без_меток(текст)[:осталось]
        if текст:
            части.append((подпись, текст))
            осталось -= len(текст)
    return части


def составить_таблицу(шлюз: LLMGateway, отзывы: list[Отзыв], *, вид: str, категория: str = "",
                      размер_выборки: int = 150, seed: int = 42) -> ТаблицаКритериев:
    """Просит модель составить таблицу критериев. Файл не читает и не пишет.

    Бросает ValueError (нет вида или отзывов) и LLMGatewayError (модель не ответила).
    """
    вид = _без_меток(вид)[:МАКС_ДЛИНА_ВИДА]
    имя_файла(вид)                          # проверка вида до платного запроса
    # предобработка здесь же: контакты скрываются, даже если отзывы передали «сырыми»
    выборка = выбрать_выборку(предобработать(отзывы).reviews, размер_выборки, seed)
    части = [ч for ч in map(_части_отзыва, выборка) if ч]
    if not части:
        raise ValueError("Нет отзывов с текстом для составления таблицы критериев")
    список = "\n".join(f"{i}. " + " ".join(п + т for п, т in ч) for i, ч in enumerate(части, 1))
    промпт = загрузить_промпт(ВЕРСИЯ_ПРОМПТА).format(
        вид=вид, категория=_без_меток(категория) or "не указана", отзывы=список)
    ответ = шлюз.complete("criteria", [Message("user", промпт)], schema=СХЕМА,
                          temperature=0.0, max_tokens=4000)

    # разделитель «|» не даёт фрагменту захватить два поля сразу
    тексты = [" | ".join(т for _, т in ч) for ч in части]
    критерии, не_подтверждено = [], 0
    for д in ответ.data["criteria"]:
        происхождение = ТИПИЧНО
        if д["origin"] == "из отзывов":
            if _фрагмент_есть(д.get("quote"), тексты):
                происхождение = ИЗ_ОТЗЫВОВ
            else:
                не_подтверждено += 1
        критерии.append(Критерий(
            д["name"], д["description"], д["pluses"], д["minuses"],
            ОБЩИЙ if д["group"] == "общий" else СПЕЦИФИЧНЫЙ, происхождение))
    return ТаблицаКритериев(вид, убрать_повторы(критерии)[:МАКС_КРИТЕРИЕВ],
                            unconfirmed=не_подтверждено)


def _фрагмент_есть(цитата: dict | None, тексты: list[str]) -> bool:
    if not цитата or not isinstance(цитата.get("n"), int):
        return False
    if len(str(цитата.get("text", "")).strip(" .,!?;:«»\"'")) < МИН_ДЛИНА_ФРАГМЕНТА:
        return False
    return bool(проверить_цитаты([цитата], тексты)[0])


def получить_таблицу(шлюз: LLMGateway, отзывы: list[Отзыв], *, вид: str, категория: str = "",
                     пересоставить: bool = False, папка: str | Path = ПАПКА_КРИТЕРИЕВ,
                     размер_выборки: int = 150, seed: int = 42) -> tuple[ТаблицаКритериев, bool]:
    """Готовая таблица вида товара, а если её нет — новая, сразу сохранённая.

    Возвращает (таблица, составлена_заново). Готовая заменяется только с пересоставить=True.
    """
    if not пересоставить:
        готовая = ТаблицаКритериев.загрузить(вид, папка)
        if готовая:
            return готовая, False
    таблица = составить_таблицу(шлюз, отзывы, вид=вид, категория=категория,
                                размер_выборки=размер_выборки, seed=seed)
    таблица.сохранить(папка)
    return таблица, True
