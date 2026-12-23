"""Согласованность двух разметчиков (ТЗ по ГОСТ, раздел 7.2)."""
from __future__ import annotations

from review_agent.evaluation.annotation import Атрибут, ОшибкаРазметки, Разметка
from review_agent.evaluation.metrics import каппа
from review_agent.evaluation.report import число


def _согласие(пары: list[tuple]) -> dict:
    """kappa_values — по четырём категориям (нет, -1, 0, 1); kappa_presence — упомянут или нет."""
    а, б = [x for x, _ in пары], [y for _, y in пары]
    return {"first": sum(x is not None for x in а), "second": sum(y is not None for y in б),
            "differences": sum(x != y for x, y in пары),
            "kappa_presence": каппа([x is not None for x in а], [y is not None for y in б]),
            "kappa_values": каппа(а, б)}


def сравнить(первая: Разметка, вторая: Разметка, коды: list[str]) -> dict:
    """Сравнивает предложения с общими id: по каждому атрибуту и по всем ячейкам вместе."""
    вторые = {с.id: с for с in вторая.строки}
    общие = [(с, вторые[с.id]) for с in первая.строки if с.id in вторые]
    if not общие:
        raise ОшибкаРазметки("В файлах нет предложений с одинаковыми id")
    разные = [с.id for с, т in общие if " ".join(с.sentence.split()) != " ".join(т.sentence.split())]
    if разные:
        raise ОшибкаРазметки(f"Под одним id разные предложения: {', '.join(разные[:5])}")

    по_атрибутам = {к: _согласие([(с.marks.get(к), т.marks.get(к)) for с, т in общие]) for к in коды}
    все = _согласие([(с.marks.get(к), т.marks.get(к)) for с, т in общие for к in коды])
    расхождения = [{"id": с.id, "attribute": к, "first": с.marks.get(к), "second": т.marks.get(к),
                    "sentence": с.sentence}
                   for с, т in общие for к in коды if с.marks.get(к) != т.marks.get(к)]
    предупреждения = []
    лишние = len(первая.строки) + len(вторая.строки) - 2 * len(общие)
    if лишние:
        предупреждения.append(f"Предложений, которые есть только в одном файле: {лишние}; "
                              "они не сравнивались.")
    return {"first_file": первая.путь.name, "second_file": вторая.путь.name,
            "sentences": len(общие), "overall": все, "by_attribute": по_атрибутам,
            "disagreements": расхождения, "warnings": предупреждения}


def в_markdown(отчёт: dict, атрибуты: list[Атрибут]) -> str:
    названия = {а.code: а.name for а in атрибуты}
    т = ["# Согласованность разметки", "",
         f"Первый файл: {отчёт['first_file']}, второй: {отчёт['second_file']}. "
         f"Сравнено предложений: {отчёт['sentences']}.", ""]
    for предупреждение in отчёт["warnings"]:
        т += [f"**Внимание.** {предупреждение}", ""]
    т += ["| Атрибут | Отметил первый | Отметил второй | Расхождений | Каппа (упомянут) "
          "| Каппа (нет, -1, 0, 1) |", "|---|---|---|---|---|---|"]
    строки = [("Все атрибуты вместе", отчёт["overall"]),
              *((названия[к], x) for к, x in отчёт["by_attribute"].items())]
    т += [f"| {имя} | {x['first']} | {x['second']} | {x['differences']} | "
          f"{число(x['kappa_presence'])} | {число(x['kappa_values'])} |" for имя, x in строки]
    т += ["", f"## Расхождения ({len(отчёт['disagreements'])})", ""]

    def значение(v):
        return "нет" if v is None else str(v)

    т += [f"- {р['id']}, {названия[р['attribute']]}: {значение(р['first'])} / {значение(р['second'])} — "
          f"{' '.join(р['sentence'].split())}" for р in отчёт["disagreements"]] or ["Расхождений нет."]
    return "\n".join(т)
