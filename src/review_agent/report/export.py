"""Шаг 12: отчёт в PDF, XLSX и HTML (FR-20).

Содержание то же, что в Markdown и DOCX (render.py). PDF и HTML повторяют документ и
строятся из общего списка блоков render.блоки(); XLSX раскладывает те же данные по листам.

Тексты отзывов и ответы модели — недоверенные данные: в HTML и PDF они экранируются,
в XLSX всегда записываются строками, а не формулами.
"""
from __future__ import annotations

import html
import io
import re
import tempfile
from dataclasses import fields, is_dataclass, replace
from pathlib import Path
from xml.sax.saxutils import escape as экранировать_разметку

from review_agent.report.build import СЛОЖНОСТЬ, Отчёт
from review_agent.report.render import (НЕТ_ПРОБЛЕМ, НЕТ_РЕКОМЕНДАЦИЙ, НЕТ_СИЛЬНЫХ, ПОДВАЛ, ПРО_ОТКЛОНЁННЫЕ,
                                        блоки, в_docx, в_markdown, по_упоминаниям)

ПАПКА_ШРИФТОВ = Path(__file__).resolve().parent / "fonts"      # DejaVu, лицензия в fonts/LICENSE.txt

# расширение: (название для кнопки, MIME)
ФОРМАТЫ = {
    "docx": ("DOCX", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    "pdf": ("PDF", "application/pdf"),
    "xlsx": ("XLSX", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
    "html": ("HTML", "text/html"),
    "md": ("Markdown", "text/markdown"),
}


# Управляющие символы и одиночные суррогаты: из-за них DOCX, PDF или XLSX не сохраняются
_НЕДОПУСТИМЫЕ = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


def _очистить(значение):
    """Копия отчёта, где недопустимые символы во всех строках заменены пробелом."""
    if isinstance(значение, str):
        return _НЕДОПУСТИМЫЕ.sub(" ", значение)
    if isinstance(значение, (list, tuple)):
        return type(значение)(_очистить(x) for x in значение)
    if is_dataclass(значение):
        return replace(значение, **{п.name: _очистить(getattr(значение, п.name)) for п in fields(значение)})
    return значение


def сохранить_в_формате(о: Отчёт, путь: str | Path) -> Path:
    """Сохраняет отчёт в формате по расширению пути (ключи ФОРМАТЫ)."""
    путь = Path(путь)
    вид = путь.suffix.lstrip(".").lower()
    if вид not in ФОРМАТЫ:
        raise ValueError(f"Неизвестный формат отчёта: {путь.suffix or путь.name}")
    путь.parent.mkdir(parents=True, exist_ok=True)
    о = _очистить(о)
    if вид in ("md", "html"):
        путь.write_text((в_markdown if вид == "md" else в_html)(о), encoding="utf-8")
        return путь
    return {"docx": в_docx, "pdf": в_pdf, "xlsx": в_xlsx}[вид](о, путь)


def содержимое(о: Отчёт, вид: str) -> bytes:
    """Файл отчёта в памяти: для кнопок скачивания."""
    with tempfile.TemporaryDirectory() as временная:
        return сохранить_в_формате(о, Path(временная) / f"report.{вид}").read_bytes()


# ---------- HTML ----------
_СТИЛИ = """
body{font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;max-width:52rem;margin:0 auto;
     padding:1rem;line-height:1.5;color:#1a1a1a;background:#fff;overflow-wrap:break-word}
h1{font-size:1.5rem;text-align:center}
h2{font-size:1.25rem;border-bottom:1px solid #ccc;margin-top:2rem}
h3{font-size:1.05rem}
.date{text-align:center}
.warning{color:#9c5700;font-style:italic}
blockquote{margin:.3rem 0;padding:0 .8rem;border-left:3px solid #ccc;font-style:italic}
.table{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.9rem}
th,td{border:1px solid #999;padding:.25rem .4rem;text-align:left;vertical-align:top;overflow-wrap:normal}
footer{margin-top:2rem;font-style:italic;color:#555}
@media print{
  body{max-width:none;padding:0;font-size:11pt}
  h2,h3{break-after:avoid}
  blockquote,tr{break-inside:avoid}
  .table{overflow:visible}
  table{font-size:9pt}
}
"""


def в_html(о: Отчёт) -> str:
    """Один самодостаточный HTML-файл без внешних ресурсов и скриптов."""
    э = html.escape
    тело: list[str] = []
    в_списке = False
    for вид, *данные in блоки(о):
        if (вид == "item") != в_списке:
            тело.append("<ul>" if вид == "item" else "</ul>")
            в_списке = вид == "item"
        if вид == "title":
            тело.append(f"<h1>{э(данные[0])}</h1>")
        elif вид in ("date", "warning"):
            тело.append(f'<p class="{вид}">{э(данные[0])}</p>')
        elif вид in ("h1", "h2"):
            тег = "h2" if вид == "h1" else "h3"
            тело.append(f"<{тег}>{э(данные[0])}</{тег}>")
        elif вид == "p":
            тело.append(f"<p>{э(данные[0])}</p>")
        elif вид == "item":
            жирное, текст = данные
            тело.append(f"<li>{f'<strong>{э(жирное)}</strong>' if жирное else ''}{э(текст)}</li>")
        elif вид == "fields":
            тело.append("<p>" + "<br>".join(f"<strong>{э(п)}:</strong> {э(з)}" for п, з in данные[0]) + "</p>")
        elif вид == "quotes":
            тело += [f"<blockquote>«{э(ц)}»</blockquote>" for ц in данные[0]]
        elif вид == "table":
            шапка, строки = данные
            тело.append('<div class="table"><table><thead><tr>' + "".join(f"<th>{э(я)}</th>" for я in шапка)
                        + "</tr></thead><tbody>")
            тело += ["<tr>" + "".join(f"<td>{э(я)}</td>" for я in строка) + "</tr>" for строка in строки]
            тело.append("</tbody></table></div>")
        elif вид == "footer":
            тело.append(f"<footer>{э(данные[0])}</footer>")
    return ("<!DOCTYPE html>\n<html lang=\"ru\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'\">\n"
            f"<title>{э(f'Отчёт по отзывам: {о.product}')}</title>\n<style>{_СТИЛИ}</style>\n</head>\n<body>\n"
            + "\n".join(тело) + "\n</body>\n</html>\n")


# ---------- PDF ----------
def _зарегистрировать_шрифты() -> None:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    if "DejaVu-Bold" in pdfmetrics.getRegisteredFontNames():
        return
    pdfmetrics.registerFont(TTFont("DejaVu", ПАПКА_ШРИФТОВ / "DejaVuSans.ttf"))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", ПАПКА_ШРИФТОВ / "DejaVuSans-Bold.ttf"))
    # курсивных начертаний в пакете нет: вместо них обычные
    pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold",
                                  italic="DejaVu", boldItalic="DejaVu-Bold")


def в_pdf(о: Отчёт, путь: str | Path) -> Path:
    """Сохраняет отчёт в PDF (A4). Нужна библиотека reportlab; шрифты встраиваются в файл."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.pdfbase.pdfmetrics import getFont
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Table, TableStyle

    _зарегистрировать_шрифты()
    есть_в_шрифте = getFont("DejaVu").face.charToGlyph.keys() & getFont("DejaVu-Bold").face.charToGlyph.keys()

    def стиль(имя: str, **параметры) -> ParagraphStyle:
        return ParagraphStyle(имя, **{"fontName": "DejaVu", "fontSize": 10, "leading": 14,
                                      "spaceAfter": 4, **параметры})

    обычный = стиль("p")
    стили = {
        "title": стиль("title", fontName="DejaVu-Bold", fontSize=16, leading=21, alignment=TA_CENTER),
        "date": стиль("date", alignment=TA_CENTER),
        "warning": стиль("warning", textColor=colors.HexColor("#9C5700")),
        "h1": стиль("h1", fontName="DejaVu-Bold", fontSize=13, leading=17, spaceBefore=10, spaceAfter=6,
                    keepWithNext=True),
        "h2": стиль("h2", fontName="DejaVu-Bold", fontSize=11, leading=15, spaceBefore=6, keepWithNext=True),
        "p": обычный,
        "item": стиль("item", leftIndent=14, bulletIndent=3, spaceAfter=2),
        "quote": стиль("quote", leftIndent=14, textColor=colors.HexColor("#444444"), spaceAfter=2),
        "cell": стиль("cell", fontSize=8, leading=10, spaceAfter=0),
        "head": стиль("head", fontName="DejaVu-Bold", fontSize=8, leading=10, spaceAfter=0),
        "footer": стиль("footer", fontSize=9, spaceBefore=14, textColor=colors.HexColor("#555555")),
    }

    def абзац(разметка: str, вид: str, **параметры):
        return Paragraph(разметка, стили[вид], **параметры)

    def т(текст: str) -> str:
        """Текст без разметки reportlab: <, >, & не должны читаться как теги.

        Символы, которых нет в обоих начертаниях (многие эмодзи), убираются: иначе вместо них пустые квадраты.
        """
        текст = "".join(с for с in _НЕДОПУСТИМЫЕ.sub(" ", str(текст)) if с == "\n" or ord(с) in есть_в_шрифте)
        return экранировать_разметку(текст).replace("\n", "<br/>")

    поток = []
    for вид, *данные in блоки(о):
        if вид == "item":
            жирное, текст = данные
            поток.append(абзац((f"<b>{т(жирное)}</b>" if жирное else "") + т(текст), "item", bulletText="•"))
        elif вид == "fields":
            поток.append(абзац("<br/>".join(f"<b>{т(п)}:</b> {т(з)}" for п, з in данные[0]), "p"))
        elif вид == "quotes":
            поток += [абзац(f"«{т(ц)}»", "quote") for ц in данные[0]]
        elif вид == "table":
            шапка, строки = данные
            таблица = Table([[абзац(т(я), "head") for я in шапка]]
                            + [[абзац(т(я), "cell") for я in строка] for строка in строки],
                            colWidths=[4.6 * cm] + [2.05 * cm] * (len(шапка) - 1),
                            repeatRows=1, splitInRow=1)
            таблица.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                                         ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            поток.append(таблица)
        else:
            поток.append(абзац(т(данные[0]), вид))

    путь = Path(путь)
    путь.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(путь), pagesize=A4, leftMargin=2 * cm, rightMargin=1.5 * cm, topMargin=1.5 * cm,
                      bottomMargin=1.5 * cm, title=_НЕДОПУСТИМЫЕ.sub(" ", f"Отчёт по отзывам: {о.product}")
                      ).build(поток)
    return путь


# ---------- XLSX ----------
_КАК_ФОРМУЛА = ("=", "+", "-", "@")
_МАКС_В_ЯЧЕЙКЕ = 32767                                       # предел Excel
ПРОЦЕНТЫ, ПРИОРИТЕТ, ОЦЕНКА = "0%", "0.0000", "0.00"


def _лист(книга, название: str, шапка: list[str], ширины: list[int], строки: list[list],
          форматы: dict[int, str] | None = None, пусто: str = "") -> None:
    """Лист с закреплённой шапкой. форматы: номер колонки (с 0) -> числовой формат Excel."""
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter

    лист = книга.create_sheet(название)
    for r, строка in enumerate([шапка, *(строки or ([[пусто]] if пусто else []))], 1):
        for c, значение in enumerate(строка, 1):
            ячейка = лист.cell(row=r, column=c)
            if isinstance(значение, str):
                значение = _НЕДОПУСТИМЫЕ.sub(" ", значение)[:_МАКС_В_ЯЧЕЙКЕ]
                ячейка.value = значение
                ячейка.data_type = "s"          # «=...» остаётся текстом, а не формулой
                if значение.startswith(_КАК_ФОРМУЛА):
                    ячейка.quotePrefix = True   # и не станет формулой после правки в Excel
            else:
                ячейка.value = значение
                if форматы and c - 1 in форматы:
                    ячейка.number_format = форматы[c - 1]
            ячейка.alignment = Alignment(wrap_text=True, vertical="top")
            if r == 1:
                ячейка.font = Font(bold=True)
    for номер, ширина in enumerate(ширины, 1):
        лист.column_dimensions[get_column_letter(номер)].width = ширина
    лист.freeze_panes = "A2"


def _цитаты(цитаты: list[str]) -> str:
    return "\n".join(f"«{ц}»" for ц in цитаты)


def в_xlsx(о: Отчёт, путь: str | Path) -> Path:
    """Сохраняет отчёт в XLSX: по листу на раздел. Числа остаются числами."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment

    книга = Workbook()
    книга.remove(книга.active)

    сводка = [["Товар", о.product], ["Дата", f"{о.created:%d.%m.%Y}"], ["Отзывов в анализе", о.reviews],
              ["Подозрительных отзывов", о.suspicious], ["Проблем", len(о.problems)],
              ["Рекомендаций", len(о.recommendations)], ["Сильных сторон", len(о.strengths)]]
    if о.problems:
        сводка += [["Самая частая проблема", о.problems[0].title],
                   ["Доля отзывов с этой проблемой", о.problems[0].coverage]]
    if о.recommendations:
        сводка.append(["Первое, что стоит сделать", о.recommendations[0].action])
    if о.strengths:
        сводка.append(["Сильные стороны", ", ".join(с.attribute for с in о.strengths)])
    сводка += [["Предупреждение", п] for п in о.warnings]
    if о.rejected:
        сводка.append(["Лист «Отклонённые»", ПРО_ОТКЛОНЁННЫЕ])
    сводка.append(["Примечание", ПОДВАЛ])
    _лист(книга, "Сводка", ["Показатель", "Значение"], [32, 80], сводка)
    for строка in книга["Сводка"].iter_rows(min_row=2):
        строка[1].alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)  # числа рядом с подписями
        if строка[0].value == "Доля отзывов с этой проблемой":
            строка[1].number_format = ПРОЦЕНТЫ

    _лист(книга, "Рекомендации",
          ["№", "Действие", "Проблема", "Характеристика", "Охват", "Тип", "Сложность", "Приоритет",
           "Доля негатива", "Обоснование", "Ожидаемый эффект", "Из отзывов"],
          [5, 45, 28, 20, 9, 18, 15, 13, 11, 40, 30, 50],
          [[i, р.action, р.problem, р.attribute, р.coverage, р.type, СЛОЖНОСТЬ.get(р.effort, р.effort),
            р.priority, "нет данных" if р.negative_share is None else р.negative_share,
            р.rationale, р.expected_effect, _цитаты(р.quotes)] for i, р in enumerate(о.recommendations, 1)],
          {4: ПРОЦЕНТЫ, 7: ПРИОРИТЕТ, 8: ПРОЦЕНТЫ}, НЕТ_РЕКОМЕНДАЦИЙ)

    _лист(книга, "Проблемы",
          ["№", "Проблема", "Характеристика", "Отзывов", "Охват", "Есть рекомендация", "Из отзывов"],
          [5, 40, 22, 12, 9, 22, 70],
          [[i, п.title, п.attribute, п.reviews, п.coverage, "да" if п.has_recommendation else "нет",
            _цитаты(п.quotes)] for i, п in enumerate(о.problems, 1)],
          {4: ПРОЦЕНТЫ}, НЕТ_ПРОБЛЕМ)

    _лист(книга, "Характеристики",
          ["Характеристика", "Упоминаний", "Охват", "Позитив", "Негатив", "Доля негатива", "Средняя оценка"],
          [28, 17, 10, 12, 12, 17, 18],
          [[х.attribute, х.mentions, х.coverage, х.positive, х.negative, х.negative_share, х.mean_rating]
           for х in по_упоминаниям(о)],
          {2: ПРОЦЕНТЫ, 5: ПРОЦЕНТЫ, 6: ОЦЕНКА}, "Нет данных о характеристиках.")

    _лист(книга, "Сильные стороны",
          ["Характеристика", "Охват", "Доля положительных", "Для карточки товара", "Из отзывов"],
          [28, 10, 20, 60, 50],
          [[с.attribute, с.coverage, с.positive_share, с.card_tip, _цитаты(с.quotes) if с.card_tip else ""]
           for с in о.strengths],
          {1: ПРОЦЕНТЫ, 2: ПРОЦЕНТЫ}, НЕТ_СИЛЬНЫХ)

    _лист(книга, "Отклонённые", ["Проблема", "Действие", "Причина"], [35, 55, 60],
          [list(строка) for строка in о.rejected], пусто="Отклонённых рекомендаций нет.")
    путь = Path(путь)
    путь.parent.mkdir(parents=True, exist_ok=True)
    книга.save(путь)
    return путь
