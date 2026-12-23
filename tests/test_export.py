"""Тесты шага 12: отчёт в PDF, XLSX и HTML. LLM не нужна."""
import io
from html.parser import HTMLParser

import pytest
from openpyxl import load_workbook

from review_agent.report.export import ФОРМАТЫ, содержимое, сохранить_в_формате, в_html, в_pdf, в_xlsx
from tests.test_report import ПРОБЛЕМЫ, ХАРАКТЕРИСТИКИ, отчёт, приоритетная


def пустой():
    return отчёт(проблемы=[], приоритеты={}, рекомендации=None, характеристики=[])


def опасный():
    """Тексты отзывов и модели с разметкой, формулами и служебными символами."""
    приоритеты = {"prioritized": [{**приоритетная("=HYPERLINK(\"http://x\",\"жми\")", "Маломерит", "Размер", 0.2)}],
                  "ungrounded": [{"problem": "+7 размер", "action": "-1", "reason": "@SUM(A1)"}]}
    приоритеты["prioritized"][0]["recommendation"]["quotes"] = ["<script>alert(1)</script> & <b>жирно", "a\x0bb"]
    return отчёт(товар="<img src=x onerror=alert(1)>", приоритеты=приоритеты)


def текст_pdf(путь) -> str:
    pypdf = pytest.importorskip("pypdf")
    return " ".join(" ".join(с.extract_text() for с in pypdf.PdfReader(путь).pages).split())


class Разбор(HTMLParser):
    def __init__(self, текст: str):
        super().__init__()
        self.теги, self.атрибуты, self.куски = [], [], []
        self.feed(текст)

    def handle_starttag(self, тег, атрибуты):
        self.теги.append(тег)
        self.атрибуты += [имя for имя, _ in атрибуты]

    def handle_data(self, данные):
        self.куски.append(данные)


def test_pdf(tmp_path):
    текст = текст_pdf(в_pdf(отчёт(), tmp_path / "папка" / "отчёт.pdf"))
    for ожидаемое in ("Отчёт по отзывам: Куртка", "Дата: 23.11.2026",
                      "1. Указать в карточке, что модель маломерит", "Приоритет: 0.1600 (доля негатива 80 %)",
                      "«Маломерит на размер»", "Упаковка: 4 отзывов (10 %). Рекомендация не получена",
                      "Для карточки товара:", "«ткань мягкая»", "Характеристика", "Выдумка",
                      "Решение о действиях принимает продавец."):
        assert ожидаемое in текст


def test_pdf_шрифты_встроены(tmp_path):
    pypdf = pytest.importorskip("pypdf")
    читатель = pypdf.PdfReader(в_pdf(отчёт(), tmp_path / "r.pdf"))
    шрифты = [ш.get_object() for с in читатель.pages for ш in с["/Resources"]["/Font"].values()]
    dejavu = [ш for ш in шрифты if "DejaVu" in ш["/BaseFont"]]
    assert dejavu and all("/FontFile2" in ш["/FontDescriptor"] for ш in dejavu)


def test_pdf_разметка_и_длинные_тексты(tmp_path):
    текст = текст_pdf(в_pdf(опасный(), tmp_path / "r.pdf"))
    assert "<script>alert(1)</script> & <b>жирно" in текст and "<img src=x" in текст
    # очень длинные тексты, в том числе слова без пробелов и ячейка таблицы выше страницы
    длинный = отчёт(проблемы=[{**ПРОБЛЕМЫ[0], "quotes": ["о" * 3000, "слово " * 2000]}],
                    характеристики=[type(ХАРАКТЕРИСТИКИ[0])("очень длинное название " * 400,
                                                             5, 0.1, 1, 4, 0, 0.8, None)])
    текст = текст_pdf(в_pdf(длинный, tmp_path / "long.pdf"))
    assert текст.count("о" * 20) and "Решение о действиях принимает продавец." in текст


def test_xlsx(tmp_path):
    книга = load_workbook(в_xlsx(отчёт(), tmp_path / "r.xlsx"))
    assert книга.sheetnames == ["Сводка", "Рекомендации", "Проблемы", "Характеристики",
                                "Сильные стороны", "Отклонённые"]
    assert all(л.freeze_panes == "A2" for л in книга)
    assert all(я.alignment.wrap_text for л in книга for строка in л.iter_rows() for я in строка)
    сводка = {с[0]: с[1] for с in книга["Сводка"].iter_rows(values_only=True)}
    assert сводка["Товар"] == "Куртка" and сводка["Отзывов в анализе"] == 40
    assert сводка["Доля отзывов с этой проблемой"] == 0.2

    р = книга["Рекомендации"]
    assert р["B2"].value == "Указать в карточке, что модель маломерит"
    assert (р["E2"].value, р["E2"].number_format) == (0.2, "0%")
    assert (р["H2"].value, р["I2"].value, р["I2"].number_format) == (0.16, 0.8, "0%")
    assert р["L2"].value == "«Маломерит на размер»" and р.column_dimensions["B"].width == 45
    assert книга["Проблемы"]["D2"].value == 8 and книга["Проблемы"]["F3"].value == "нет"

    х = книга["Характеристики"]
    assert [я.value for я in х["A"]][1:] == ["Ткань", "Размер", "Упаковка", "Цвет"]
    assert [я.value for я in х[2]] == ["Ткань", 12, 0.3, 11, 1, 0.083, 4.8]
    assert х["F2"].number_format == "0%" and х["G4"].value is None      # нет средней оценки
    assert книга["Сильные стороны"]["D2"].value == "Написать в описании, что ткань мягкая"
    assert книга["Отклонённые"].max_row == 3


def test_xlsx_без_формул(tmp_path):
    путь = в_xlsx(опасный(), tmp_path / "r.xlsx")
    книга = load_workbook(путь)
    ячейки = [я for л in книга for строка in л.iter_rows() for я in строка]
    assert not any(я.data_type == "f" for я in ячейки)
    р = книга["Рекомендации"]["B2"]
    assert р.value == "=HYPERLINK(\"http://x\",\"жми\")" and р.data_type == "s" and р.quotePrefix
    assert [я.value for я in книга["Отклонённые"][3]] == ["+7 размер", "-1", "нет опоры на отзывы: @SUM(A1)"]
    assert "a b" in книга["Рекомендации"]["L2"].value                    # служебный символ заменён
    import zipfile
    with zipfile.ZipFile(путь) as архив:
        assert not any(b"<f>" in архив.read(и) for и in архив.namelist() if "worksheets" in и)


def test_html():
    страница = в_html(отчёт())
    р = Разбор(страница)
    текст = " ".join(р.куски)
    for ожидаемое in ("Отчёт по отзывам: Куртка", "1. Указать в карточке, что модель маломерит",
                      "«Маломерит на размер»", "Для карточки товара:", "[Маломерит] Выдумка"):
        assert ожидаемое in текст
    assert р.теги.count("table") == 1 and р.теги.count("tr") == 1 + len(ХАРАКТЕРИСТИКИ)
    assert р.теги.count("ul") == страница.count("</ul>") > 0
    assert 'name="viewport"' in страница and "@media print" in страница
    assert not {"script", "link", "img", "iframe"} & set(р.теги) and not {"src", "href"} & set(р.атрибуты)
    assert "http://" not in страница and "https://" not in страница and "url(" not in страница


def test_html_экранирование():
    страница = в_html(опасный())
    р = Разбор(страница)
    assert not {"script", "img", "b"} & set(р.теги)
    assert "&lt;script&gt;alert(1)&lt;/script&gt; &amp; &lt;b&gt;жирно" in страница
    assert "<title>Отчёт по отзывам: &lt;img src=x onerror=alert(1)&gt;</title>" in страница


def test_пустой_отчёт(tmp_path):
    ожидаемые = ("Рекомендаций, прошедших проверку, нет.", "Повторяющихся проблем не найдено.")
    страница = в_html(пустой())
    pdf = текст_pdf(в_pdf(пустой(), tmp_path / "r.pdf"))
    for текст in (страница, pdf):
        assert all(о in текст for о in ожидаемые) and "Не выявлены." in текст
        assert "Характеристики" not in текст and "отклонённые" not in текст
    книга = load_workbook(в_xlsx(пустой(), tmp_path / "r.xlsx"))
    assert книга["Рекомендации"]["A2"].value == ожидаемые[0] and книга["Проблемы"]["A2"].value == ожидаемые[1]
    assert книга["Характеристики"].max_row == 2 and книга["Отклонённые"]["A2"].value


def test_все_форматы(tmp_path):
    assert list(ФОРМАТЫ) == ["docx", "pdf", "xlsx", "html", "md"]
    начала = {"docx": b"PK", "pdf": b"%PDF", "xlsx": b"PK", "html": b"<!DOCTYPE html>", "md": "# Отчёт".encode()}
    for вид in ФОРМАТЫ:
        assert содержимое(отчёт(), вид).startswith(начала[вид])
        assert сохранить_в_формате(отчёт(), tmp_path / "а" / f"r.{вид}").is_file()
    with pytest.raises(ValueError, match="Неизвестный формат"):
        сохранить_в_формате(отчёт(), tmp_path / "r.rtf")


def test_недопустимые_символы_и_эмодзи(tmp_path):
    плохой = отчёт(товар="Ку\x0bртка \ud83d \ufffe 🧥👍🏻")
    for вид in ФОРМАТЫ:
        assert содержимое(плохой, вид)
    assert "Ку ртка" in содержимое(плохой, "md").decode() and "🧥" in содержимое(плохой, "html").decode()
    pytest.importorskip("pypdf")
    import pypdf
    читатель = pypdf.PdfReader(сохранить_в_формате(плохой, tmp_path / "r.pdf"))
    # в шрифте нет этих эмодзи: в заголовке после них ничего не остаётся
    assert читатель.pages[0].extract_text().splitlines()[0].strip() == "Отчёт по отзывам: Ку ртка"


def test_сбой_одного_формата_не_мешает_остальным(tmp_path, monkeypatch):
    from review_agent.pipeline import run_all
    from tests.test_suspicious import прогон

    def сломан(о, путь):
        if путь.suffix == ".pdf":
            raise ImportError("нет reportlab")
        return сохранить_в_формате(о, путь)

    monkeypatch.setattr(run_all, "сохранить_в_формате", сломан)
    итог, _, _ = прогон()
    папка = run_all.сохранить(итог, tmp_path)
    assert not (папка / "report.pdf").exists() and (папка / "report.md").exists()
    assert итог.errors[-1] == ("export", "pdf: ImportError: нет reportlab")
