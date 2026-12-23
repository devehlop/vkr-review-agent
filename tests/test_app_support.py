"""Тесты вспомогательных функций веб-интерфейса."""
import os
from datetime import datetime

from review_agent import app_support as п


def test_папка_прогона_безопасное_имя():
    папка = п.папка_нового_прогона("Куртка «Зима» / 2026", datetime(2026, 11, 23, 9, 5))
    assert папка.parent == п.ПАПКА_ПРОГОНОВ and папка.name == "2026-11-23_09-05_Куртка_Зима_2026"
    assert п.папка_нового_прогона("///", datetime(2026, 1, 2, 3, 4)).name == "2026-01-02_03-04_товар"


def test_сохранить_загруженный():
    путь = п.сохранить_загруженный("id,Отзыв\n1,Хорошо\n".encode(), "../../выгрузка.csv")
    assert путь.name == "выгрузка.csv" and путь.read_text(encoding="utf-8").startswith("id,Отзыв")


def test_папки_с_результатами(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    for имя in ("issues.json", "aggregate.csv"):
        (tmp_path / "a" / имя).write_text("[]", encoding="utf-8")
    (tmp_path / "b" / "issues.json").write_text("[]", encoding="utf-8")   # нет aggregate.csv
    assert п.папки_с_результатами(tmp_path, tmp_path / "нет") == [tmp_path / "a"]


def test_ключ_задан(monkeypatch):
    monkeypatch.delenv("GIGACHAT_CREDENTIALS", raising=False)
    assert not п.ключ_задан()
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "x")
    assert п.ключ_задан() and os.environ["GIGACHAT_CREDENTIALS"] == "x"


def test_временная_копия_удаляется_а_чужой_файл_нет(tmp_path):
    путь = п.сохранить_загруженный(b"id", "a.csv")
    п.удалить_временный(путь)
    assert not путь.exists() and not путь.parent.exists()
    свой = tmp_path / "b.csv"
    свой.write_bytes(b"id")
    п.удалить_временный(свой)
    assert свой.exists()


def test_почему_нет_рекомендаций():
    почему = п.почему_нет_рекомендаций
    assert "Новый анализ" in почему(None) and "Журнал" in почему(None, True)
    с = {"problems": 0, "generator_failed": 0, "without_quotes": 0, "rejected": 0}
    assert "проблем не найдено" in почему(с)
    текст = почему({**с, "problems": 3, "generator_failed": 1, "without_quotes": 2, "rejected": 4}, False, 5)
    assert all(ч in текст for ч in ("не ответила: 1", "цитат: 2", "критик: 4", "отзывы: 5"))


def test_название_примера_подставляется_и_причина_видна():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(п.КОРЕНЬ / "app" / "streamlit_app.py"), default_timeout=30).run()
    at.sidebar.radio[0].set_value("Открыть результаты").run()
    at.checkbox[0].check().run()
    assert next(в for в in at.text_input if в.label == "Название товара").value == "Куртка"
    next(к for к in at.button if к.label == "Открыть").click().run()
    assert not at.exception and any("recommendations.json" in и.value for и in at.info)
