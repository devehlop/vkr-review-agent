"""Раздел «Таблица критериев» в интерфейсе, на заглушке модели."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from review_agent import app_criteria, app_support  # noqa: E402
from review_agent.pipeline import criteria as крит  # noqa: E402
from tests.scripted_model import ScriptedLLMClient  # noqa: E402

СКРИПТ = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")


@pytest.fixture
def модель(monkeypatch, tmp_path):
    модель = ScriptedLLMClient()
    пример = Path(СКРИПТ).parent.parent / "data" / "synthetic_reviews.csv"
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / пример.name).write_bytes(пример.read_bytes())
    monkeypatch.setattr(app_support, "создать_клиента", lambda *a: модель)
    monkeypatch.setattr(app_support, "КОРЕНЬ", tmp_path)          # пример и кэш — во временной папке
    monkeypatch.setattr(app_support, "ПАПКА_ПРОГОНОВ", tmp_path / "runs")
    monkeypatch.setattr(крит, "ПАПКА_КРИТЕРИЕВ", tmp_path / "criteria")
    monkeypatch.setattr(app_support, "создать_эмбеддер", lambda *a: __import__(
        "review_agent.llm.embeddings", fromlist=["FakeEmbedder"]).FakeEmbedder())
    return модель


def кнопка(at, название):
    return next(к for к in at.button if к.label == название)


def открыть(вид: str) -> AppTest:
    at = AppTest.from_file(СКРИПТ, default_timeout=60).run()
    at.sidebar.selectbox[0].set_value(app_criteria.ВАРИАНТ).run()
    at.text_input(key="вид_товара").set_value(вид).run()
    return at


def test_составить_сохранить_и_запустить_анализ(модель, tmp_path):
    at = открыть("куртка")                     # без отзывов модель не вызвать
    assert not at.exception and кнопка(at, "Составить нейросетью").disabled

    at = AppTest.from_file(СКРИПТ, default_timeout=60)
    at.run()
    at.checkbox(key="new_example").check().run()
    assert at.text_input(key="new_product_example").value == "Куртка"      # подставлено само
    at.sidebar.selectbox[0].set_value(app_criteria.ВАРИАНТ).run()
    at.text_input(key="вид_товара").set_value("Куртка").run()
    assert кнопка(at, "Запустить анализ").disabled and модель.шаги == []

    кнопка(at, "Составить нейросетью").click().run()
    at.run()
    at.sidebar.checkbox[0].uncheck().run()           # любое действие не зовёт модель повторно
    assert not at.exception and модель.шаги == ["criteria"]
    assert len(at.session_state["критерии"]["куртка"]["черновик"].criteria) == 6
    assert not (tmp_path / "criteria").exists()      # без «Сохранить» файла нет

    кнопка(at, "Сохранить").click().run()
    assert (tmp_path / "criteria" / "куртка.json").is_file() and at.success

    кнопка(at, "Запустить анализ").click().run()
    assert not at.exception and "результат" in at.session_state
    assert "taxonomy" not in модель.шаги and модель.шаги.count("criteria") == 1


def test_сбой_модели_виден_в_интерфейсе(модель, monkeypatch):
    def сломанный(*a):
        raise RuntimeError("Не задан ключ")
    monkeypatch.setattr(app_support, "создать_клиента", сломанный)
    at = AppTest.from_file(СКРИПТ, default_timeout=60)
    at.run()
    at.checkbox(key="new_example").check().run()
    assert at.text_input(key="new_product_example").value == "Куртка"      # подставлено само
    at.sidebar.selectbox[0].set_value(app_criteria.ВАРИАНТ).run()
    at.text_input(key="вид_товара").set_value("куртка").run()
    кнопка(at, "Составить нейросетью").click().run()
    assert not at.exception and "Таблица не составлена" in at.error[0].value


def test_правки_не_теряются_после_переключения(модель, tmp_path):
    крит.ТаблицаКритериев("куртка", [крит.Критерий("Теплота")]).сохранить(tmp_path / "criteria")
    at = открыть("куртка")
    состояние = at.session_state["критерии"]["куртка"]
    состояние["черновик"] = крит.ТаблицаКритериев("куртка", [крит.Критерий("Капюшон")])
    at.sidebar.selectbox[0].set_value("Составит модель").run()      # редактор ушёл с экрана
    at.sidebar.selectbox[0].set_value(app_criteria.ВАРИАНТ).run()
    at.text_input(key="вид_товара").set_value("куртка").run()
    assert not at.exception
    assert [к.name for к in at.session_state["критерии"]["куртка"]["черновик"].criteria] == ["Капюшон"]
    assert модель.шаги == []


def test_сохранённая_таблица_не_считается_изменённой(модель, tmp_path):
    крит.ТаблицаКритериев("куртка", [крит.Критерий("Теплота", group=крит.ОБЩИЙ)]).сохранить(tmp_path / "criteria")
    at = открыть("КУРТКА")
    assert not at.exception and not any("не сохранена" in c.value for c in at.caption)
