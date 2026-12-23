"""Полный прогон конвейера на заглушке модели: шаги 2–12, сохранение и повторное открытие."""
import json

from docx import Document

from review_agent.ingest.loader import Отзыв
from review_agent.llm.embeddings import FakeEmbedder
from review_agent.llm.gateway import LLMGateway
from review_agent.pipeline.run_all import открыть_сохранённое, запустить_анализ, сохранить
from review_agent.report.build import прочитать_агрегат
from review_agent.report.render import в_markdown
from tests.scripted_model import ScriptedLLMClient


def отзывы() -> list[Отзыв]:
    тексты = (["Молния заедает с первого дня"] * 0
              + [f"Молния заедает, покупка номер {i}" for i in range(5)]
              + [f"Сильно маломерит, заказ {i}" for i in range(4)]
              + [f"Очень тёплая куртка, носим {i} неделю" for i in range(8)]
              + ["Пришла мятая коробка", "Всё понравилось"])
    свои = [Отзыв(f"r{i}", "Куртка", True, text=т, rating=2 if "Молни" in т else 5) for i, т in enumerate(тексты)]
    чужие = [Отзыв(f"c{i}", "Конкурент", False, text=f"Молния хорошая, тёплая куртка {i}") for i in range(3)]
    return свои + чужие


def прогон(сильных_сторон: int = 3, **параметры):
    модель = ScriptedLLMClient(**параметры)
    шаги = []
    итог = запустить_анализ(LLMGateway(модель), FakeEmbedder(), отзывы(), товар="Куртка",
                            категория="верхняя одежда", сильных_сторон=сильных_сторон, шаг=шаги.append)
    return итог, модель, шаги


def test_полный_прогон():
    итог, модель, шаги = прогон()
    assert шаги[0] == "Предобработка отзывов" and шаги[-1] == "Отчёт"
    assert модель.шаги[0] == "taxonomy" and "critic" in модель.шаги
    assert [п.attribute for п in итог.problems] == ["Фурнитура", "Размер и посадка"]
    assert итог.problems[0].reviews == 5 and итог.problems[0].coverage == 5 / 19   # только свои отзывы
    assert len(итог.prioritized) == 2 and итог.ungrounded == []
    отчёт = итог.report
    assert отчёт.reviews == 19 and [с.attribute for с in отчёт.strengths] == ["Материал"]
    assert отчёт.recommendations[0].problem == "Жалобы: фурнитура"
    assert итог.stats["llm"]["calls"] == len(модель.шаги)
    # совет для карточки по сильной стороне прошёл критика и попал в отчёт
    assert модель.шаги.count("strength") == 1 and len(итог.strengths.accepted) == 1
    assert отчёт.strengths[0].card_tip.startswith("Написать в заголовке") and отчёт.strengths[0].quotes
    assert "Советы для карточки по сильным сторонам (модель)" in шаги


def test_прогон_без_сильных_сторон():
    итог, модель, _ = прогон(сильных_сторон=0)
    assert "strength" not in модель.шаги and итог.strengths is None
    # сама сильная сторона в отчёте остаётся (её видно по агрегату), только без совета
    assert [с.attribute for с in итог.report.strengths] == ["Материал"] and итог.report.strengths[0].card_tip == ""


def test_прогон_с_отклоняющим_критиком():
    итог, _, _ = прогон(оценка_критика=2)
    assert итог.prioritized == [] and len(итог.recommendations.rejected) == 2
    assert "Рекомендаций, прошедших проверку, нет." in в_markdown(итог.report)
    assert all("критик" in причина for _, _, причина in итог.report.rejected)


def test_сохранение_и_повторное_открытие(tmp_path):
    итог, _, _ = прогон()
    папка = сохранить(итог, tmp_path / "прогон")
    имена = {п.name for п in папка.iterdir()}
    assert {"taxonomy.json", "mentions.json", "aggregate.csv", "issues.json", "recommendations.json",
            "prioritized.json", "report.md", "report.docx", "report.pdf", "report.xlsx", "report.html"} <= имена
    assert "Жалобы: фурнитура" in "\n".join(п.text for п in Document(папка / "report.docx").paragraphs)
    сохранённые = json.loads((папка / "recommendations.json").read_text(encoding="utf-8"))
    assert сохранённые["strengths"]["accepted"][0]["recommendation"]["kind"] == "strength"

    # повторное открытие без модели: шаги 10–11 пересчитываются из сохранённых файлов
    повторно = открыть_сохранённое(
        отзывы(), товар="Куртка",
        проблемы=json.loads((папка / "issues.json").read_text(encoding="utf-8")),
        агрегат=прочитать_агрегат(папка / "aggregate.csv", "Куртка"),
        рекомендации=json.loads((папка / "recommendations.json").read_text(encoding="utf-8")))
    assert [р.action for р in повторно.recommendations] == [р.action for р in итог.report.recommendations]
    assert [п.title for п in повторно.problems] == [п.title for п in итог.report.problems]
    assert [с.card_tip for с in повторно.strengths] == [с.card_tip for с in итог.report.strengths]


def test_открытие_без_рекомендаций(tmp_path):
    итог, _, _ = прогон()
    папка = сохранить(итог, tmp_path)
    отчёт = открыть_сохранённое(отзывы(), товар="Куртка",
                                проблемы=json.loads((папка / "issues.json").read_text(encoding="utf-8")),
                                агрегат=прочитать_агрегат(папка / "aggregate.csv", "Куртка"))
    assert отчёт.recommendations == [] and len(отчёт.problems) == 2


def test_контакты_не_попадают_в_модель_и_файлы(tmp_path):
    секреты = ["89000000000", "buyer@example.com", "t.me/some_buyer"]
    с_контактами = отзывы()
    for о in с_контактами:
        о.text += " Пишите: " + ", ".join(секреты)

    class Записывающая(ScriptedLLMClient):
        запросы = []

        def chat(self, messages, **параметры):
            self.запросы.extend(м.content for м in messages)
            return super().chat(messages, **параметры)

    база = tmp_path / "llm.sqlite"
    итог = запустить_анализ(LLMGateway(Записывающая(), db_path=str(база)), FakeEmbedder(), с_контактами,
                            товар="Куртка", категория="верхняя одежда")
    папка = сохранить(итог, tmp_path / "run")
    assert Записывающая.запросы and итог.problems and итог.preprocess["contacts_hidden"] > 0
    документ = "\n".join(а.text for а in Document(папка / "report.docx").paragraphs)
    файлы = [ф.read_bytes().decode("utf-8", "ignore") for ф in [база, *папка.iterdir()] if ф.suffix != ".docx"]
    for секрет in секреты:
        assert not any(секрет in т for т in [*Записывающая.запросы, *файлы, документ])
