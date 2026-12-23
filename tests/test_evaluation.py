"""Оценка качества: маленькие примеры, посчитанные вручную."""
import csv
import importlib.util
import json
import shutil
from pathlib import Path

import openpyxl
import pytest

from review_agent.evaluation import annotation, baseline, metrics, report
from review_agent.evaluation.predict import свести_тональности
from review_agent.llm.base import FakeLLMClient

КОРЕНЬ = Path(__file__).resolve().parent.parent
АТРИБУТЫ = annotation.загрузить_атрибуты(КОРЕНЬ / "eval" / "taxonomy_clothing_v1.json")
КОДЫ = [а.code for а in АТРИБУТЫ]

# Эталон: 5 пар. Предсказано: 5 пар, из них 4 верных (size@1, fabric@1, look@2, price@3).
# Лишняя: match@2. Пропущена: look@4.
ЭТАЛОН = {"1": {"size": -1, "fabric": 1}, "2": {"look": 1}, "3": {"price": 0},
          "4": {"look": -1}, "5": {}}
ПРЕД = {"1": {"size": -1, "fabric": -1}, "2": {"look": 1, "match": 0}, "3": {"price": 0},
        "4": {}, "чужое": {"size": 1}}


def test_метрики_аспектов():
    м = metrics.метрики_аспектов(ЭТАЛОН, ПРЕД, КОДЫ)
    # TP=4, FP=1, FN=1: precision = recall = F1 = 4/5
    assert (м["micro"]["tp"], м["micro"]["fp"], м["micro"]["fn"]) == (4, 1, 1)
    assert м["micro"]["precision"] == м["micro"]["recall"] == м["micro"]["f1"] == pytest.approx(0.8)
    # look: TP=1, FN=1: precision 1, recall 1/2, F1 = 2/3
    assert м["by_attribute"]["look"]["f1"] == pytest.approx(2 / 3)
    # match: в эталоне нет, назван один раз: precision 0, recall не определён, F1 0
    assert м["by_attribute"]["match"] == {"tp": 0, "fp": 1, "fn": 0, "precision": 0.0,
                                          "recall": None, "f1": 0.0}
    # delivery нет нигде: всё не определено, а не 0 и не 1
    d = м["by_attribute"]["delivery"]
    assert d["precision"] is d["recall"] is d["f1"] is None


def test_тональность_на_совпавших_парах():
    # Пары (эталон, модель): (-1,-1), (1,-1), (1,1), (0,0): accuracy = 3/4.
    # F1(-1): TP=1, FP=1 -> 2/3; F1(1): TP=1, FN=1 -> 2/3; F1(0) = 1; macro = 7/9
    с = metrics.метрики_тональности(ЭТАЛОН, ПРЕД)
    assert с["pairs"] == 4 and с["accuracy"] == pytest.approx(0.75)
    assert с["macro_f1"] == pytest.approx(7 / 9) and с["classes"] == [-1, 0, 1]
    # Строгий: тройки совпали у size, look@2, price: TP=3, FP=2, FN=2 -> F1 = 6/10
    assert metrics.строгие_метрики(ЭТАЛОН, ПРЕД)["f1"] == pytest.approx(0.6)


def test_нет_пар_значит_не_определено():
    с = metrics.метрики_тональности({"1": {"size": 1}}, {"1": {}})
    assert с["pairs"] == 0 and с["accuracy"] is None and с["macro_f1"] is None
    assert metrics.prf(0, 0, 0)["f1"] is None


def test_отсутствующий_класс_не_входит_в_macro():
    с = metrics.метрики_тональности({"1": {"size": 1}}, {"1": {"size": 1}})
    assert с["classes"] == [1] and с["macro_f1"] == 1.0


def test_каппа():
    # po = 3/4; pe = (2*1 + 2*3) / 16 = 1/2; каппа = (0,75 - 0,5) / 0,5 = 0,5
    assert metrics.каппа([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)
    assert metrics.каппа([1, 0], [1, 0]) == 1.0
    assert metrics.каппа([None, None], [None, None]) is None     # pe = 1
    assert metrics.каппа([], []) is None


def test_бутстреп_воспроизводим():
    а = metrics.бутстреп_f1(ЭТАЛОН, ПРЕД, повторов=200, seed=1)
    assert а == metrics.бутстреп_f1(ЭТАЛОН, ПРЕД, повторов=200, seed=1)
    assert 0 <= а["low"] <= 0.8 <= а["high"] <= 1
    идеально = metrics.бутстреп_f1({"1": {"size": 1}, "2": {"look": 1}},
                                   {"1": {"size": 1}, "2": {"look": 1}}, повторов=50)
    assert идеально["low"] == идеально["high"] == 1.0
    пусто = metrics.бутстреп_f1({"1": {}}, {}, повторов=10)
    assert пусто["low"] is None and пусто["undefined"] == 10


@pytest.mark.parametrize("значение,итог", [
    ("-1", -1), (" 1 ", 1), ("0", 0), ("−1", -1), (1, 1), (-1.0, -1), (0, 0), ("", None), (None, None)])
def test_допустимые_значения(значение, итог):
    assert annotation.разобрать_значение(значение) == итог


@pytest.mark.parametrize("значение", ["2", "+", "-", "да", 0.5, 2, True, "1;0"])
def test_недопустимые_значения(значение):
    with pytest.raises(ValueError):
        annotation.разобрать_значение(значение)


def записать_csv(путь, строки, *, разделитель=",", кодировка="utf-8", выборка="mini"):
    """строки: [(предложение, {код: значение})]."""
    with open(путь, "w", encoding=кодировка, newline="") as f:
        w = csv.writer(f, delimiter=разделитель)
        w.writerow(["id", "sentence", *КОДЫ])
        for i, (текст, отметки) in enumerate(строки, 1):
            w.writerow([f"{выборка}-{i:03d}", текст, *[отметки.get(к, "") for к in КОДЫ]])
    return путь


def test_ошибка_называет_строку_и_колонку(tmp_path):
    путь = записать_csv(tmp_path / "a.csv", [("а", {"size": "5"}), ("б", {"look": "плохо"})])
    with pytest.raises(annotation.ОшибкаРазметки) as e:
        annotation.прочитать(путь, АТРИБУТЫ)
    текст = str(e.value)
    assert "строка 2 (mini-001), колонка size" in текст and "'5'" in текст
    assert "строка 3 (mini-002), колонка look" in текст


def test_нет_колонки(tmp_path):
    путь = tmp_path / "a.csv"
    путь.write_text("id,sentence,size\n1,а,1\n", encoding="utf-8")
    with pytest.raises(annotation.ОшибкаРазметки, match="нет колонок: fabric"):
        annotation.прочитать(путь, АТРИБУТЫ)


def test_csv_из_русского_excel(tmp_path):
    путь = записать_csv(tmp_path / "a.csv", [("Маломерит", {"size": "-1"})],
                        разделитель=";", кодировка="cp1251")
    assert annotation.прочитать(путь, АТРИБУТЫ).отметки() == {"mini-001": {"size": -1}}


def test_заполненный_шаблон_xlsx(tmp_path):
    """Настоящий шаблон с двумя строками заголовков; отметки ставятся в копии."""
    путь = tmp_path / "mini.xlsx"
    shutil.copy(КОРЕНЬ / "data" / "annotation" / "mini.xlsx", путь)
    книга = openpyxl.load_workbook(путь)
    лист = книга.active
    лист.cell(3, 5).value = -1          # size
    лист.cell(4, 6).value = "1"         # fabric
    книга.save(путь)
    р = annotation.прочитать(путь, АТРИБУТЫ)
    assert len(р.строки) == 100 and р.с_отметками == 2 and р.строки[0].номер == 3
    assert р.строки[0].marks == {"size": -1} and р.строки[1].marks == {"fabric": 1}


@pytest.mark.parametrize("имя,размер", [("mini", 100), ("test", 300), ("fewshot", 30)])
@pytest.mark.parametrize("расширение", ["csv", "xlsx"])
def test_шаблоны_читаются(имя, размер, расширение):
    # только структура: заполнены выборки или нет, тест не зависит
    р = annotation.прочитать(КОРЕНЬ / "data" / "annotation" / f"{имя}.{расширение}", АТРИБУТЫ)
    assert len(р.строки) == размер


def test_неполная_разметка(tmp_path):
    р = annotation.прочитать(записать_csv(tmp_path / "a.csv", [("а", {}), ("б", {})]), АТРИБУТЫ)
    for подтверждено in (False, True):
        with pytest.raises(annotation.ОшибкаРазметки, match="Разметки нет"):
            annotation.проверить_полноту(р, подтверждено)
    р = annotation.прочитать(записать_csv(tmp_path / "b.csv", [("а", {"size": 1}), ("б", {})]), АТРИБУТЫ)
    with pytest.raises(annotation.ОшибкаРазметки, match="1 из 2, пустых 1"):
        annotation.проверить_полноту(р, False)
    assert "пустые строки считаются" in annotation.проверить_полноту(р, True)[0]


def test_выбор_между_csv_и_xlsx(tmp_path):
    def xlsx(значение):
        книга = openpyxl.Workbook()
        книга.active.append(["id", "sentence", *КОДЫ])
        книга.active.append(["mini-001", "а", значение])
        книга.save(tmp_path / "mini.xlsx")

    xlsx(None)
    записать_csv(tmp_path / "mini.csv", [("а", {"size": 1})])
    assert annotation.найти_выборку(tmp_path, "mini", АТРИБУТЫ).путь.suffix == ".csv"
    xlsx(-1)
    with pytest.raises(annotation.ОшибкаРазметки, match="различаются"):
        annotation.найти_выборку(tmp_path, "mini", АТРИБУТЫ)


def test_словарь():
    assert baseline.найти_атрибуты("Маломерит, ткань тонкая") == {"size", "fabric"}
    assert baseline.найти_атрибуты("Прислали не тот размер") == {"seller"}     # правило 5
    assert baseline.найти_атрибуты("Рекомендую") == {"overall"}
    assert baseline.найти_атрибуты("Рекомендую, швы ровные") == {"sewing"}     # правило 3
    assert baseline.найти_атрибуты("Заказывала маме") == set()


def test_сведение_тональностей():
    assert свести_тональности({1}) == 1 and свести_тональности({-1, 0}) == -1
    assert свести_тональности({-1, 1}) == 0 and свести_тональности({0}) == 0


def сводка(f1, macro):
    return {"aspects": {"micro": {"f1": f1}}, "sentiment": {"macro_f1": macro}}


def test_пороги():
    ids = [f"test-{i:03d}" for i in range(1, 301)]
    причина = report.почему_нельзя(ids, {"sentences_skipped": 6})      # ровно 2%
    assert причина == ""
    п = report.проверить_пороги(сводка(0.70, 0.74), сводка(0.70, None), причина)
    assert [x["status"] for x in п] == ["выполнено", "не выполнено", "не выполнено"]
    п = report.проверить_пороги(сводка(0.9, None), сводка(0.5, None), "")
    assert [x["status"] for x in п] == ["выполнено", "нельзя оценить", "выполнено"]
    for причина in (report.почему_нельзя(ids[:100], {"sentences_skipped": 0}),
                    report.почему_нельзя(ids, {"sentences_skipped": 7}),
                    report.почему_нельзя(ids, None)):
        п = report.проверить_пороги(сводка(0.9, 0.9), сводка(0.5, None), причина)
        assert {x["status"] for x in п} == {"нельзя оценить"}
        assert all(x["value"] is None for x in п)


def скрипт(имя):
    спец = importlib.util.spec_from_file_location(имя, КОРЕНЬ / "scripts" / f"{имя}.py")
    модуль = importlib.util.module_from_spec(спец)
    спец.loader.exec_module(модуль)
    return модуль


def запуск(tmp_path, *аргументы, клиент=None):
    return скрипт("run_eval").main(
        ["--data-dir", str(tmp_path), "--out-dir", str(tmp_path / "out"),
         "--db", str(tmp_path / "c.sqlite"), *аргументы], клиент=клиент)


def test_скрипт_без_разметки_не_выводит_чисел(tmp_path, capsys):
    записать_csv(tmp_path / "test.csv", [("а", {}), ("б", {})], выборка="test")
    клиент = FakeLLMClient([])
    assert запуск(tmp_path, "--sample", "test", "--annotation-complete", клиент=клиент) == 2
    вывод = capsys.readouterr()
    assert "Разметки нет" in вывод.err and вывод.out == ""
    assert not клиент.calls and not (tmp_path / "out").exists()


def test_скрипт_с_моделью(tmp_path, capsys):
    записать_csv(tmp_path / "mini.csv", [
        ("Маломерит, пишите на a@b.ru", {"size": -1}), ("Ткань приятная", {"fabric": 1}),
        ("Заказывала маме", {})])
    ответ = json.dumps({"items": [
        {"i": 1, "mentions": [{"attribute": "Размер и посадка", "sentiment": "negative"}]},
        {"i": 2, "mentions": [{"attribute": "Ткань и материал", "sentiment": "positive"},
                              {"attribute": "Цена", "sentiment": "neutral"}]}]}, ensure_ascii=False)
    клиент = FakeLLMClient([ответ])
    assert запуск(tmp_path, "--sample", "mini", "--annotation-complete", клиент=клиент) == 0
    запрос = клиент.calls[0][0].content
    assert "a@b.ru" not in запрос and "- Упаковка: состояние упаковки" in запрос
    отчёт = json.loads(next((tmp_path / "out").glob("*.json")).read_text(encoding="utf-8"))
    assert отчёт["predictions"] == {"mini-001": {"size": -1}, "mini-002": {"fabric": 1, "price": 0},
                                    "mini-003": {}}
    # TP=2, FP=1, FN=0: F1 = 4/5
    assert отчёт["results"]["llm"]["aspects"]["micro"]["f1"] == pytest.approx(0.8)
    assert отчёт["results"]["llm"]["sentiment"]["accuracy"] == 1.0
    assert отчёт["results"]["dict"]["sentiment"] is None
    assert {п["status"] for п in отчёт["thresholds"]} == {"нельзя оценить"}
    assert "нельзя оценить" in capsys.readouterr().out
    assert next((tmp_path / "out").glob("*.md"))


def test_скрипт_модель_не_ответила(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    записать_csv(tmp_path / "mini.csv", [("Маломерит", {"size": -1})])
    модуль = скрипт("run_eval")
    шлюз = модуль.LLMGateway
    monkeypatch.setattr(модуль, "LLMGateway", lambda *a, **k: шлюз(*a, **k, sleep=lambda _: None))
    код = модуль.main(["--sample", "mini", "--data-dir", str(tmp_path), "--out-dir", str(tmp_path / "out"),
                       "--db", str(tmp_path / "c.sqlite")], клиент=FakeLLMClient([]))
    assert код == 3 and capsys.readouterr().out == "" and not (tmp_path / "out").exists()


def test_скрипт_сравнения_разметок(tmp_path, capsys):
    а = записать_csv(tmp_path / "a.csv", [("а", {"size": 1}), ("б", {"size": -1}), ("в", {"look": 1})])
    б = записать_csv(tmp_path / "b.csv", [("а", {"size": 1}), ("б", {"size": 1}), ("в", {"look": 1})])
    скр = скрипт("compare_annotations")
    assert скр.main([str(а), str(б), "--annotation-complete", "--out-dir", str(tmp_path / "out")]) == 0
    отчёт = json.loads(next((tmp_path / "out").glob("*.json")).read_text(encoding="utf-8"))
    size = отчёт["by_attribute"]["size"]
    # size: (1,1), (-1,1), (нет,нет). po = 2/3; pe = (1*2 + 1*1) / 9 = 1/3; каппа = 0,5
    assert size["kappa_values"] == pytest.approx(0.5) and size["kappa_presence"] == 1.0
    assert отчёт["by_attribute"]["delivery"]["kappa_values"] is None
    assert [(р["id"], р["attribute"]) for р in отчёт["disagreements"]] == [("mini-002", "size")]
    пустой = записать_csv(tmp_path / "c.csv", [("а", {})])
    capsys.readouterr()
    assert скр.main([str(а), str(пустой), "--out-dir", str(tmp_path / "out2")]) == 2
    assert capsys.readouterr().out == "" and not (tmp_path / "out2").exists()
