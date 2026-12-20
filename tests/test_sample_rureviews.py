"""Тесты выборки RuReviews на один вид товара (без скачивания датасета)."""
import importlib.util
from pathlib import Path

import pytest

from review_agent.ingest.loader import загрузить
from review_agent.preprocess.cleaner import предобработать

ПУТЬ = Path(__file__).resolve().parents[1] / "scripts" / "sample_rureviews.py"


@pytest.fixture(scope="module")
def модуль():
    спец = importlib.util.spec_from_file_location("sample_rureviews", ПУТЬ)
    м = importlib.util.module_from_spec(спец)
    спец.loader.exec_module(м)
    return м


def отзыв(i, текст, метка="positive"):
    return {"review_id": f"rr{i:05d}", "label": метка, "text": текст}


@pytest.mark.parametrize("текст, ожидается", [
    ("Тёплая КУРТКА, рекомендую", {"куртка"}),
    ("Джинсовая куртка села отлично", {"куртка"}),          # «джинсовая» не значит «джинсы»
    ("Куртка-пуховик на зиму, ветровку брала раньше", {"куртка"}),
    ("Куртка хорошая, а шапка маловата", {"куртка", "шапка"}),
    ("Платье в пол, джинсы тоже взяла", {"платье", "джинсы"}),
    ("Пришлось заплатить за доставку, ремонт не нужен", set()),  # «платить» не платье
    ("Ёлочка на кофточке", {"кофта"}),
    ("Подкурткой назвать нельзя", set()),                    # только начало слова
])
def test_названные_товары(модуль, текст, ожидается):
    assert модуль.mentioned_products(текст) == ожидается


def набор():
    return [
        отзыв(1, "Куртка тёплая, сидит хорошо"),
        отзыв(2, "Куртка тонкая, на зиму не годится", "negative"),
        отзыв(3, "Куртка и шапка пришли быстро"),
        отзыв(4, "Платье красивое"),
        отзыв(5, "Ветровка как на фото", "neutral"),
        отзыв(6, "Пуховик маломерит", "negative"),
    ]


def test_отбор_без_смешанных_и_разметки(модуль):
    строки, stats = модуль.select(набор(), "куртка", size=10, exclude_ids={"rr00006"})
    assert [r["review_id"] for r in строки] == ["rr00001", "rr00002", "rr00005"]
    assert stats["назван товар"] == 5 and stats["назван и другой товар"] == 1
    assert stats["в выборках для разметки"] == 1 and stats["в выборке"] == 3
    assert stats["  из них negative"] == 1 and stats["  из них positive"] == 1


def test_смешанные_можно_оставить(модуль):
    строки, _ = модуль.select(набор(), "куртка", size=10, keep_mixed=True)
    assert "rr00003" in [r["review_id"] for r in строки] and len(строки) == 5


def test_размер_и_воспроизводимость(модуль):
    много = [отзыв(i, f"Куртка номер {i}") for i in range(50)]
    a, _ = модуль.select(много, "куртка", size=7)
    b, _ = модуль.select(много, "куртка", size=7)
    c, _ = модуль.select(много, "куртка", size=7, seed=1)
    assert a == b and len(a) == 7 and a != c
    assert [r["review_id"] for r in a] == sorted(r["review_id"] for r in a)


def test_неизвестный_товар(модуль):
    with pytest.raises(ValueError):
        модуль.select(набор(), "самокат")


def test_номера_из_выборок_разметки(модуль, tmp_path):
    (tmp_path / "test.csv").write_text("id,review_id,sentence\ntest-001,rr00007,А\ntest-002,rr00009,Б\n",
                                       encoding="utf-8")
    (tmp_path / "mini.csv").write_text("id,review_id,sentence\nmini-001,rr00011,В\n", encoding="utf-8")
    assert модуль.annotation_ids(tmp_path) == {"rr00007", "rr00009", "rr00011"}


def test_формат_читается_конвейером(модуль, tmp_path):
    путь = tmp_path / "out.csv"
    модуль.save_csv([отзыв(1, "Куртка тёплая, «как надо», сидит хорошо"),
                     отзыв(2, "Молния заела.\nВернула", "negative")], путь)
    отзывы = загрузить(путь, product="Куртка")
    assert [о.id for о in отзывы] == ["rr00001", "rr00002"]
    assert отзывы[1].text == "Молния заела.\nВернула" and отзывы[0].rating is None and отзывы[0].date is None
    assert предобработать(отзывы).stats["kept"] == 2


def test_запуск_целиком(модуль, tmp_path, capsys):
    сырой = tmp_path / "rr.tsv"
    сырой.write_text("review\tsentiment\n"
                     "Куртка тёплая\tpositive\n"
                     "Куртка тонкая\tnegative\n"
                     "Куртка средняя\tneautral\n"
                     "Куртка, звоните +7 900 123-45-67\tpositive\n"
                     "Платье красивое\tpositive\n", encoding="utf-8")
    выход = tmp_path / "kurtka.csv"
    код = модуль.main(["--product", "Куртка", "--size", "10", "--raw", str(сырой), "--out", str(выход)])
    assert код == 0
    отзывы = загрузить(выход, product="Куртка")
    assert {о.text for о in отзывы} == {"Куртка средняя", "Куртка тёплая", "Куртка тонкая"}
    assert "меньше, чем просили: 3 из 10" in capsys.readouterr().out
    assert модуль.main(["--product", "самокат", "--raw", str(сырой)]) == 2
