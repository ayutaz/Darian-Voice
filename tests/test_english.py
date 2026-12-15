import pytest

from darian.english import English
from darian.lexicon import compress
from darian.normalize import words


def test_values():
    assert words("At 4:05, it's $3.10.") == [
        "At",
        "four",
        "oh",
        "five",
        ",",
        "it's",
        "three",
        "dollars",
        "and",
        "ten",
        "cents",
        ".",
    ]
    assert words("21st in 2017") == ["twenty", "first", "in", "twenty", "seventeen", "."]
    assert words("Dr. Lee") == ["doctor", "Lee", "."]
    assert words("Dr.Lee at 3:30am?") == ["doctor", "Lee", "at", "three", "thirty", "ay", "m", "?"]
    assert words("−.35%") == ["minus", "zero", "point", "three", "five", "percent", "."]
    assert words("A.I. at 10 p.m.") == ["ay", "I", "at", "ten", "p", "m", "."]
    with pytest.raises(ValueError):
        words("?!")


def test_compound(tmp_path):
    speech = tmp_path / "lex.bin"
    lex = {"wood": bytes([38, 136, 20]), "cutters": bytes([21, 132, 41, 45, 28])}
    speech.write_bytes(compress(lex, b"test"))
    en = English(speech)
    assert en.pronounce("record", "the", "") == bytes([36, 130, 21, 45, 20])
    assert en.pronounce("record", "please", "") == bytes([36, 43, 21, 147, 20])
    assert en.pronounce("live", "we", "") == bytes([35, 127, 24])
    assert en.pronounce("wind", "the", "rose") == bytes([38, 127, 33, 20])
    assert en.pronounce("wind", "to", "a") == bytes([38, 140, 33, 20])
    assert en.pronounce("Wind", "", "up") == bytes([38, 140, 33, 20])
    assert en.pronounce("Close", ",", "the") == bytes([21, 35, 142, 28])
    t, s = en("Woodcutters?")
    assert t == [1, 38, 56, 20, 21, 52, 41, 45, 28, 7, 2]
    assert s == [0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0]


def test_sentences():
    from darian.normalize import sentences

    assert list(sentences("Dr. Park, really?! At 2:30. Yes!")) == [
        "doctor Park , really ?",
        "At two thirty .",
        "Yes !",
    ]
