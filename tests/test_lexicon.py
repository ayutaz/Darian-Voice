from darian.lexicon import compress, convert, english, expand


def test_pronunciation(tmp_path):
    path = tmp_path / "words"
    path.write_text("a AH0\ncar K AA1 R\ncars K AA1 R Z\ncars(2) K AA0 R Z\n")
    entries = english(path)
    assert len(entries) == 3
    assert entries["car"] == bytes([21, 146])
    assert entries["cars"] == bytes([21, 146, 28])
    assert convert(["S", "IY1"]) == bytes([27, 129])
    assert expand(compress(entries, b"copyright")) == (entries, b"copyright")
