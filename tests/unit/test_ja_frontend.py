import numpy as np
import pytest

from darian.languages import features, text_key
from darian_jp.frontend.features import record
from darian_jp.frontend.normalize import clean, sentences
from darian_jp.frontend.phonemes import CONSONANTS, PHONES, VOWELS, check_layout
from darian_jp.frontend.prosody import FEATURE_SETS, GROUPS, NFEAT, encode, parse


def test_layout_matches_english_ranges():
    assert check_layout()
    assert all(17 <= i <= 42 for i in CONSONANTS.values())
    assert all(43 <= i <= 75 for i in VOWELS.values())
    stops = {PHONES[x] for x in "p b t d k g".split()}
    assert stops == set(range(17, 23))


def test_parse_marks_and_tokens():
    tok, stress, f, u = encode("^ h a [ sh i ] n o # h a [ sh i d e # h a ] sh i o $")
    assert tok[0] == 1 and tok[-2:] == [6, 2]
    assert tok.count(3) == 2
    # odaka "hashi(no)": L H | L ; heiban "hashi de": L H H ; atamadaka "hashi o": H L L
    names = [n for n in u.names if n not in "[]"]
    pitch = [s for s, n in zip(stress, names, strict=True) if n in ("a", "i", "o", "e")]
    assert pitch == [2, 1, 2, 2, 1, 1, 1, 2, 2]
    assert f.shape == (len(tok), NFEAT)


def test_split_phones_and_question():
    assert encode("^ fy u $")[0][1:3] == [PHONES["f"], PHONES["y"]]
    assert encode("^ sy u $")[0][1:3] == [PHONES["s"], PHONES["y"]]
    tok, _, f, _ = encode("^ ty u ] u b u ?")
    assert tok[1:3] == [PHONES["t"], PHONES["y"]]
    assert tok[-2] == 7 and f[1, 26] == 1


def test_internal_sentence_end():
    tok, _, _, u = encode("^ a ] a . i ] i !")
    assert 6 in tok[1:-2] and tok[-2] == 8
    assert len(u.sentences) == 2


def test_feature_sets_zero_groups():
    full = encode("^ k o [ N n i ch i w a $", "full")
    for i, name in enumerate(FEATURE_SETS):
        _, stress, f, _ = encode("^ k o [ N n i ch i w a $", name)
        for later in FEATURE_SETS[i + 1 :]:
            assert not f[:, GROUPS[later]].any()
        assert np.array_equal(f[:, GROUPS[name]], full[2][:, GROUPS[name]])
        assert (np.array(stress) == 0).all() == (name == "phone")


def test_unknown_symbol_rejected():
    with pytest.raises(ValueError):
        parse("^ q a $")


def test_record_descriptors_round_trip():
    r = record("^ k o [ N n i ch i w a $", "mora", i="x", text="こんにちは")
    f = features(r)
    assert f.shape == (len(r["tokens"]), NFEAT)
    r["stress"][1] = 0
    with pytest.raises(ValueError):
        features(r)


def test_text_key_keeps_japanese():
    assert text_key({"lang": "ja", "text": "今日は、晴れ。"}) == "今日は晴れ"
    assert text_key({"text": "Hello, World!"}) == "helloworld"


def test_normalize():
    text, removed = clean("合計は12,345円😀、時刻は3:05、重さ2.5kg")
    assert "12345円" in text and "3時5分" in text and "2点5キログラム" in text
    assert removed == ["😀"]
    assert sentences("えっ？本当！はい。") == [("えっ", "?"), ("本当", "!"), ("はい", "$")]


def test_g2p_accent_contrast():
    pytest.importorskip("pyopenjtalk")
    from darian_jp.frontend.g2p import g2p

    s, _ = g2p("橋の端で箸を持っています。")
    assert s.startswith("^ h a [ sh i ] n o # h a [ sh i d e # h a ] sh i o")
    s, _ = g2p("本当にそれでいいんですか？")
    assert s.endswith("?")
    s, _ = g2p("やった！ついに完成しました！")
    assert " ! " in s and s.endswith("!")
    tok, _, _, _ = encode(s)
    assert all(t < 76 for t in tok)


def test_unknown_backend_is_rejected():
    import pytest

    from darian_jp.frontend.g2p import g2p

    with pytest.raises(ValueError):
        g2p("こんにちは。", backend="nope")


def test_mecari_backend_symbols_are_known():
    import pytest

    pytest.importorskip("pymecari")
    from darian_jp.frontend.g2p import g2p
    from darian_jp.frontend.prosody import encode

    try:
        symbols, info = g2p("東京へ行きます。何人ですか？フューチャーとクォーツ！", backend="mecari")
    except Exception as error:  # noqa: BLE001 - the model download needs the network
        pytest.skip(f"Mecari model unavailable: {error}")
    assert info["backend"] == "mecari"
    assert symbols.startswith("^ ") and symbols.endswith(" !")
    tokens, stress, features, _ = encode(symbols, "full")
    assert len(tokens) == len(stress) == len(features)


def test_jsut_label_lines(tmp_path):
    from darian_jp.data.labels import load, voiced
    from darian_jp.frontend.prosody import encode

    # The example line from jsut-label's e2e_symbol/README.md (CC-BY-SA 4.0).
    line = "X: ^-t-e-]-n-i-s-u-n-i-m-o-#-a-]-r-u-k-e-d-o-_-y-o-[-N-d-a-i-t-a-]-i-k-a-i-cl-t-e-#-n-a-]-n-i-?-$"
    (tmp_path / "phoneme.yaml").write_text(line + "\n", encoding="utf-8")
    symbols = load(tmp_path / "phoneme.yaml")["X"]
    assert symbols.startswith("^ t e ] n i") and symbols.endswith("n a ] n i ?")
    tokens, _, _, _ = encode(symbols, "full")
    assert tokens[0] == 1 and tokens[-1] == 2
    assert voiced("^ d e s U k a ?") == "^ d e s u k a ?"
