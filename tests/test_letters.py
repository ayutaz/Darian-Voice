import torch

from darian.letters import CODES, Letters, buffer, pronounce, spell


def test_spelling():
    net = Letters().eval()
    x = buffer([spell("jam"), spell("printer")])
    out = net(x)
    assert torch.allclose(out[0, :10], net(x[:1, :5])[0], atol=1e-5)
    assert pronounce(torch.tensor([1, 1, 0, 1, 2, 0])) == bytes([CODES[1], CODES[1], CODES[2]])


def test_keep_exceptions(tmp_path):
    from darian.lexicon import compress
    from darian.spelling import compile_table, open_table

    entries = {"b": bytes([18, 129]), "wood": bytes([38, 136, 20])}
    path = tmp_path / "source"
    path.write_bytes(compress(entries, b"notice"))
    (tmp_path / "args.json").write_text('{"c":48,"depth":5}')
    torch.save(Letters().state_dict(), tmp_path / "model.pt")
    data = compile_table(path, tmp_path / "model.pt")
    kept, notice, predict = open_table(data)
    assert kept == entries and notice == b"notice"
    assert isinstance(predict("tree"), bytes)

    (tmp_path / "words").write_text("tree tree")
    data = compile_table(path, tmp_path / "model.pt", vocab=tmp_path / "words")
    kept, notice, _ = open_table(data)
    assert kept == {"b": entries["b"]} and notice == b"notice"
