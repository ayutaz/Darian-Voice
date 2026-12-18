import json

from darian_jp.config import load
from darian_jp.training.pipeline import Pipeline
from darian_jp.training.stages import frontend_info


def test_teacher_defaults_to_clear():
    pipe = Pipeline({"name": "x", "data": "d", "runs": "r", "stages": []})
    assert pipe.fill("{teacher}/mix/reader.pt", "s") == "r/clear/mix/reader.pt"


def test_label_students_use_the_label_teacher_and_data(monkeypatch):
    monkeypatch.setenv("DARIAN_LABEL_DATA", "/w/work_label")
    monkeypatch.setenv("DARIAN_RUNS", "/w/runs")
    for name in ("nano_label", "pico_label"):
        cfg = load(f"configs/ja/{name}.yaml")
        pipe = Pipeline(cfg)
        files = [pipe.fill(f, "teacher") for f in pipe.stages["teacher"]["params"]["files"]]
        assert files == ["/w/runs/clear_label/mix/reader.pt", "/w/runs/clear_label/v3/ema-3600.pt",
                         "/w/work_label/items.json"]
        assert cfg["dataset"]["g2p"] == "mecari"
        assert cfg["dataset"]["labels"]
        base = load(f"configs/ja/{name.split('_')[0]}.yaml")
        assert [s["name"] for s in cfg["stages"]] == [s["name"] for s in base["stages"]]


def test_frontend_info_without_stats(tmp_path):
    labelled = Pipeline({"name": "x", "data": str(tmp_path), "dataset": {"labels": "p.yaml", "g2p": "mecari"}})
    assert frontend_info(labelled)["devoice"] is False
    plain = Pipeline({"name": "x", "data": str(tmp_path)})
    assert frontend_info(plain)["devoice"] is True


def test_missing_data_keeps_the_recorded_frontend(tmp_path):
    run = tmp_path / "runs" / "x"
    run.mkdir(parents=True)
    recorded = {"lang": "ja", "fset": "full", "g2p": "mecari", "devoice": False, "data": "elsewhere"}
    (run / "frontend.json").write_text(json.dumps(recorded))
    pipe = Pipeline({"name": "x", "data": str(tmp_path / "missing"), "runs": str(tmp_path / "runs"), "stages": []},
                    log=lambda *_: None)
    pipe.execute([])
    assert json.loads((run / "frontend.json").read_text()) == recorded


def test_builtin_list_params_are_filled(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "items.json").write_text("[]")
    teacher = tmp_path / "runs" / "clear_label" / "mix"
    teacher.mkdir(parents=True)
    (teacher / "reader.pt").write_bytes(b"")
    cfg = {"name": "x", "data": str(data), "runs": str(tmp_path / "runs"), "teacher": "clear_label",
           "stages": [{"name": "teacher", "kind": "builtin", "function": "require",
                       "params": {"files": ["{teacher}/mix/reader.pt", "{data}/items.json"]}}]}
    pipe = Pipeline(cfg, log=lambda *_: None)
    pipe.execute(["teacher"])
    assert pipe.done("teacher")


def test_irodori_configs_share_data_and_teacher():
    from darian_jp.config import load

    clear = load("configs/ja/clear_irodori.yaml")
    for name in ("nano", "pico"):
        cfg = load(f"configs/ja/{name}_irodori.yaml")
        assert cfg["teacher"] == "clear_irodori"
        assert cfg["data"] == clear["data"]
        assert cfg["dataset"]["corpus"] == clear["dataset"]["corpus"]
        assert cfg["dataset"]["g2p"] == "mecari"
    assert clear["dataset"]["corpus"]["kind"] == "list"
    assert "labels" not in clear["dataset"]
