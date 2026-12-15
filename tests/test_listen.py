import io

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("pyloudnorm")


def test_pair(tmp_path):
    from darian.listen import METER, ballot, match

    files = {}
    for name, rate, gain in [("a", 16000, 0.08), ("b", 24000, 0.4)]:
        path = tmp_path / (name + ".wav")
        sf.write(path, np.sin(np.arange(rate) * 900 / rate) * gain, rate)
        files[name] = path
    m, n = match(files.values())
    x, s = sf.read(io.BytesIO(m))
    y, r = sf.read(io.BytesIO(n))
    assert s == r == 24000 and x.shape == y.shape
    assert abs(METER.integrated_loudness(x) - METER.integrated_loudness(y)) < 0.02
    item = {"files": files, "id": 1, "text": "</script>", "kind": "voice"}
    assert ballot([item]).count("</script>") == 1
    with pytest.raises(ValueError):
        ballot([{**item, "kind": "human"}])
