from pathlib import Path

_ROOT = Path(__file__).with_name("weights")
VOICES = {
    "pico": (_ROOT / "pico.bin", _ROOT / "compact.lex", 512, 144),
    "nano": (_ROOT / "nano.bin", _ROOT / "english.lex", 384, 384),
    "clear": (_ROOT / "clear.bin", _ROOT / "english.lex", 512, 512),
}
