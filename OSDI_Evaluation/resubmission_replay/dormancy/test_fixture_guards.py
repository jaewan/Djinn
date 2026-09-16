"""What a fixture may and may not be built for.

`make_fixture` carries two guards. They look alike and are not alike, and the
difference is worth a test because the obvious move -- deleting both when one
turns out to be wrong -- silently produces a long-context result that means
nothing.

  * The ARCHITECTURE list governs SuffixAdapter, the hook-based continuation
    route. The dormancy arms cannot reach it: it is entered only for a request
    carrying `_continuation` and refuses when the phase is prefill/decode or
    `use_generate` is set, which is every request they send. It was recorded as
    a refusal on evidence that was really the continuation defect fixed on
    2026-09-16 -- a defect that also hit Llama-3, which IS on the list. It is
    now a note.

  * The SLIDING-WINDOW guard is real and stays. A model whose attention window
    is shorter than the prompt cannot give "state survived" its intended
    meaning. Measured on Mistral-7B (window 4096): the cache is nonetheless
    stored in full -- 515.9 / 1027.9 / 2051.9 MB at 4096 / 8192 / 16384 -- so
    the arm would park and restore up to 4x more KV than the model can attend
    to.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dormancy import make_fixture


class _Config(SimpleNamespace):
    pass


def _guard(monkeypatch, *, architectures, window, use_window=True):
    """Run build() far enough to exercise both guards, then stop."""
    import transformers

    cfg = _Config(architectures=architectures, sliding_window=window,
                  use_sliding_window=use_window, vocab_size=32000)
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained",
                        staticmethod(lambda *a, **k: cfg))

    class _Stop(Exception):
        pass

    def _no_tokenizer(*a, **k):
        raise _Stop("reached the tokenizer, so both guards allowed this model")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        staticmethod(_no_tokenizer))
    try:
        make_fixture.build(Path("/dev/null"), "m", "r", 16)
    except _Stop:
        return "allowed"
    except SystemExit as exc:
        return str(exc)


def test_an_active_sliding_window_is_still_refused(monkeypatch):
    """Mistral's case. This guard is correct and must not be removed."""
    verdict = _guard(monkeypatch, architectures=["MistralForCausalLM"], window=4096)
    assert verdict != "allowed"
    assert "sliding-window" in verdict


def test_a_declared_but_disabled_window_is_allowed(monkeypatch):
    """Qwen2.5's case: sliding_window is in the config with use_sliding_window
    False. Reading the declaration alone rules out the only cached model that
    can serve this experiment's long-context regime."""
    assert _guard(monkeypatch, architectures=["Qwen2ForCausalLM"],
                  window=131072, use_window=False) == "allowed"


def test_an_unlisted_architecture_is_a_note_not_a_refusal(monkeypatch, capsys):
    """SuffixAdapter's whitelist does not govern the path these arms use."""
    assert _guard(monkeypatch, architectures=["Qwen2ForCausalLM"], window=None) == "allowed"
    assert "unreachable for these arms" in capsys.readouterr().out


def test_a_listed_architecture_is_silent(monkeypatch, capsys):
    assert _guard(monkeypatch, architectures=["LlamaForCausalLM"], window=None) == "allowed"
    assert "unreachable" not in capsys.readouterr().out
