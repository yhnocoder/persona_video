"""The mlx-audio server, with one addition for Fish Audio Drama 3: an opening.

usage: python pv/fish_server.py --host 127.0.0.1 --port 8100

Drama 3 keeps a long text in one voice by showing every chunk the first chunk of
the text (and the chunk before it) as speech it has already said. An opening puts
a take chosen by ear in that first place, for every request that names it, so that
separately generated passages all continue from the same speech. The references
stay what they were: the real recordings of the voice.

A request names its opening in the "voice" field, which Drama 3 does not use
otherwise, as JSON: {"audio": "/path/to/take.wav", "text": "what the take says"}.
"""
import functools
import json

from mlx_audio.server import main
from mlx_audio.tts.models.fish_drama3.drama3 import Model

_generate, _build_frames = Model.generate, Model.build_frames
_openings: dict = {}  # (audio path, text) -> (text, codes)


@functools.wraps(_generate)
def generate(self, text, *args, voice=None, **kwargs):
    opening = None
    if isinstance(voice, str) and voice.lstrip().startswith("{"):
        spec = json.loads(voice)
        key = (spec["audio"], spec["text"])
        if key not in _openings:
            _openings[key] = (spec["text"], self._encode_audio(self._samples(spec["audio"])))
        opening = _openings[key]
    self._opening = opening
    try:
        yield from _generate(self, text, *args, **kwargs)
    finally:
        self._opening = None


@functools.wraps(_build_frames)
def build_frames(self, references, history, target):
    opening = getattr(self, "_opening", None)
    if opening is not None:  # in place of the first chunk; the previous chunk stays
        history = [opening, *history[-1:]]
    return _build_frames(self, references, history, target)


Model.generate, Model.build_frames = generate, build_frames

if __name__ == "__main__":
    main()
