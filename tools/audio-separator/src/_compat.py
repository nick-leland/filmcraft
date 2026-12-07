"""Import-time compatibility shims for SAM-Audio's dependencies on Windows.

torchcodec: SAM-Audio and perception_models import `torchcodec` at module level, but
only *use* it to decode audio/video when given file paths. This project always passes
in-memory tensors (FFmpeg CLI does all decoding), so torchcodec is never called.
On Windows torchcodec additionally needs FFmpeg *shared* DLLs (the common static
`ffmpeg.exe` builds don't provide them). If the real library loads we use it;
otherwise stub modules are installed whose classes raise a clear error if touched.
"""

from __future__ import annotations

import logging
import sys
import types

log = logging.getLogger(__name__)
_done = False


class _Unavailable:
    def __init__(self, *args, **kwargs):
        raise RuntimeError(
            "torchcodec is unavailable (FFmpeg shared DLLs not found), and SAM-Audio tried to decode "
            "a file through it. This project passes tensors, so this indicates a code path change; "
            "install a shared FFmpeg build (e.g. `winget install Gyan.FFmpeg.Shared`) to enable it."
        )


def ensure_torchcodec() -> bool:
    """Return True if the real torchcodec loaded, False if stubs were installed."""
    global _done
    if _done:
        return "torchcodec.decoders" in sys.modules and not getattr(sys.modules["torchcodec"], "__gas_stub__", False)
    _done = True
    try:
        import torchcodec.decoders  # noqa: F401
        import torchcodec.encoders  # noqa: F401
        return True
    except Exception as e:  # OSError / RuntimeError from DLL loading
        for name in [m for m in sys.modules if m == "torchcodec" or m.startswith("torchcodec.")]:
            del sys.modules[name]
        pkg = types.ModuleType("torchcodec")
        pkg.__gas_stub__ = True
        pkg.__path__ = []
        decoders = types.ModuleType("torchcodec.decoders")
        decoders.AudioDecoder = type("AudioDecoder", (_Unavailable,), {})
        decoders.VideoDecoder = type("VideoDecoder", (_Unavailable,), {})
        encoders = types.ModuleType("torchcodec.encoders")
        encoders.AudioEncoder = type("AudioEncoder", (_Unavailable,), {})
        pkg.decoders, pkg.encoders = decoders, encoders
        sys.modules.update({"torchcodec": pkg, "torchcodec.decoders": decoders, "torchcodec.encoders": encoders})
        log.debug("torchcodec unavailable (%s); using stubs (not needed for tensor input).",
                  str(e).splitlines()[0])
        return False
