"""Beat This! (Foscarin, Schlueter, Widmer, 2024), run from weights that ship with the app.

The package's own loader downloads the weights and needs torchaudio. Either can fail on an
otherwise healthy Windows PC, so this uses only the network itself. Weights: MIT license, see
models/LICENSE-beat_this.txt.
"""
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).parents[1] / "models" / "beat_this-final0.pt"
RATE, FFT, HOP, MELS = 22050, 1024, 441, 128
CHUNK, BORDER = 1500, 6  # frames; the network was trained on 30 s pieces


def _slaney(f):
    f = np.asarray(f, float)
    return np.where(f < 1000, f * 3 / 200, 15 + np.log(np.maximum(f, 1e-9) / 1000) /
                    (np.log(6.4) / 27))


def _slaney_inverse(m):
    return np.where(m < 15, m * 200 / 3, 1000 * np.exp((m - 15) * np.log(6.4) / 27))


class BeatModel:
    def __init__(self, device="cpu", path=WEIGHTS):
        import torch
        from beat_this.model.beat_tracker import BeatThis
        from beat_this.model.postprocessor import Postprocessor
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.torch, self.device = torch, device
        self.net = BeatThis(**saved["config"])
        self.net.load_state_dict({k: v.float() if v.is_floating_point() else v
                                  for k, v in saved["weights"].items()})
        self.net.to(device).eval()
        self.post = Postprocessor(type="minimal")
        points = _slaney_inverse(np.linspace(_slaney(30), _slaney(11000), MELS + 2))
        freqs = np.linspace(0, RATE // 2, FFT // 2 + 1)[:, None]
        up = (freqs - points[:-2]) / np.diff(points)[:-1]
        down = (points[2:] - freqs) / np.diff(points)[1:]
        self.mel = torch.tensor(np.maximum(0, np.minimum(up, down)), dtype=torch.float32,
                                device=device)
        self.window = torch.hann_window(FFT, device=device)

    def spectrogram(self, mono):
        x = self.torch.as_tensor(np.ascontiguousarray(mono), dtype=self.torch.float32,
                                 device=self.device)
        z = self.torch.stft(x, FFT, HOP, window=self.window, center=True, pad_mode="reflect",
                            normalized=True, return_complex=True)
        return self.torch.log1p(1000 * (z.abs().T @ self.mel))

    def __call__(self, mono, rate):
        """(beat times, downbeat times) in seconds."""
        import soxr
        torch = self.torch
        with torch.inference_mode():
            spec = self.spectrogram(soxr.resample(mono, rate, RATE))
            n = len(spec)
            starts = list(range(-BORDER, n - BORDER, CHUNK - 2 * BORDER))
            if n > CHUNK - 2 * BORDER:
                starts[-1] = n - (CHUNK - BORDER)
            beat = torch.full((n,), -1000.0, device=self.device)
            down = beat.clone()
            for s in reversed(starts):  # where pieces overlap, the earlier one wins
                piece = spec[max(s, 0):min(s + CHUNK, n)]
                pad = (0, 0, max(0, -s), max(0, min(BORDER, s + CHUNK - n)))
                out = self.net(torch.nn.functional.pad(piece, pad)[None])
                keep = slice(s + BORDER, min(s + CHUNK - BORDER, n))
                beat[keep] = out["beat"][0, BORDER:-BORDER].float()
                down[keep] = out["downbeat"][0, BORDER:-BORDER].float()
            return self.post(beat, down)
