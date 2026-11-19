"""Streaming .mp4 writer and frame-label helper shared by the QC movies (validation, review)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def label(img, text, sub=None, scale=0.5):
    """Draw ``text`` at the top-left (and ``sub`` at the bottom-left) of a uint8 RGB frame, in place."""
    cv2.putText(img, text, (8, int(36 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    if sub:
        cv2.putText(img, sub, (8, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return img


class MovieWriter:
    """Streaming RGB-uint8 -> .mp4 writer, opened lazily on the first frame.

    Uses H.264 (libx264, yuv420p, CRF 18) through the static ffmpeg bundled with imageio-ffmpeg:
    plays everywhere (browsers/QuickTime/PowerPoint) and encodes in a separate process, so it
    overlaps with volume reading. Falls back to OpenCV's mp4v if imageio-ffmpeg is unavailable.
    Odd frame sizes are padded by one pixel (yuv420p needs even dimensions); frames are never
    rescaled.
    """

    def __init__(self, path, fps=10):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps, self.n, self.shape = fps, 0, None
        self.gen = self.vw = None

    def _open(self, h, w):
        self.shape = (h, w)
        H, W = h + h % 2, w + w % 2
        try:
            import imageio_ffmpeg
            self.gen = imageio_ffmpeg.write_frames(
                str(self.path), (W, H), pix_fmt_in='rgb24', pix_fmt_out='yuv420p', fps=self.fps,
                codec='libx264', quality=None, macro_block_size=1, ffmpeg_log_level='error',
                output_params=['-crf', '18', '-preset', 'veryfast', '-movflags', '+faststart'])
            self.gen.send(None)
        except Exception as e:
            print(f'  [WARN] imageio-ffmpeg unavailable ({e}); falling back to cv2 mp4v', flush=True)
            self.gen = None
            self.vw = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*'mp4v'),
                                      self.fps, (W, H))
            if not self.vw.isOpened():
                raise RuntimeError(f'cv2.VideoWriter could not open {self.path}')
        self.pad = (H - h, W - w)

    def write(self, rgb):
        if self.shape is None:
            self._open(*rgb.shape[:2])
        if rgb.shape[:2] != self.shape:
            raise ValueError(f'{self.path.name}: frame {rgb.shape[:2]} != movie {self.shape}')
        if any(self.pad):
            rgb = np.pad(rgb, ((0, self.pad[0]), (0, self.pad[1]), (0, 0)))
        if self.gen is not None:
            self.gen.send(np.ascontiguousarray(rgb))
        else:
            self.vw.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        self.n += 1

    def close(self):
        if self.gen is not None:
            self.gen.close()
        if self.vw is not None:
            self.vw.release()
        if self.n:
            print(f'  saved movie  {self.path}  ({self.n} frames @ {self.fps}fps)', flush=True)
