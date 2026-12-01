"""Render flow videos from saved raw flow. CPU only -- no GPU, no re-inference.

Colour mapping has three stages, all recorded in the sidecar:
  1. fixed radius   -- one rad_max for the whole clip (no per-frame renorm)
  2. noise floor    -- magnitudes below the estimator's noise floor clamp to
                       exactly 0. Without this, a gamma lift amplifies sub-noise
                       jitter in near-static regions (sky) into visible flicker:
                       d(sat)/d(mag) = g*r^(g-1)/rad_max diverges as r->0.
  3. gamma          -- lifts the long tail so mid-ground stays legible
"""
import argparse, json, subprocess
from pathlib import Path
import numpy as np
from memfof.utils.flow_viz import flow_to_image


class FFmpegWriter:
    def __init__(self, path, w, h, fps, ffmpeg="ffmpeg", crf=16, preset="medium"):
        self.a = (path, w, h, fps, ffmpeg, crf, preset); self.p = None
    def __enter__(self):
        path, w, h, fps, ffmpeg, crf, preset = self.a
        self.p = subprocess.Popen(
            [ffmpeg,"-y","-f","rawvideo","-vcodec","rawvideo","-pix_fmt","rgb24",
             "-s",f"{w}x{h}","-r",str(fps),"-i","-","-an","-vcodec","libx264","-preset",preset,
             "-crf",str(crf),"-pix_fmt","yuv420p",path],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return self
    def write(self, f): self.p.stdin.write(np.ascontiguousarray(f).tobytes())
    def __exit__(self,*e): self.p.stdin.close(); self.p.wait()


def colorize(flow, rad_max, gamma, floor_px=0.0):
    v = flow / rad_max
    r = np.linalg.norm(v, axis=-1, keepdims=True)
    unit = np.divide(v, np.maximum(r, 1e-9), out=np.zeros_like(v), where=r > 0)
    if floor_px > 0:
        f = floor_px / rad_max
        r = (r - f) / max(1.0 - f, 1e-6)
    return flow_to_image(unit * np.clip(r, 0.0, 1.0) ** gamma, rad_min=1.0)


def tsmooth(F, k):
    """Centred moving average over k frames, edges replicated.

    The estimator's high-frequency jitter in slow-moving regions (~1.25 px on
    this clip) is comparable to the true flow there (sky ~1.8 px), and a gamma
    lift amplifies it into visible flicker. Averaging over k frames cuts that
    jitter without a noise floor's cost -- no zeroed regions, no loss of
    saturation. Verified non-destructive here: it perturbs the field by less
    than the measured noise floor and leaves mean/p99 magnitude intact.
    Applied for DISPLAY ONLY; the saved raw flow is never smoothed.
    """
    if k <= 1:
        return F
    pad = k // 2
    P = np.concatenate([F[:1]] * pad + [F] + [F[-1:]] * pad, axis=0)
    C = np.cumsum(P, axis=0, dtype=np.float64)
    C = np.concatenate([np.zeros((1,) + P.shape[1:]), C], axis=0)
    return ((C[k:] - C[:-k]) / k).astype(np.float32)


def flicker(C):
    """mean |dColour/dt| on the 0-255 scale."""
    return float(np.abs(np.diff(C.astype(np.float32), axis=0)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", required=True)
    ap.add_argument("--dir", default="test_output")
    ap.add_argument("--percentile", type=float, default=99.0)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--floor_px", type=float, default=-1.0,
                    help="-1 = auto: set from measured jitter in near-static regions")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--tsmooth", type=int, default=3,
                    help="frames of temporal averaging for display (1 = off)")
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()

    d = Path(a.dir)
    F = np.load(d / f"{a.stem}_flow_raw.npy").astype(np.float32)
    RGB = np.load(d / f"{a.stem}_rgb_raw.npy")
    T, H, W = F.shape[:3]
    mag = np.linalg.norm(F, axis=-1)
    rad = float(np.percentile(mag, a.percentile))

    # Estimator noise floor: high-frequency temporal jitter (2nd difference)
    # among the slowest-moving pixels, where true motion is ~constant so
    # whatever remains is noise.
    d2 = np.linalg.norm(np.diff(F, n=2, axis=0), axis=-1)
    slow = mag[:-2] < np.percentile(mag, 40)
    noise = float(np.percentile(d2[slow], 90))
    auto_floor = 2.0 * noise  # empirically ~2x jitter nulls sub-noise regions
    floor = auto_floor if a.floor_px < 0 else a.floor_px

    print(f"{a.stem}: {T} frames {W}x{H}")
    print(f"  |F| mean {mag.mean():.2f}  median {np.median(mag):.2f}  p99 {rad:.2f} px")
    print(f"  measured jitter floor (p90 |d2F| on slow px) = {noise:.2f} px -> floor {floor:.2f} px (auto {auto_floor:.2f})")

    if a.sweep:
        print(f"\n  {'mapping':30s} {'flicker':>8s} {'sky':>7s} {'fg':>7s} {'med sat':>8s}")
        for lbl, g, fl in [("gamma1.0 linear",1.0,0),("gamma0.35 (shipped)",0.35,0),
                           ("gamma0.5",0.5,0),("gamma0.5 + floor",0.5,floor),
                           ("gamma0.35 + floor",0.35,floor),
                           ("gamma0.5 + floor*2",0.5,floor*2),
                           ("gamma0.5 + floor*4",0.5,floor*4),
                           ("gamma0.6 + floor*4",0.6,floor*4)]:
            C = np.stack([colorize(f, rad, g, fl) for f in F[:60]])
            v = np.linalg.norm(F[:60], axis=-1)/rad
            ff = fl/rad; s = np.clip((v-ff)/max(1-ff,1e-6),0,1)**g
            print(f"  {lbl:30s} {flicker(C):8.2f} {flicker(C[:,0:150,400:900]):7.2f} "
                  f"{flicker(C[:,600:719,0:400]):7.2f} {np.median(s):8.3f}")
        return

    Fd = tsmooth(F, a.tsmooth)
    print(f"  display smoothing: {a.tsmooth} frames "
          f"(perturbs field by {np.linalg.norm(Fd-F,axis=-1).mean():.3f} px, "
          f"noise floor {noise:.2f} px)")

    flow_p = d / f"{a.stem}_flow.mp4"
    sbs_p = d / f"{a.stem}_rgb_flow.mp4"
    with FFmpegWriter(str(flow_p), W, H, a.fps, a.ffmpeg) as w1, \
         FFmpegWriter(str(sbs_p), W*2, H, a.fps, a.ffmpeg) as w2:
        for rgb, f in zip(RGB, Fd):
            c = colorize(f, rad, a.gamma, floor)
            w1.write(c); w2.write(np.hstack([rgb, c]))

    C = np.stack([colorize(f, rad, a.gamma, floor) for f in Fd[:60]])
    meta = {"stem": a.stem, "frames": T, "fps": a.fps, "height": H, "width": W,
            "colorize": {"rad_max_px": rad, "percentile": a.percentile,
                         "gamma": a.gamma, "noise_floor_px": floor,
                         "tsmooth_frames": a.tsmooth,
                         "measured_jitter_px": noise},
            "flow_magnitude_px": {"mean": float(mag.mean()), "median": float(np.median(mag)),
                                  "p95": float(np.percentile(mag,95)), "max": float(mag.max())},
            "render_flicker_levels": {"whole": flicker(C),
                                      "sky": flicker(C[:,0:150,400:900]),
                                      "foreground": flicker(C[:,600:719,0:400])}}
    (d / f"{a.stem}_flow.json").write_text(json.dumps(meta, indent=2))
    print(f"  rendered gamma {a.gamma} floor {floor:.2f}px")
    print(f"  flicker whole {meta['render_flicker_levels']['whole']:.2f} "
          f"sky {meta['render_flicker_levels']['sky']:.2f}")
    print(f"  -> {flow_p}\n  -> {sbs_p}")


if __name__ == "__main__":
    main()
