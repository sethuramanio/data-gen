"""GPU flow colorization + fast frame IO.

The reference flow_to_image is a per-frame Python loop over 3 channels doing a
colorwheel gather in numpy (~136 ms/frame at 720p). The maths is entirely
elementwise plus a 55-entry lookup, so it ports directly to torch and runs on
the GPU where the flow already lives -- which also shrinks the host transfer,
since uint8 RGB is smaller than float32 UV.
"""
import numpy as np
import torch
import cv2


def _colorwheel_np():
    RY, YG, GC, CB, BM, MR = 15, 6, 4, 11, 13, 6
    ncols = RY + YG + GC + CB + BM + MR
    cw = np.zeros((ncols, 3))
    c = 0
    cw[0:RY, 0] = 255; cw[0:RY, 1] = np.floor(255 * np.arange(RY) / RY); c += RY
    cw[c:c+YG, 0] = 255 - np.floor(255 * np.arange(YG) / YG); cw[c:c+YG, 1] = 255; c += YG
    cw[c:c+GC, 1] = 255; cw[c:c+GC, 2] = np.floor(255 * np.arange(GC) / GC); c += GC
    cw[c:c+CB, 1] = 255 - np.floor(255 * np.arange(CB) / CB); cw[c:c+CB, 2] = 255; c += CB
    cw[c:c+BM, 2] = 255; cw[c:c+BM, 0] = np.floor(255 * np.arange(BM) / BM); c += BM
    cw[c:c+MR, 2] = 255 - np.floor(255 * np.arange(MR) / MR); cw[c:c+MR, 0] = 255
    return cw


class GpuColorizer:
    """Batched Middlebury colour wheel on GPU. Matches memfof.flow_viz exactly."""

    def __init__(self, device):
        self.cw = torch.from_numpy(_colorwheel_np()).float().to(device)  # [55,3]
        self.ncols = self.cw.shape[0]

    @torch.inference_mode()
    def __call__(self, flow, rad_max, gamma, floor_px=0.0, chunk=16):
        """flow: [T,H,W,2] float tensor on device -> uint8 [T,H,W,3] on device.

        Chunked over frames: the wheel interpolation needs several [T,H,W,3]
        float temporaries, which dominate peak memory if done for a whole clip.
        """
        if flow.shape[0] > chunk:
            return torch.cat([self._one(flow[i:i+chunk], rad_max, gamma, floor_px)
                              for i in range(0, flow.shape[0], chunk)], 0)
        return self._one(flow, rad_max, gamma, floor_px)

    @torch.inference_mode()
    def _one(self, flow, rad_max, gamma, floor_px=0.0):
        v = flow / rad_max
        r = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
        unit = v / r.clamp_min(1e-9)
        if floor_px > 0:
            f = floor_px / rad_max
            r = ((r - f) / max(1.0 - f, 1e-6))
        r = r.clamp(0.0, 1.0) ** gamma
        uv = unit * r                                    # magnitude-shaped, |uv| <= 1

        # flow_to_image divides by (max(|uv|,rad_min) + 1e-5). That epsilon is
        # not cosmetic: it keeps rad strictly below 1 so no pixel falls into the
        # out-of-range `col*0.75` branch. Reproduce it or ~0.1% of pixels flip
        # by up to 64 levels.
        rmax = torch.clamp(torch.linalg.vector_norm(uv, dim=-1).amax(dim=(-2, -1)), min=1.0)
        uv = uv / (rmax.view(-1, 1, 1, 1) + 1e-5)

        u, vv = uv[..., 0], uv[..., 1]
        rad = torch.sqrt(u * u + vv * vv)
        a = torch.atan2(-vv, -u) / np.pi
        fk = (a + 1) / 2 * (self.ncols - 1)
        k0 = torch.floor(fk).long()
        k1 = torch.where(k0 + 1 == self.ncols, torch.zeros_like(k0), k0 + 1)
        fr = (fk - k0).unsqueeze(-1)

        col0 = self.cw[k0] / 255.0                       # [T,H,W,3]
        col1 = self.cw[k1] / 255.0
        col = (1 - fr) * col0 + fr * col1
        radu = rad.unsqueeze(-1)
        col = torch.where(radu <= 1, 1 - radu * (1 - col), col * 0.75)
        return torch.floor(255 * col).clamp(0, 255).to(torch.uint8)


@torch.inference_mode()
def tsmooth_gpu(F, k):
    """Centred moving average over frames, edges replicated. F: [T,H,W,2]."""
    if k <= 1:
        return F
    pad = k // 2
    P = torch.cat([F[:1].expand(pad, -1, -1, -1), F, F[-1:].expand(pad, -1, -1, -1)], 0)
    T = F.shape[0]
    # k is small (<=5), so accumulate k shifted views directly. A cumsum needs
    # float64 for stability and allocates ~4x the tensor in temporaries.
    acc = P[:T].clone()
    for j in range(1, k):
        acc += P[j:j + T]
    return acc / k


def read_frames_fast(video_path, process_length, target_fps, max_res):
    """Same stride semantics as the other pipelines, but grab() the frames we
    discard instead of fully decoding them (3 of every 4 at 60fps)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"cannot open {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if target_fps <= 0:
        target_fps = min(int(round(src_fps)), 15)
    stride = max(1, round(src_fps / target_fps))

    frames, i = [], 0
    while True:
        if not cap.grab():                 # cheap: demux, no full decode
            break
        if i % stride == 0:
            ok, f = cap.retrieve()         # decode only the kept frames
            if not ok:
                break
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            if process_length > 0 and len(frames) >= process_length:
                break
        i += 1
    cap.release()

    h, w = frames[0].shape[:2]
    if max(h, w) > max_res:
        s = max_res / max(h, w)
        h, w = int(round(h * s)), int(round(w * s))
    h, w = h // 8 * 8, w // 8 * 8
    if (h, w) != frames[0].shape[:2]:
        frames = [cv2.resize(f, (w, h), interpolation=cv2.INTER_LANCZOS4) for f in frames]
    return np.stack(frames), int(round(target_fps))
