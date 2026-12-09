"""CT slices with the derived layers drawn on, to check scene/wall.py against the real image."""
from __future__ import annotations

import io

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LAYERS = [("subcutaneous fat", "subcutaneous_fat", (0.95, 0.78, 0.1), 0.45),
          ("body wall", "wall", (0.15, 0.75, 0.35), 0.55),
          ("abdominal cavity", "abdomen", (0.25, 0.45, 1.0), 0.20)]


def figure(case, w) -> bytes:
    ct = case.ct.astype(float)
    liver = case.mask("liver")
    idx = np.argwhere(liver)
    zs = [int(np.percentile(idx[:, 2], p)) for p in (90, 55, 20)]
    cx, cy, _ = idx.mean(0).astype(int)
    fig, axes = plt.subplots(1, 5, figsize=(22, 5.2), gridspec_kw={"width_ratios": [1.4, 1.4, 1.4, 1, 1]})

    def panel(ax, sl, title, flip_x, diaphragm=None):
        g = np.clip((ct[sl] + 160) / 400, 0, 1)
        rgb = np.stack([g] * 3, -1)
        for _, attr, col, alpha in LAYERS:
            m = getattr(w, attr)[sl]
            rgb[m] = rgb[m] * (1 - alpha) + np.array(col) * alpha
        img = rgb.transpose(1, 0, 2)[::-1]
        ax.imshow(img)
        ax.contour(liver[sl].T[::-1], [0.5], colors="#d62728", linewidths=0.8)
        if diaphragm is not None:
            ax.plot(np.arange(len(diaphragm)), img.shape[0] - 1 - diaphragm, color="#00bcd4", lw=1.4)
        if flip_x:
            ax.invert_xaxis()
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    for ax, z, where in zip(axes[:3], zs, ("top of liver", "middle", "lower liver")):
        panel(ax, (slice(None), slice(None), z), f"axial, {where}", True)
    panel(axes[3], (slice(None), cy, slice(None)), "coronal", True, w.diaphragm_z[:, cy])
    panel(axes[4], (cx, slice(None), slice(None)), "sagittal", False, w.diaphragm_z[cx, :])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=min(1, a + .3)) for _, _, c, a in LAYERS]
    handles += [plt.Line2D([], [], color="#d62728"), plt.Line2D([], [], color="#00bcd4", lw=1.4)]
    fig.legend(handles, [n for n, *_ in LAYERS] + ["liver (segmentation)", "diaphragm (derived)"],
               loc="lower center", ncol=5, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=70)
    plt.close(fig)
    return buf.getvalue()
