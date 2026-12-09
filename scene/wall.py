"""The two surfaces TotalSegmentator does not segment, derived from the CT and the masks it does have.

Body wall (muscles + ribs, inside the subcutaneous fat), per axial slice: 720 rays from the body's centre, each
    walked inward from the skin: skin -> subcutaneous fat (-190..-30 HU) -> wall (tissue above -30 HU or a segmented
    bone/back muscle; fat gaps under 4.5 mm between muscle layers allowed, unsegmented tissue capped at WALL_MAX_MM)
    -> cavity (an organ, air, or a long run of inner fat). Each ray's start and end of wall are cleaned of outliers
    (vs. the neighbouring rays and slices) and smoothed, so a missing pixel of muscle cannot open the wall.
Diaphragm: a dome-shaped sheet whose height at every (x, y) is just below the lowest lung/heart voxel there
    (the diaphragm is the 3-6 mm muscle between the lung bases and the liver/stomach/spleen), filled in where no
    lung sits above (the oesophageal and aortic openings) and smoothed.
Everything in voxel indices of the CT (RAS, 1.5 mm in TotalSegmentator).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import griddata

FAT_HU = (-190, -30)
TISSUE_HU = -30            # muscle, skin, fibrous tissue, bone: above this (and not air)
WALL_MAX_MM = 30.0         # wall muscles are 5-20 mm thick; deeper unsegmented tissue is not wall
DIAPHRAGM_BELOW_LUNG_MM = 3.0   # half the diaphragm's thickness: the sheet's centre line

ORGANS = ["liver", "spleen", "stomach", "small_bowel", "colon", "duodenum", "pancreas", "kidney_left", "kidney_right",
          "gallbladder", "adrenal_gland_left", "adrenal_gland_right", "urinary_bladder", "prostate", "esophagus",
          "heart", "aorta", "inferior_vena_cava", "portal_vein_and_splenic_vein", "iliac_artery_left",
          "iliac_artery_right", "iliac_vena_left", "iliac_vena_right", "lung_lower_lobe_left", "lung_lower_lobe_right",
          "lung_middle_lobe_right", "lung_upper_lobe_left", "lung_upper_lobe_right", "trachea", "spinal_cord",
          "kidney_cyst_left", "kidney_cyst_right", "pulmonary_vein", "atrial_appendage_left", "superior_vena_cava"]
THORAX = ["lung_lower_lobe_left", "lung_lower_lobe_right", "lung_middle_lobe_right", "lung_upper_lobe_left",
          "lung_upper_lobe_right", "heart"]


@dataclass
class Wall:
    subcutaneous_fat: np.ndarray   # bool volume
    wall: np.ndarray               # bool volume: body wall (muscle + bone layer)
    cavity: np.ndarray             # bool volume: inside the wall (thorax + abdomen)
    diaphragm_z: np.ndarray        # (X, Y) float: sheet height in voxels, NaN where there is no diaphragm
    abdomen: np.ndarray            # bool volume: cavity below the diaphragm


# Voxel classes along a ray
OUT, FAT, TIS, WSEG, ORG, AIR = range(6)
WALL_STRUCTURES = ([f"rib_{s}_{i}" for s in ("left", "right") for i in range(1, 13)]
                   + ["sternum", "costal_cartilages", "sacrum", "hip_left", "hip_right", "autochthon_left",
                      "autochthon_right", "iliopsoas_left", "iliopsoas_right", "gluteus_maximus_left",
                      "gluteus_maximus_right", "gluteus_medius_left", "gluteus_medius_right", "gluteus_minimus_left",
                      "gluteus_minimus_right", "scapula_left", "scapula_right", "clavicula_left", "clavicula_right"]
                   + [f"vertebrae_{v}" for v in ["C7"] + [f"T{i}" for i in range(1, 13)]
                      + [f"L{i}" for i in range(1, 6)] + ["S1"]])
N_RAYS, STEP = 720, 0.5            # rays per slice, sample spacing along a ray (voxels)
SKIN_VOX = 2.0                     # skin thickness
FAT_GAP_VOX = 3.0                  # fat inside the wall shorter than this (between muscle layers) is still wall
FASCIA_VOX = 3.0                   # a tissue run shorter than this inside the fat is a fascia, not the wall
OUTLIER_VOX = 6.0                  # a ray ending this far (9 mm) from its neighbours' median is an outlier


def _walk(cls: np.ndarray, max_tissue: int):
    """cls: (rays, samples) classes from the skin side inward. Returns per ray (wall_start, wall_end) sample
    indices (NaN where a ray never enters the body)."""
    R, K = cls.shape
    state = np.zeros(R, np.int8)            # 0 outside, 1 skin, 2 fat, 3 wall, 4 done
    count = np.zeros(R, int)
    gap = np.zeros(R, int)
    tis = np.zeros(R, int)
    w0 = np.full(R, np.nan)
    w1 = np.full(R, np.nan)
    skin_n, gap_n, fascia_n = int(SKIN_VOX / STEP), int(FAT_GAP_VOX / STEP), int(FASCIA_VOX / STEP)
    for k in range(K):
        c = cls[:, k]
        s0 = (state == 0) & (c != OUT)
        state[s0] = 1
        count[s0] = 0
        s1 = state == 1
        count[s1] += 1
        state[s1 & (count >= skin_n)] = 2
        s2 = state == 2
        hit_wall = s2 & ((c == TIS) | (c == WSEG))
        hit_inside = s2 & ((c == ORG) | (c == AIR))
        state[hit_wall] = 3
        w0[hit_wall] = k
        gap[hit_wall] = 0
        tis[hit_wall] = 0
        state[hit_inside] = 4                 # no wall on this ray (organ right under the fat)
        w0[hit_inside] = k
        w1[hit_inside] = k
        s3 = (state == 3) & ~hit_wall
        inside = s3 & ((c == ORG) | (c == AIR))
        w1[inside] = k
        state[inside] = 4
        fat = s3 & (c == FAT)
        gap[fat] += 1
        long_gap = fat & (gap > gap_n)
        fascia = long_gap & ((k - gap - w0) < fascia_n)        # a thin tissue line inside the fat: keep going
        state[fascia] = 2
        ended = long_gap & ~fascia
        w1[ended] = k - gap[ended]
        state[ended] = 4
        musc = s3 & ((c == TIS) | (c == WSEG))
        gap[musc] = 0
        tis[s3 & (c == TIS)] += 1
        capped = s3 & (tis > max_tissue)
        w1[capped] = k
        state[capped] = 4
    open_ = state == 3
    w1[open_] = K - 1
    return w0, w1


def _smooth_polar(r: np.ndarray) -> np.ndarray:
    """r: (slices, rays) radii, NaN = unknown. Fill around each slice, then median + gaussian smooth over angle and z."""
    out = r.copy()
    ang = np.arange(r.shape[1])
    for z in range(r.shape[0]):
        ok = ~np.isnan(out[z])
        if ok.sum() >= 3:
            out[z] = np.interp(ang, ang[ok], out[z, ok], period=r.shape[1])
    has = ~np.isnan(out).any(1)
    # Reject rays that end far from their neighbours (e.g. the fat wedge around the round ligament at the front
    # midline, read as subcutaneous fat): compare with a wide median, drop and re-fill.
    wide = 30
    padded = np.concatenate([out[has][:, -wide:], out[has], out[has][:, :wide]], axis=1)
    med = ndi.median_filter(padded, size=(5, 2 * wide + 1), mode="nearest")[:, wide:-wide]
    rows = out[has]
    rows[np.abs(rows - med) > OUTLIER_VOX] = np.nan
    for i in range(len(rows)):
        ok = ~np.isnan(rows[i])
        rows[i] = np.interp(ang, ang[ok], rows[i, ok], period=r.shape[1])
    out[has] = rows
    sm = out.copy()
    pad = 8                                    # wrap around the angle by hand (the median filter can't mix modes)
    wrapped = np.concatenate([out[has][:, -pad:], out[has], out[has][:, :pad]], axis=1)
    sm[has] = ndi.median_filter(wrapped, size=(5, 9), mode="nearest")[:, pad:-pad]
    sm[has] = ndi.gaussian_filter(sm[has], sigma=(1.0, 2.0), mode=("nearest", "wrap"))
    return sm


def derive(case) -> Wall:
    """Per axial slice, rays from the body's centre walked inward from the skin: skin -> subcutaneous fat -> wall
    (muscle/bone, short fat gaps allowed) -> cavity. The wall's inner radius is smoothed over angle and slices so
    one missing pixel of muscle can't open the wall."""
    ct = case.ct
    body = case.body()
    organs = case.union(ORGANS)
    wseg = case.union(WALL_STRUCTURES)
    cls = np.full(ct.shape, OUT, np.int8)
    cls[body & (ct > TISSUE_HU)] = TIS
    cls[body & (ct >= FAT_HU[0]) & (ct <= FAT_HU[1])] = FAT
    cls[body & (ct < FAT_HU[0])] = AIR
    cls[wseg] = WSEG
    cls[organs & ~wseg] = ORG
    max_tissue = int(WALL_MAX_MM / case.spacing[0] / STEP)

    X, Y, Z = ct.shape
    theta = np.linspace(0, 2 * np.pi, N_RAYS, endpoint=False)
    dirs = np.c_[np.cos(theta), np.sin(theta)]
    rmax = np.hypot(X, Y)
    radii = np.arange(rmax, 0, -STEP)                       # from outside inward
    centres = np.full((Z, 2), np.nan)
    r0 = np.full((Z, N_RAYS), np.nan)
    r1 = np.full((Z, N_RAYS), np.nan)
    for z in range(Z):
        b = body[:, :, z]
        if b.sum() < 500:
            continue
        c = np.argwhere(b).mean(0)
        centres[z] = c
        px = np.rint(c[0] + dirs[:, None, 0] * radii[None]).astype(int)
        py = np.rint(c[1] + dirs[:, None, 1] * radii[None]).astype(int)
        inb = (px >= 0) & (px < X) & (py >= 0) & (py < Y)
        ray = np.full(px.shape, OUT, np.int8)
        ray[inb] = cls[px[inb], py[inb], z]
        w0, w1 = _walk(ray, max_tissue)
        r0[z] = rmax - w0 * STEP
        r1[z] = rmax - w1 * STEP
    r0, r1 = _smooth_polar(r0), _smooth_polar(r1)

    sat = np.zeros_like(body)
    wall = np.zeros_like(body)
    cavity = np.zeros_like(body)
    gx, gy = np.meshgrid(np.arange(X), np.arange(Y), indexing="ij")
    for z in range(Z):
        if np.isnan(centres[z]).any() or np.isnan(r1[z]).any():
            continue
        dx, dy = gx - centres[z, 0], gy - centres[z, 1]
        rr = np.hypot(dx, dy)
        a = (np.arctan2(dy, dx) % (2 * np.pi)) / (2 * np.pi) * N_RAYS
        i0 = np.floor(a).astype(int) % N_RAYS
        i1 = (i0 + 1) % N_RAYS
        f = a - np.floor(a)
        rin = r1[z, i0] * (1 - f) + r1[z, i1] * f
        rout = r0[z, i0] * (1 - f) + r0[z, i1] * f
        b = body[:, :, z]
        cavity[:, :, z] = b & (rr <= rin)
        wall[:, :, z] = b & (rr > rin) & (rr <= rout + 0.5) & ~organs[:, :, z] & (cls[:, :, z] != FAT) | \
            (b & (rr > rin) & wseg[:, :, z])
        sat[:, :, z] = b & (rr > rout) & ~wall[:, :, z]
    # Segmented bones and back/hip muscles are always wall (the smoothing can round off the spine's bulge)
    wall |= wseg & body
    cavity &= ~wseg
    lab, n = ndi.label(cavity)
    if n:
        cavity = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)

    dz = diaphragm_height(case, cavity)
    zz = np.arange(ct.shape[2])[None, None, :]
    filled = _extrapolate(dz)
    abdomen = cavity & (zz < filled[:, :, None])
    return Wall(sat, wall, cavity, dz, abdomen)


def diaphragm_height(case, cavity: np.ndarray) -> np.ndarray:
    thorax = case.union(THORAX)
    any_thorax = thorax.any(axis=2)
    lowest = np.where(any_thorax, np.argmax(thorax, axis=2), -1).astype(float)   # first thorax voxel from below
    dz = lowest - DIAPHRAGM_BELOW_LUNG_MM / case.spacing[2]
    dz[~any_thorax] = np.nan
    # Only where it closes the abdomen: there must be cavity just below (not lung against the chest wall)
    xs, ys = np.nonzero(any_thorax)
    zb = np.clip(dz[xs, ys].astype(int) - 2, 0, cavity.shape[2] - 1)
    keep = cavity[xs, ys, zb]
    dz[xs[~keep], ys[~keep]] = np.nan
    # Fill the openings (oesophagus, aorta, IVC) inside the dome's outline, then smooth
    known = ~np.isnan(dz)
    outline = ndi.binary_fill_holes(ndi.binary_closing(known, iterations=6))
    pts = np.argwhere(known)
    holes = np.argwhere(outline & ~known)
    if len(holes):
        dz[holes[:, 0], holes[:, 1]] = griddata(pts, dz[known], holes, method="linear")
    known = ~np.isnan(dz)
    sm = ndi.gaussian_filter(np.where(known, dz, 0), 2.0) / np.maximum(ndi.gaussian_filter(known.astype(float), 2.0), 1e-6)
    return np.where(known, sm, np.nan)


def _extrapolate(dz: np.ndarray) -> np.ndarray:
    """Diaphragm height everywhere (nearest known value outside the dome), for splitting thorax from abdomen."""
    known = ~np.isnan(dz)
    if not known.any():
        return np.full(dz.shape, np.inf)
    idx = ndi.distance_transform_edt(~known, return_distances=False, return_indices=True)
    return dz[idx[0], idx[1]]


def diaphragm_mesh(case, dz: np.ndarray):
    """Triangulated sheet from the height field, in world mm."""
    known = ~np.isnan(dz)
    vid = -np.ones(dz.shape, int)
    ij = np.argwhere(known)
    vid[ij[:, 0], ij[:, 1]] = np.arange(len(ij))
    verts = case.to_world(np.c_[ij, dz[ij[:, 0], ij[:, 1]]])
    a, b, c, d = vid[:-1, :-1], vid[1:, :-1], vid[1:, 1:], vid[:-1, 1:]
    faces = []
    for t in ((a, b, c), (a, c, d)):
        ok = (t[0] >= 0) & (t[1] >= 0) & (t[2] >= 0)
        faces.append(np.stack([t[0][ok], t[1][ok], t[2][ok]], 1))
    return verts, np.concatenate(faces)


def diaphragm_voxels(dz: np.ndarray, shape) -> np.ndarray:
    m = np.zeros(shape, bool)
    ij = np.argwhere(~np.isnan(dz))
    k = np.clip(np.round(dz[ij[:, 0], ij[:, 1]]).astype(int), 0, shape[2] - 1)
    m[ij[:, 0], ij[:, 1], k] = True
    return m
