#!/usr/bin/env python3
"""Can a blob detector find the somas you picked?

Automating soma selection means two steps: propose candidate locations, then
judge each one against your criteria. The second step cannot recover a cell
the first one never proposed, so the recall of the proposal step is the
ceiling on the whole idea -- and it is cheap to measure, because every soma
you ever picked has its coordinates in its filename.

This proposes candidates on each image and asks what fraction of your actual
picks land on one. It trains nothing and writes nothing.

    python3 check_soma_candidates.py --root "<study folder>" --timepoints . \
        --image-subdir "Image Storage Directory" --channel 1

Read the result as: recall is what a classifier could reach at best, and
candidates-per-pick is how much work it would have to do to get there. Recall
of 95% with 8 candidates per pick is a good starting point. Recall of 70% is
not -- the detector would need fixing before any model is worth training.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

try:
    import tifffile
    from skimage.feature import blob_dog
except ImportError:
    sys.exit("Missing packages.  pip install tifffile scikit-image")

SOMA_RE = re.compile(r'^(?P<base>.+)_soma_(?P<r>\d+)_(?P<c>\d+)_soma\.tiff?$')


def _norm(s):
    return re.sub(r'[^a-z0-9]+', '', s.lower())


def index_images(d):
    """Every image in a folder, by normalised basename."""
    out = {}
    if not os.path.isdir(d):
        return out
    for p in glob.glob(os.path.join(d, '*.tif*')):
        if os.path.basename(p).startswith('._'):
            continue
        out.setdefault(_norm(os.path.splitext(os.path.basename(p))[0]), p)
    return out


def lookup_image(base, img_idx):
    """The image a soma belongs to, tolerating MMPS's _processed suffix.

    Soma files are named for the image they came from, but MMPS writes the
    cleaned copy as <image>_processed.tif -- so matching on the stem alone
    finds nothing in the processed folder, which is the folder the picking was
    actually done in. Falls back to a unique prefix match, since some exports
    append more than that.
    """
    for cand in (base, base + '_processed'):
        hit = img_idx.get(_norm(cand))
        if hit:
            return hit
    k = _norm(base)
    hits = [v for kk, v in img_idx.items() if kk.startswith(k)]
    return hits[0] if len(hits) == 1 else None


def explain_empty(root, timepoints, image_subdir):
    """Why nothing was scanned: which of the two folders came up empty.

    Picks and images are found separately and then matched, so an empty run
    has three different causes that look identical from the outside. Saying
    which one it was turns a guess into a one-line fix -- usually that the
    images sit inside Output rather than beside it.
    """
    lines = []
    for tp in timepoints:
        somas_dir = os.path.join(root, tp, 'Output', 'somas')
        img_dir = os.path.join(root, tp, image_subdir)
        n_picks = sum(len(v) for v in picks_by_image(somas_dir).values())
        idx = index_images(img_dir)
        lines.append(f"  somas:  {somas_dir}")
        lines.append(f"          {n_picks} picks"
                     if os.path.isdir(somas_dir) else
                     "          no such folder")
        lines.append(f"  images: {img_dir}")
        lines.append(f"          {len(idx)} images"
                     if os.path.isdir(img_dir) else
                     "          no such folder")
        if n_picks and not idx:
            parent = os.path.join(root, tp)
            near = []
            for d, _, fs in os.walk(parent):
                if any(f.lower().endswith(('.tif', '.tiff'))
                       and not f.startswith('._') for f in fs):
                    rel = os.path.relpath(d, parent)
                    if rel != os.path.join('Output', 'somas'):
                        near.append(rel)
            if near:
                lines.append("")
                lines.append("  Folders here that do hold images — pass one "
                             "as --image-subdir:")
                for rel in sorted(near)[:8]:
                    lines.append(f'    --image-subdir "{rel}"')
    return "\n".join(lines)


def save_overlay(path, sig, dapi, cands, picks, pixel_size_um, soma_um=9.3):
    """Draw what was proposed against what was picked, and save it.

    Every real advance in this detector came from looking at an image, and
    every dead end came from reading a table instead. Recall and candidate
    count say a method is failing; only the picture says why -- whether the
    marks are on debris, between cells, or fused across neighbours.

    Yellow rings are candidates, white crosses are the somas that were
    actually picked. A pick with no ring near it is a miss; a ring sitting on
    nothing is a false candidate.
    """
    from skimage.io import imsave
    h, w = sig.shape
    rgb = np.zeros((h, w, 3), np.uint8)

    def _stretch(ch):
        pos = ch[ch > 0]
        hi = float(np.percentile(pos, 99.5)) if pos.size else 1.0
        return np.clip(ch / max(hi, 1e-6) * 255.0, 0, 255).astype(np.uint8)

    rgb[:, :, 0] = _stretch(sig)
    rgb[:, :, 2] = _stretch(dapi)

    yy, xx = np.mgrid[0:h, 0:w]
    rad = max((soma_um / 2.0) / pixel_size_um, 4.0)
    for (r, c) in np.atleast_2d(np.asarray(cands)) if len(cands) else []:
        d = np.hypot(yy - r, xx - c)
        rgb[(d >= rad) & (d <= rad + 1.6)] = (255, 255, 0)
    arm = int(max(rad * 0.7, 5))
    for (r, c) in picks:
        r, c = int(r), int(c)
        r0, r1 = max(r - 1, 0), min(r + 2, h)
        c0, c1 = max(c - 1, 0), min(c + 2, w)
        rgb[r0:r1, max(c - arm, 0):min(c + arm, w)] = 255
        rgb[max(r - arm, 0):min(r + arm, h), c0:c1] = 255

    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    imsave(path, rgb, check_contrast=False)


def picks_by_image(somas_dir):
    """{image base: [(row, col), ...]} from the soma filenames."""
    out = {}
    for p in sorted(glob.glob(os.path.join(somas_dir, '*_soma.tif*'))):
        m = SOMA_RE.match(os.path.basename(p))
        if m:
            out.setdefault(m.group('base'), []).append(
                (int(m.group('r')), int(m.group('c'))))
    return out


def load_channel(path, channel):
    a = np.squeeze(np.asarray(tifffile.imread(path)))
    if a.ndim == 2:
        return a.astype(np.float64)
    ax = int(np.argmin(a.shape))
    if a.shape[ax] <= 8:
        a = np.moveaxis(a, ax, -1)
    else:
        return a.max(axis=0).astype(np.float64)
    n = a.shape[2]
    if not 1 <= channel <= n:
        raise ValueError(f"--channel {channel} but this image has {n}")
    return a[:, :, channel - 1].astype(np.float64)


def threshold_for(ch, mode='otsu3', pct=88.0):
    """A threshold that survives these images, chosen by the caller.

    Measured on eight of them, no global Otsu works. Two classes assumes the
    histogram has two humps and a tissue section has three, so the split lands
    between whichever pair dominates: 46.1, 14.4, 48.1 and 122.5 across four
    consecutive images, the last passing 0.0% of pixels. Three classes moves
    the problem rather than fixing it -- the upper threshold then passed 1.5%,
    1.8%, 5.8% and 0.0%, so a real soma sat on no stain at all.

    A percentile cannot do that. "The brightest 12%" is the same instruction
    whatever the exposure, and always yields a mask of a known size. It gives
    up Otsu's claim to find a natural split, which is a claim these histograms
    do not support anyway.
    """
    pos = ch[ch > 0]
    if pos.size < 256 or float(pos.min()) == float(pos.max()):
        return float(pos.max()) if pos.size else 0.0
    if mode == 'percentile':
        return float(np.percentile(pos, pct))
    from skimage.filters import threshold_multiotsu, threshold_otsu
    if mode == 'otsu2':
        return float(threshold_otsu(pos))
    try:
        return float(threshold_multiotsu(pos, classes=3)[-1])
    except Exception:
        return float(threshold_otsu(pos))


def otsu_level(ch, classes=3, level=-1):
    """An Otsu threshold that survives a three-population image.

    Two-class Otsu assumes the histogram has two humps. A tissue section has
    three -- background, tissue, and the bright structures -- so the single
    split lands between whichever pair dominates, and that changes per image.
    Measured across four of these: 46.1, 14.4, 48.1 and 122.5, the last of
    which passed 0.0% of pixels and proposed nothing at all.

    Three-class Otsu returns two thresholds and the upper one separates the
    bright structures from the tissue, which is the question being asked.
    """
    from skimage.filters import threshold_multiotsu, threshold_otsu
    pos = ch[ch > 0]
    if pos.size < 256 or float(pos.min()) == float(pos.max()):
        return float(pos.max()) if pos.size else 0.0
    try:
        return float(threshold_multiotsu(pos, classes=int(classes))[level])
    except Exception:
        return float(threshold_otsu(pos))


# Set once from the command line; the proposal signature is shared with the
# other methods and threading two more arguments through every call site to
# carry a setting would obscure more than it explains.
_MODE = ['otsu3']
_PCT = [88.0, 88.0]          # nuclear, stain


def propose_coloc(sig, dapi, pixel_size_um, min_area_um2=20.0, join_um=1.0,
                  stain_pct=90.0, dapi_pct=88.0, explain=None):
    """Where the two stains overlap, big enough not to be debris.

    The litmus a microglial soma satisfies: the cell stain and a nucleus in
    the same place. Which channels those are is the caller's to say, so the
    same test works whichever colour a stain was imaged in.

    Two things this gets right that earlier attempts did not.

    The threshold is a percentile of each channel, because the signal here
    lives in the top few per cent -- on a real image the stain channel has a
    median of 8 and a 99th percentile of 115 -- and because no Otsu split
    survived these exposures: two classes put it at 46.1, 14.4, 48.1 and 122.5
    across four images, three classes passed 0.0% of pixels on one of them.

    And the overlap is taken after growing each mask slightly. The stain marks
    cytoplasm and the nucleus sits inside it, so a strict pixel-wise AND meets
    only in the thin rim between them and shatters: measured on a real image,
    the median overlap object was 0.0 um2. Grown by half a micron each, the
    same cells come out whole, with a median of 14.8 um2.
    """
    from scipy import ndimage as _ndi
    E = explain if explain is not None else {}
    px2 = pixel_size_um ** 2

    def _pct(ch, q):
        pos = ch[ch > 0]
        return float(np.percentile(pos, q)) if pos.size else 0.0

    t_s, t_d = _pct(sig, stain_pct), _pct(dapi, dapi_pct)
    sm, dm = sig > t_s, dapi > t_d
    E.update(stain_thr=t_s, stain_frac=float(sm.mean()),
             dapi_thr=t_d, dapi_frac=float(dm.mean()))
    if not sm.any() or not dm.any():
        E['stopped'] = 'nothing cleared one of the thresholds'
        return np.empty((0, 2))

    r = max(int(round((join_um / 2.0) / pixel_size_um)), 1)
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    k = (yy * yy + xx * xx) <= r * r
    both = _ndi.binary_dilation(sm, k) & _ndi.binary_dilation(dm, k)
    both = _ndi.binary_closing(both, k)

    lab, n = _ndi.label(both)
    E['overlap_objects'] = int(n)
    if n == 0:
        E['stopped'] = 'the two stains never overlap'
        return np.empty((0, 2))
    sizes = np.bincount(lab.ravel())
    min_px = max(int(min_area_um2 / px2), 1)
    keep = [i for i in range(1, len(sizes)) if sizes[i] >= min_px]
    E['big_enough'] = len(keep)
    E['biggest_um2'] = float(sizes[1:].max() * px2) if n else 0.0
    E['too_small'] = int(n - len(keep))
    if not keep:
        E['stopped'] = f'no overlap reached {min_area_um2:g} um2'
        return np.empty((0, 2))
    cen = _ndi.center_of_mass(both, lab, keep)
    return np.asarray([(float(a_), float(b_)) for a_, b_ in cen])


def propose_blobness(img, pixel_size_um, min_um, max_um, threshold,
                     n_scales=5):
    """Candidate somas by SHAPE rather than brightness.

    A difference-of-Gaussians filter answers "is this a bright spot", which a
    process crossing and a patch of bright texture both are. The Hessian
    answers "is this blob-shaped": for its two eigenvalues, a bright blob has
    both strongly negative and similar in magnitude, while a tube -- which is
    what a process is -- has one of them near zero.

    So the response is the structure strength times how equal the two
    magnitudes are, kept only where both are negative, taken over a range of
    scales and normalised per image. The vessel code in MMPS uses the opposite
    end of the same machinery: Sato keeps tubes and discards blobs.
    """
    from skimage.feature import (hessian_matrix, hessian_matrix_eigvals,
                                 peak_local_max)
    mx = float(np.percentile(img, 99.9))
    if mx <= 0:
        return np.empty((0, 2))
    work = (np.clip(img, 0, mx) / mx).astype(np.float64)

    r_min = (min_um / 2.0) / pixel_size_um
    r_max = (max_um / 2.0) / pixel_size_um
    # the scale that responds to a blob of radius r is about r / sqrt(2)
    sigmas = np.geomspace(max(r_min / 1.414, 1.0), max(r_max / 1.414, 2.0),
                          max(int(n_scales), 1))

    best = np.zeros(work.shape, dtype=np.float32)
    for sg in sigmas:
        try:
            H = hessian_matrix(work, sigma=sg, order='rc',
                               use_gaussian_derivatives=True)
        except TypeError:          # older skimage has no such argument
            H = hessian_matrix(work, sigma=sg, order='rc')
        l1, l2 = hessian_matrix_eigvals(H)
        a1, a2 = np.abs(l1), np.abs(l2)
        lo, hi = np.minimum(a1, a2), np.maximum(a1, a2)
        blobness = lo / (hi + 1e-12)            # 1 round, 0 elongated
        strength = np.sqrt(l1 * l1 + l2 * l2)   # how much structure at all
        # sigma^2 normalises across scales, so a big soma and a small one
        # compete on equal terms instead of the larger scale always winning.
        resp = (sg ** 2) * strength * blobness
        resp[(l1 > 0) | (l2 > 0)] = 0.0         # dark blob, or a saddle
        np.maximum(best, resp.astype(np.float32), out=best)

    peak = float(best.max())
    if peak <= 0:
        return np.empty((0, 2))
    best /= peak                                # per image, so one threshold
    coords = peak_local_max(best, min_distance=max(int(round(r_min)), 2),
                            threshold_abs=float(threshold))
    return coords.astype(float) if len(coords) else np.empty((0, 2))


def merge_near(cands, img, pixel_size_um, nms_um):
    """Collapse candidates that sit on the same cell.

    The detector runs at several scales, so one soma can answer at more than
    one of them and arrive as two or three candidates a pixel or two apart.
    Those are not alternatives to choose between -- they are the same cell --
    and leaving them in inflates the count a classifier must sort through
    without adding anything for it to find.

    Keeps the brightest of each cluster, since a soma is bright where a
    stray response usually is not.
    """
    if nms_um <= 0 or len(cands) < 2:
        return cands
    r_px = max(int(round((nms_um / 2.0) / pixel_size_um)), 1)
    H, W = img.shape
    score = []
    for (r, c) in cands:
        r0, r1 = max(int(r) - r_px, 0), min(int(r) + r_px + 1, H)
        c0, c1 = max(int(c) - r_px, 0), min(int(c) + r_px + 1, W)
        patch = img[r0:r1, c0:c1]
        score.append(float(patch.mean()) if patch.size else 0.0)
    order = np.argsort(score)[::-1]
    min_d = nms_um / pixel_size_um
    kept = []
    for i in order:
        r, c = cands[i]
        if all(np.hypot(r - kr, c - kc) >= min_d for kr, kc in kept):
            kept.append((r, c))
    return np.asarray(kept) if kept else np.empty((0, 2))


def propose(img, pixel_size_um, min_um, max_um, threshold):
    """Candidate soma centres, as (row, col).

    Difference-of-Gaussians rather than Laplacian: it answers the same
    question several times faster, and at this stage being approximately
    right about where to look is all that is needed.
    """
    mx = float(np.percentile(img, 99.9))
    if mx <= 0:
        return np.empty((0, 2))
    work = np.clip(img, 0, mx) / mx
    # sigma that responds to a blob of radius r is about r / sqrt(2)
    smin = (min_um / 2.0) / pixel_size_um / 1.414
    smax = (max_um / 2.0) / pixel_size_um / 1.414
    blobs = blob_dog(work, min_sigma=max(smin, 1.0), max_sigma=max(smax, 2.0),
                     sigma_ratio=1.6, threshold=threshold, overlap=0.5)
    return blobs[:, :2] if len(blobs) else np.empty((0, 2))


def nucleus_centres(dapi, pixel_size_um, min_nucleus_um2=10.0,
                    pct=90.0):
    """Where the nuclei are, as (row, col). Kept for the overlay only.

    This segments, and segmenting nuclei is harder than the question
    actually being asked. On a synthetic field of 300 nuclei it returned
    between 7 and 22, for two compounding reasons: a global percentile cut
    slices only the peak off each nucleus, and the 10 um2 floor then
    discards those slices, because 10 um2 at this pixel size is a disc of
    radius 1.8 um -- larger than what the cut leaves behind.

    `dapi_support` replaces it for deciding whether a candidate sits on a
    nucleus, and does not segment anything.
    """
    from scipy import ndimage
    d = np.asarray(dapi, dtype=np.float64)
    if d.max() <= 0:
        return np.empty((0, 2))
    cut = np.percentile(d[d > 0], pct) if (d > 0).any() else 0.0
    binm = d >= max(cut, 1e-9)
    if not binm.any():
        return np.empty((0, 2))
    binm = ndimage.binary_opening(binm, iterations=1)
    lab, n = ndimage.label(binm)
    if n == 0:
        return np.empty((0, 2))
    px_area = pixel_size_um ** 2
    keep = list(range(1, n + 1))
    sizes = ndimage.sum(binm, lab, keep)
    good = [i for i, sz in zip(keep, sizes) if sz * px_area >= min_nucleus_um2]
    if not good:
        return np.empty((0, 2))
    cents = ndimage.center_of_mass(binm, lab, good)
    return np.array([[c[0], c[1]] for c in cents], dtype=float)


def dapi_support(dapi, cands, pixel_size_um, radius_um=2.0):
    """How nuclear each candidate looks, as a rank in [0, 1].

    The question is not "where are all the nuclei" but "is there one under
    this point", and the second is far easier: no thresholding, no
    labelling, no size floor, and nothing to merge. For each candidate
    take the mean nuclear stain in a small disc and return where that mean
    falls in the image's own distribution -- 0.95 means brighter than 95%
    of the image.

    A rank rather than a raw value because exposure varies between
    sections, and a cut that means the same thing from image to image is
    the only kind worth setting once.
    """
    d = np.asarray(dapi, dtype=np.float64)
    out = np.zeros(len(cands), dtype=float)
    if len(cands) == 0 or d.size == 0:
        return out
    nz = d[d > 0]
    if nz.size == 0:
        return out
    ref = np.sort(nz)
    r = max(int(round(radius_um / pixel_size_um)), 1)
    h, w = d.shape
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    disc = (yy * yy + xx * xx) <= r * r
    for i, (cy, cx) in enumerate(cands):
        y0, y1 = int(round(cy)) - r, int(round(cy)) + r + 1
        x0, x1 = int(round(cx)) - r, int(round(cx)) + r + 1
        ay0, ax0 = max(y0, 0), max(x0, 0)
        ay1, ax1 = min(y1, h), min(x1, w)
        if ay1 <= ay0 or ax1 <= ax0:
            continue
        sub = d[ay0:ay1, ax0:ax1]
        m = disc[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
        if not m.any():
            continue
        val = float(sub[m].mean())
        out[i] = float(np.searchsorted(ref, val)) / float(ref.size)
    return out


def dapi_fraction(dapi, cands, pixel_size_um, radius_um=2.0, pct=90.0):
    """How much of the disc is actually nuclear, in [0, 1].

    The rank of the disc MEAN has no dynamic range left on a processed
    image: the background has been suppressed, so anything moderately
    bright already sits above 93% of the pixels and every candidate
    scores between 0.93 and 1.00. Measured on one study: picks at a
    median 0.986, everything else at 0.954, both groups pressed against
    the ceiling.

    This asks a different question with room to answer it -- what share of
    the disc is above the image's own nuclear level. A soma whose nucleus
    fills it scores near 1; a process crossing with a nucleus merely
    nearby scores near 0, and nothing is squeezed against either end.
    """
    d = np.asarray(dapi, dtype=np.float64)
    out = np.zeros(len(cands), dtype=float)
    if len(cands) == 0 or d.size == 0:
        return out
    thr = float(np.percentile(d, pct))
    r = max(int(round(radius_um / pixel_size_um)), 1)
    h, w = d.shape
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    disc = (yy * yy + xx * xx) <= r * r
    for i, (cy, cx) in enumerate(cands):
        y0, y1 = int(round(cy)) - r, int(round(cy)) + r + 1
        x0, x1 = int(round(cx)) - r, int(round(cx)) + r + 1
        ay0, ax0 = max(y0, 0), max(x0, 0)
        ay1, ax1 = min(y1, h), min(x1, w)
        if ay1 <= ay0 or ax1 <= ax0:
            continue
        sub = d[ay0:ay1, ax0:ax1]
        m = disc[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
        if m.any():
            out[i] = float((sub[m] > thr).mean())
    return out


def propose_iba1_nucleus(sig, dapi, pixel_size_um, min_um, max_um, threshold,
                         dapi_rank=0.80, radius_um=2.0, explain=None,
                         **_ignored):
    """The stain proposes, the nuclear stain confirms.

    Difference-of-Gaussians on the cell stain is the best proposer measured
    on this study -- about 94% of real picks at eight candidates each --
    and its false alarms are mostly process crossings and bright patches,
    which have no nucleus under them. A microglia does.

    `dapi_rank` is how nuclear a candidate has to look to survive, as a
    rank within the image: 0.8 means the nuclear stain under it must be
    brighter than 80% of that image. Raising it filters harder and costs
    recall; the sweep measures both.
    """
    cands = propose(sig, pixel_size_um, min_um, max_um, threshold)
    if explain is not None:
        explain['candidates'] = len(cands)
    if len(cands) == 0:
        if explain is not None:
            explain['kept'] = 0
        return np.empty((0, 2))
    sup = dapi_support(dapi, cands, pixel_size_um, radius_um)
    keep = cands[sup >= dapi_rank]
    if explain is not None:
        explain['kept'] = len(keep)
        explain['median_support'] = float(np.median(sup)) if len(sup) else 0.0
    return keep if len(keep) else np.empty((0, 2))


def propose_dapi(sig, dapi, pixel_size_um, min_area_um2, sig_scale=1.0,
                 dapi_scale=1.0, explain=None):
    """Candidate soma centres from DAPI nuclei sitting on enough IBA1.

    A microglial soma has a nucleus, so a blob of stain with nothing under it
    is debris, a process crossing or an artefact -- which is a distinction the
    intensity structure alone cannot make.

    Labels the NUCLEI rather than the stain: processes connect neighbouring
    cells, so one IBA1 component is often several cells, and taking its
    centroid would propose a single point somewhere between them. One
    candidate per nucleus keeps them separate.

    Both thresholds are Otsu per image, because the channels here vary enough
    between images that one fixed level cannot serve.
    """
    from scipy import ndimage as _ndi
    from skimage.filters import threshold_otsu

    def _mask(ch, scale):
        pos = ch[ch > 0]
        if pos.size == 0 or pos.min() == pos.max():
            return np.zeros(ch.shape, bool), 0.0
        t = float(threshold_otsu(pos)) * float(scale)
        return ch > t, t

    sm, t_s = _mask(sig, sig_scale)
    dm, t_d = _mask(dapi, dapi_scale)
    E = explain if explain is not None else {}
    E.update(stain_thr=t_s, stain_frac=float(sm.mean()),
             dapi_thr=t_d, dapi_frac=float(dm.mean()))
    if not sm.any() or not dm.any():
        E['stopped'] = 'nothing passed one of the thresholds'
        return np.empty((0, 2))

    lab_s, n_s = _ndi.label(sm)
    if n_s == 0:
        E['stopped'] = 'no stained component at all'
        return np.empty((0, 2))
    sizes = np.bincount(lab_s.ravel())
    min_px = max(int(min_area_um2 / (pixel_size_um ** 2)), 1)
    E.update(stain_components=int(n_s),
             big_enough=int((sizes[1:] >= min_px).sum()),
             biggest_um2=float(sizes[1:].max() * pixel_size_um ** 2)
             if n_s else 0.0, need_px=min_px)

    lab_d, n_d = _ndi.label(dm)
    E['nuclei'] = int(n_d)
    if n_d == 0:
        E['stopped'] = 'no nuclei'
        return np.empty((0, 2))
    # The IBA1 component each nucleus sits on, by majority of its pixels.
    out = []
    objs = _ndi.find_objects(lab_d)
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        sub_d = lab_d[sl] == i
        under = lab_s[sl][sub_d]
        under = under[under > 0]
        if under.size == 0:
            E['no_stain_under'] = E.get('no_stain_under', 0) + 1
            continue                      # nucleus with no stain on it
        comp = np.bincount(under).argmax()
        if sizes[comp] < min_px:
            E['stain_too_small'] = E.get('stain_too_small', 0) + 1
            continue                      # the stain there is too small
        ys, xs = np.nonzero(sub_d)
        out.append((ys.mean() + sl[0].start, xs.mean() + sl[1].start))
    return np.asarray(out) if out else np.empty((0, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--timepoints', nargs='*', default=['.'])
    ap.add_argument('--image-subdir', default='Image Storage Directory')
    ap.add_argument('--channel', type=int, default=1,
                    help='1-based channel holding the microglia stain')
    ap.add_argument('--pixel-size', type=float, default=0.1046)
    ap.add_argument('--min-soma-um', type=float, default=5.0)
    ap.add_argument('--max-soma-um', type=float, default=14.0)
    ap.add_argument('--threshold', type=float, default=0.02,
                    help='blob response floor; lower proposes more (dog only)')
    ap.add_argument('--nms-um', type=float, default=0.0,
                    help='merge candidates closer together than this, keeping '
                         'the brightest. The detector runs at several scales, '
                         'so one soma can arrive as two or three candidates; '
                         'about one soma radius is a sensible value')
    ap.add_argument('--sweep', action='store_true',
                    help='try a grid of --threshold and --nms-um values and '
                         'report recall against candidates per pick for each, '
                         'instead of measuring one setting')
    ap.add_argument('--join-um', type=float, default=1.0,
                    help='how far each mask is grown before they are '
                         'intersected (coloc). The stain marks cytoplasm and '
                         'the nucleus sits inside it, so a strict overlap '
                         'meets only in the rim between them and shatters')
    ap.add_argument('--thresh-mode', default='otsu3',
                    choices=('otsu2', 'otsu3', 'percentile'),
                    help='how each channel is thresholded. otsu2 and otsu3 '
                         'both land unusably on about a third of these '
                         'images; percentile keeps the brightest N%% whatever '
                         'the exposure')
    ap.add_argument('--dapi-pct', type=float, default=88.0,
                    help='percentile of the nuclear channel kept as nuclei')
    ap.add_argument('--stain-pct', type=float, default=90.0,
                    help='percentile of the cell channel kept as stain. The '
                         'signal in these images lives in the top few per '
                         'cent: a median of 8 against a 99th percentile of '
                         '115. Raising it finds only the brightest cells; '
                         'one field is often half bright and half dim, so a '
                         'looser threshold is what reaches the dim half')
    ap.add_argument('--otsu-classes', type=int, default=3,
                    help='populations Otsu splits the histogram into. Two '
                         'assumes background and signal; a tissue section '
                         'also has the tissue itself, and the upper of the '
                         'two thresholds three classes give is the one that '
                         'isolates the bright structures')
    ap.add_argument('--soma-um', type=float, default=8.8,
                    help='typical soma diameter, for the coverage disc')
    ap.add_argument('--dapi-rank', type=float, default=0.80,
                    help='for --method nucleus: how bright the nuclear '
                         'stain under a candidate must be, as a rank within '
                         'that image. tools/sweep_nucleus_filter.py measures '
                         'what each setting costs and buys, in one pass')
    ap.add_argument('--nucleus-radius-um', type=float, default=2.0,
                    help='radius of the disc the nuclear stain is read in')
    ap.add_argument('--method', default='dog',
                    choices=('dog', 'dapi', 'blobness', 'coloc', 'nucleus'),
                    help="dog = difference-of-Gaussians on the stain alone. "
                         "dapi = a nucleus sitting on enough stain. "
                         "blobness = Hessian shape, which answers whether "
                         "something is blob-shaped rather than merely bright. "
                         "coloc = where the cell stain and the nuclear stain "
                         "overlap, each dilated by half the join distance "
                         "first so the cytoplasm and the nucleus it wraps "
                         "actually meet, then anything too small to be a "
                         "cell thrown away.")
    ap.add_argument('--dapi-channel', type=int, default=3,
                    help='1-based nuclear channel (dapi method)')
    ap.add_argument('--min-area-um2', type=float, default=20.0,
                    help='smallest patch of stain under a nucleus to accept '
                         '(dapi method)')
    ap.add_argument('--sig-scale', type=float, default=1.0,
                    help='multiplies the stain threshold; below 1 keeps more')
    ap.add_argument('--dapi-scale', type=float, default=1.0,
                    help='multiplies the nuclear threshold')
    ap.add_argument('--tolerance-um', type=float, default=4.0,
                    help='how close a candidate must land to count as finding '
                         'a pick')
    ap.add_argument('--limit', type=int, default=0,
                    help='stop after N images, for a quick look')
    ap.add_argument('--explain', type=int, default=0, metavar='N',
                    help='for the first N images, print why the dapi method '
                         'proposed what it did: the thresholds it chose, how '
                         'much passed them, and what rejected each nucleus')
    ap.add_argument('--dump-overlay', type=int, default=0, metavar='N',
                    help='write a PNG for the first N images showing the '
                         'candidates as yellow rings and your picks as white '
                         'crosses. Every advance in this detector came from '
                         'looking at an image; the tables only say that '
                         'something is wrong, not what.')
    ap.add_argument('--overlay-dir', default='soma_overlays',
                    help='where --dump-overlay writes its PNGs')
    ap.add_argument('--diagnose', action='store_true',
                    help='measure the somas you actually outlined, and how '
                         'far each pick fell from the nearest candidate. Run '
                         'this when recall is low: it says whether the size '
                         'range is wrong, the tolerance is too tight, or the '
                         'detector is simply not finding cells.')
    a = ap.parse_args()

    # Which copy of this file is running. A stale copy in Downloads produces
    # a full, plausible-looking table from the previous method, and nothing
    # in the output says so -- this line does.
    try:
        import hashlib
        _fp = hashlib.sha1(
            open(os.path.abspath(__file__), 'rb').read()).hexdigest()[:8]
        print(f"check_soma_candidates {_fp}  ({os.path.abspath(__file__)})")
    except Exception:
        pass

    _MODE[0] = a.thresh_mode
    _PCT[0], _PCT[1] = a.dapi_pct, a.stain_pct

    tol_px = a.tolerance_um / a.pixel_size
    if a.sweep:
        if a.method == 'coloc':
            grid_t = (85.0, 88.0, 90.0, 93.0, 96.0)   # stain percentiles
        elif a.method == 'blobness':
            grid_t = (0.02, 0.05, 0.10, 0.20, 0.35)
        else:
            grid_t = (0.01, 0.02, 0.04, 0.08, 0.15)
        if a.method == 'coloc':
            def _prop(im, px, lo, hi, t, _dap=None):
                # the swept value is the stain percentile, which is what
                # actually decides how much is proposed
                return propose_coloc(im, _dap, px, a.min_area_um2, a.join_um,
                                     t, a.dapi_pct)
        else:
            _prop = (propose_blobness if a.method == 'blobness' else propose)
        grid_n = (0.0, 3.0, 4.4, 6.0)
        acc = {(t, nn): [0, 0, 0] for t in grid_t for nn in grid_n}
        tol_px = a.tolerance_um / a.pixel_size
        n_img = 0
        for tp in a.timepoints:
            somas_dir = os.path.join(a.root, tp, 'Output', 'somas')
            img_idx = index_images(os.path.join(a.root, tp, a.image_subdir))
            picks = picks_by_image(somas_dir)
            for i, (base, pts) in enumerate(sorted(picks.items())):
                if a.limit and i >= a.limit:
                    break
                path = lookup_image(base, img_idx)
                if path is None:
                    continue
                try:
                    img = load_channel(path, a.channel)
                except Exception:
                    continue
                n_img += 1
                pa = np.asarray(pts, dtype=float)
                dap_s = None
                if a.method == 'coloc':
                    try:
                        dap_s = load_channel(path, a.dapi_channel)
                    except Exception:
                        continue
                for t in grid_t:
                    base_c = (_prop(img, a.pixel_size, a.min_soma_um,
                                    a.max_soma_um, t, dap_s)
                              if a.method == 'coloc'
                              else _prop(img, a.pixel_size, a.min_soma_um,
                                         a.max_soma_um, t))
                    for nn in grid_n:
                        cc = merge_near(base_c, img, a.pixel_size, nn)
                        found = 0
                        for (r, c) in pts:
                            if len(cc):
                                d = np.hypot(cc[:, 0] - r, cc[:, 1] - c)
                                if d.min() <= tol_px:
                                    found += 1
                        rec = acc[(t, nn)]
                        rec[0] += len(pts)
                        rec[1] += found
                        rec[2] += len(cc)
                if n_img % 5 == 0:
                    print(f"    {n_img} images swept")
        if not n_img:
            sys.exit("Nothing swept. Here is what was found where:\n\n"
                     + explain_empty(a.root, a.timepoints, a.image_subdir))
        print(f"\n{'=' * 64}")
        print(f"Detector sweep ({a.method}) over {n_img} images, matching "
              f"within {a.tolerance_um:g} µm")
        print(f"  {'stain pct' if a.method == 'coloc' else 'threshold':>10} "
              f"{'merge µm':>9} {'recall':>8} "
              f"{'cands/pick':>11} {'cands/image':>12}")
        for t in grid_t:
            for nn in grid_n:
                p_, f_, c_ = acc[(t, nn)]
                if not p_:
                    continue
                print(f"  {t:>10.2f} {nn:>9.1f} {100 * f_ / p_:7.1f}% "
                      f"{c_ / p_:10.1f} {c_ / n_img:11.1f}")
        print(f"\n  What to look for: the row with the fewest candidates per")
        print(f"  pick at the recall you need. Merging should cut the count")
        print(f"  with little loss -- where it costs recall, it is collapsing")
        print(f"  cells that genuinely sit that close together.")
        if a.diagnose:
            print(f"\n  --diagnose does not apply to a sweep: it measures "
                  f"your somas\n  and the distance from each pick to the "
                  f"nearest candidate, which\n  needs one setting, not "
                  f"twenty. Run the same command without\n  --sweep to get "
                  f"it.")
        return

    total_picks = total_found = total_cands = 0
    per_image = []
    explained = []    # per-image workings of the dapi method
    nearest = []      # µm from each pick to the closest candidate
    diam = []         # equal-area diameter of each outlined soma, µm
    for tp in a.timepoints:
        somas_dir = os.path.join(a.root, tp, 'Output', 'somas')
        img_idx = index_images(os.path.join(a.root, tp, a.image_subdir))
        picks = picks_by_image(somas_dir)
        if not picks:
            print(f"  [{tp}] no somas folder at {somas_dir}")
            continue
        print(f"  [{tp}] {sum(len(v) for v in picks.values())} picks across "
              f"{len(picks)} images")
        for i, (base, pts) in enumerate(sorted(picks.items())):
            if a.limit and i >= a.limit:
                break
            path = lookup_image(base, img_idx)
            if path is None:
                continue
            try:
                img = load_channel(path, a.channel)
            except Exception as e:
                print(f"    {base}: {e}")
                continue
            if a.method == 'dapi':
                try:
                    dap = load_channel(path, a.dapi_channel)
                except Exception as e:
                    print(f"    {base}: nuclear channel — {e}")
                    continue
                ex = {}
                cands = propose_dapi(img, dap, a.pixel_size, a.min_area_um2,
                                     a.sig_scale, a.dapi_scale, explain=ex)
                if a.explain and len(explained) < a.explain:
                    explained.append((base, len(pts), len(cands), ex))
            elif a.method == 'coloc':
                try:
                    dap = load_channel(path, a.dapi_channel)
                except Exception as e:
                    print(f"    {base}: nuclear channel — {e}")
                    continue
                ex = {}
                cands = propose_coloc(img, dap, a.pixel_size, a.min_area_um2,
                                      a.join_um, a.stain_pct, a.dapi_pct,
                                      explain=ex)
                if a.explain and len(explained) < a.explain:
                    explained.append((base, len(pts), len(cands), ex))
            elif a.method == 'nucleus':
                try:
                    dap = load_channel(path, a.dapi_channel)
                except Exception as e:
                    print(f"    {base}: nuclear channel — {e}")
                    continue
                ex = {}
                cands = propose_iba1_nucleus(
                    img, dap, a.pixel_size, a.min_soma_um, a.max_soma_um,
                    a.threshold, a.dapi_rank, a.nucleus_radius_um,
                    explain=ex)
                cands = merge_near(cands, img, a.pixel_size, a.nms_um)
                if a.explain and len(explained) < a.explain:
                    explained.append((base, len(pts), len(cands), ex))
            elif a.method == 'blobness':
                cands = propose_blobness(img, a.pixel_size, a.min_soma_um,
                                         a.max_soma_um, a.threshold)
                cands = merge_near(cands, img, a.pixel_size, a.nms_um)
            else:
                cands = propose(img, a.pixel_size, a.min_soma_um,
                                a.max_soma_um, a.threshold)
                cands = merge_near(cands, img, a.pixel_size, a.nms_um)
            found = 0
            for (r, c) in pts:
                if len(cands):
                    d = np.hypot(cands[:, 0] - r, cands[:, 1] - c)
                    if d.min() <= tol_px:
                        found += 1
            for (r, c) in pts:
                if len(cands):
                    d = np.hypot(cands[:, 0] - r, cands[:, 1] - c)
                    nearest.append(float(d.min()) * a.pixel_size)
                else:
                    nearest.append(float('inf'))
            if a.diagnose:
                for (r, c) in pts:
                    for ext in ('tif', 'tiff'):
                        q = os.path.join(somas_dir,
                                         f"{base}_soma_{r}_{c}_soma.{ext}")
                        if os.path.exists(q):
                            try:
                                mk = np.squeeze(
                                    np.asarray(tifffile.imread(q))) > 0
                                n = int(mk.sum())
                                if n:
                                    # diameter of the circle of equal area
                                    diam.append(
                                        2.0 * np.sqrt(n / np.pi)
                                        * a.pixel_size)
                            except Exception:
                                pass
                            break
            if a.dump_overlay and len(per_image) < a.dump_overlay:
                try:
                    _d = dap if a.method in ('dapi', 'coloc') else img
                    save_overlay(
                        os.path.join(a.overlay_dir, f"{base}.png"),
                        img, _d, cands, pts, a.pixel_size)
                except Exception as e:
                    print(f"    {base}: could not draw overlay — {e}")
            total_picks += len(pts)
            total_found += found
            total_cands += len(cands)
            per_image.append((base, len(pts), len(cands), found))
            if (i + 1) % 10 == 0:
                print(f"    {i + 1} images: recall so far "
                      f"{100 * total_found / max(total_picks, 1):.1f}%")

    if not total_picks:
        sys.exit("Nothing scanned. Here is what was found where:\n\n"
                 + explain_empty(a.root, a.timepoints, a.image_subdir))

    print(f"\n{'=' * 60}")
    print(f"Method: {a.method}" + (f", nucleus on >= {a.min_area_um2:g} µm² "
                                   f"of stain" if a.method == 'dapi' else ""))
    print(f"Proposal recall over {total_picks} picks in {len(per_image)} images")
    print(f"  found by a candidate within {a.tolerance_um:g} µm: "
          f"{total_found}  ({100 * total_found / total_picks:.1f}%)")
    print(f"  candidates proposed: {total_cands}  "
          f"({total_cands / max(total_picks, 1):.1f} per pick)")
    print(f"  your picks per image: median "
          f"{np.median([p for _, p, _, _ in per_image]):.0f}, range "
          f"{min(p for _, p, _, _ in per_image)}–"
          f"{max(p for _, p, _, _ in per_image)}")
    print(f"  candidates per image: median "
          f"{np.median([c for _, _, c, _ in per_image]):.0f}")

    worst = sorted(per_image, key=lambda t: (t[3] / max(t[1], 1)))[:5]
    print(f"\n  Images where the fewest picks were proposed:")
    for base, n, c, f in worst:
        print(f"    {100 * f / max(n, 1):5.1f}%  {f}/{n} of your picks, "
              f"{c} candidates   {base[:46]}")

    if explained:
        print(f"\n{'=' * 60}")
        print(f"How the {a.method} method reached its answer, per image:")
        for base, n_picks, n_cands, e in explained:
            print(f"\n  {base[:54]}")
            print(f"    you picked {n_picks}, it proposed {n_cands}")
            print(f"    stain  threshold {e.get('stain_thr', 0):7.1f}  "
                  f"{100 * e.get('stain_frac', 0):5.1f}% of pixels pass")
            print(f"    nuclei threshold {e.get('dapi_thr', 0):7.1f}  "
                  f"{100 * e.get('dapi_frac', 0):5.1f}% of pixels pass"
                  + (f", {e['nuclei']} nuclei found" if 'nuclei' in e else ""))
            if 'overlap_objects' in e:
                print(f"    overlaps {e['overlap_objects']}, of which "
                      f"{e.get('big_enough', 0)} reach {a.min_area_um2:g} µm²; "
                      f"biggest {e.get('biggest_um2', 0):.0f} µm²")
                if e.get('too_small'):
                    print(f"    dropped {e['too_small']} as too small to be "
                          f"a cell")
            if 'nuclei_raw' in e:
                print(f"    nuclei {e['nuclei_raw']} found, "
                      f"{e.get('nuclei_sized', 0)} of a plausible size "
                      f"({a.nuc_min_um:g}-{a.nuc_max_um:g} µm)")
            if e.get('rejected_uncovered'):
                print(f"    rejected {e['rejected_uncovered']} nuclei with "
                      f"under {100 * a.coverage:.0f}% of their disc stained")
            if 'stain_components' in e:
                print(f"    stained pieces {e['stain_components']}, of which "
                      f"{e['big_enough']} reach {a.min_area_um2:g} µm² "
                      f"({e['need_px']} px); biggest is "
                      f"{e.get('biggest_um2', 0):.0f} µm²")
            if e.get('no_stain_under'):
                print(f"    rejected {e['no_stain_under']} nuclei with no "
                      f"stain under them")
            if e.get('stain_too_small'):
                print(f"    rejected {e['stain_too_small']} nuclei whose "
                      f"stain was under {a.min_area_um2:g} µm²")
            if e.get('stopped'):
                print(f"    stopped: {e['stopped']}")

    if a.diagnose:
        print(f"\n{'=' * 60}")
        if diam:
            q = np.percentile(diam, [5, 25, 50, 75, 95])
            print(f"Somas you actually outlined ({len(diam)} of them), "
                  f"equal-area diameter in µm:")
            print(f"  5th {q[0]:.1f}   25th {q[1]:.1f}   median {q[2]:.1f}   "
                  f"75th {q[3]:.1f}   95th {q[4]:.1f}")
            print(f"  -> --min-soma-um {max(q[0] - 1, 1):.0f} "
                  f"--max-soma-um {q[4] + 2:.0f} covers 90% of them; "
                  f"you searched {a.min_soma_um:g}–{a.max_soma_um:g}")
            if q[2] < a.min_soma_um or q[2] > a.max_soma_um:
                print("  The size range MISSES the median soma entirely. "
                      "That alone would explain the recall.")
        if nearest:
            q = np.percentile(nearest, [25, 50, 75, 90])
            print(f"\nDistance from each pick to the nearest candidate, µm:")
            print(f"  25th {q[0]:.1f}   median {q[1]:.1f}   75th {q[2]:.1f}   "
                  f"90th {q[3]:.1f}      (tolerance was {a.tolerance_um:g})")
            near = 100 * np.mean(np.asarray(nearest) <= a.tolerance_um * 2)
            print(f"  within twice the tolerance: {near:.0f}%")
            if q[1] > a.tolerance_um and q[1] <= a.tolerance_um * 2.5:
                print("  Most picks have a candidate just outside the "
                      "tolerance. A click sits off-centre\n  from the soma it "
                      "marks, so this is probably the tolerance, not the "
                      "detector.")
            elif q[1] > a.tolerance_um * 2.5:
                print("  Candidates are nowhere near the picks. That is a "
                      "detection problem, or the\n  picks are being matched "
                      "against the wrong image.")

    # Recall depends entirely on how close a candidate has to land, and that
    # number was a guess. Show the curve instead of one point on it: a match
    # within about a soma radius is the same cell, and beyond a diameter it
    # may well be the neighbour.
    if nearest:
        arr = np.asarray(nearest)
        med_d = float(np.median(diam)) if diam else None
        print(f"\n  Recall against how close a candidate must land:")
        for t in (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
            note = ''
            if med_d:
                grid = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
                if t == min(grid, key=lambda g: abs(g - med_d / 2)):
                    note = f'   <- one soma radius ({med_d / 2:.1f} µm)'
                elif t == min(grid, key=lambda g: abs(g - med_d)):
                    note = (f'   <- one soma diameter ({med_d:.1f} µm); '
                            f'beyond this a match may be the neighbour')
            print(f"    within {t:4.1f} µm: "
                  f"{100 * float((arr <= t).mean()):5.1f}%{note}")

    print(f"\n{'=' * 60}")
    # Judge at a distance scaled to the cells, not at whatever was passed in.
    # A click does not land on the centroid of what it marks, so the question
    # is whether a candidate fell on the same CELL -- about two thirds of a
    # diameter. Fixed at 4 µm this tool called a 98% detector unusable.
    if nearest and diam:
        match_um = 0.6 * float(np.median(diam))
        r = float((np.asarray(nearest) <= match_um).mean())
        print(f"Judged at {match_um:.1f} µm — about two thirds of your median "
              f"soma, so a candidate\n  that close is on the same cell. "
              f"Recall {100 * r:.1f}%.")
    else:
        match_um = a.tolerance_um
        r = total_found / total_picks
        print(f"Judged at the {match_um:g} µm passed in. Add --diagnose to "
              f"measure your somas and\n  judge against their real size "
              f"instead.")
    if r >= 0.95:
        print("  The proposal step is not the limit. A classifier trained on")
        print("  these candidates could reach most of your picks.")
    elif r >= 0.85:
        print("  Usable, but a tenth of your cells are already out of reach.")
        print("  Try --threshold lower, or widen --min-soma-um/--max-soma-um,")
        print("  before training anything on top of this.")
    else:
        print("  Too low to build on: the detector is missing cells you took,")
        print("  and no classifier can get them back. Worth checking the size")
        print("  range against a real soma before changing anything else.")
    per_pick = total_cands / max(total_picks, 1)
    print(f"  Per-pick candidate count matters too: at {per_pick:.1f} per pick")
    if total_cands >= total_picks:
        print(f"  the classifier must reject "
              f"{100 * (1 - total_picks / max(total_cands, 1)):.0f}% of what "
              f"it sees.")
    else:
        print(f"  there are fewer candidates than picks, so most cells are "
              f"not being\n  proposed at all and no classifier is the "
              f"missing piece.")


if __name__ == '__main__':
    main()
