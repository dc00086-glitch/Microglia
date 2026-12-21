#!/usr/bin/env python3
"""Fail if mask QA acts on the wrong cell, or fights the user's zoom.

Grid view lays out one soma's whole size ladder; single view shows one mask.
Approve used to work off mask_qa_idx in both, but the grid does not move that
index -- it tracks the soma separately. So in grid view Approve accepted
whatever the index still pointed at, normally the very first soma of the run,
while the soma on screen kept its unreviewed state and the grid stayed put. It
reads as Approve skipping the mask, and the cells it did accept were never
looked at. Reject had a grid branch all along; Approve did not.

Also pinned here: approving cascades to the smaller masks of the same soma,
and the array the paint/erase tools edit is the same array that gets exported
-- if those ever stop being one object, edits are silently dropped at save.

    python3 tools/test_qa_approve.py
"""
import os
import sys

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    import numpy as np
    from PyQt5.QtWidgets import QApplication, QDialog
    from PyQt5.QtCore import QTimer
except ImportError as e:
    print(f"SKIP: needs PyQt5 and numpy ({e})")
    sys.exit(0)

import importlib.util
spec = importlib.util.spec_from_file_location(
    'mmps', os.path.join(ROOT, 'MMPSv2.12.py'))
mmps = importlib.util.module_from_spec(spec)
sys.modules['mmps'] = mmps
spec.loader.exec_module(mmps)

SIZES = (300, 200, 100)
RADII = {300: 9, 200: 7, 100: 4}


def build(app, n_somas=4):
    """A QA session on one image with n_somas cells, three mask sizes each."""
    gui = mmps.MicrogliaAnalysisGUI()
    gui.masks_dir = None
    gui.output_dir = None
    proc = (np.random.rand(120, 120) * 255).astype(np.uint8)
    yy, xx = np.ogrid[:120, :120]
    masks, somas, sids = [], [], []
    for si in range(n_somas):
        r = c = 15 + 25 * si
        somas.append((float(r), float(c)))
        sids.append(f's{si}')
        for area in SIZES:
            rad = RADII[area]
            masks.append({'soma_id': f's{si}', 'soma_idx': si,
                          'target_area_um2': area, 'approved': None,
                          'mask': (((yy - r) ** 2 + (xx - c) ** 2) <= rad * rad
                                   ).astype(np.uint8)})
    gui.images['a.tif'] = {
        'raw_path': '/x/a.tif', 'processed': proc, 'processed_path': None,
        'somas': somas, 'soma_ids': sids, 'soma_groups': [],
        'soma_outlines': [], 'masks': masks, 'status': 'masks_generated',
        'selected': True, 'animal_id': '', 'treatment': '', 'region': '',
        'timepoint': '', 'rolling_ball_radius': 50, 'pixel_size': None}
    gui.current_image_name = 'a.tif'
    gui._begin_mask_qa()
    # _begin_mask_qa asks for grid-vs-single in a modal the harness dismisses,
    # so set what choosing a mode would have set.
    gui._qa_grid_soma_idx = 0
    gui._qa_skipped_somas = set()
    gui._qa_grid_edit_return = False
    gui._qa_use_grid = False
    gui.mask_qa_active = True
    gui.mask_qa_idx = 0
    gui._show_current_mask()
    return gui


def approved(gui):
    return {f"{f['mask_data']['soma_id']}@{f['mask_data']['target_area_um2']}"
            for f in gui.all_masks_flat
            if f['mask_data']['approved'] is True}


def main():
    app = QApplication([])

    def reaper():
        w = QApplication.activeModalWidget()
        if w is not None:
            w.reject() if isinstance(w, QDialog) else w.close()

    timer = QTimer()
    timer.timeout.connect(reaper)
    timer.start(40)

    fails = []

    # --- grid view: Approve must act on the soma the grid is showing --------
    gui = build(app)
    gui._qa_use_grid = False
    gui._toggle_qa_mode()                 # into grid
    gui._qa_grid_soma_idx = 2             # user paged to the third cell
    gui._show_qa_grid()
    on_screen = gui._qa_soma_order[gui._qa_grid_soma_idx][1]
    gui.approve_current_mask()
    got = approved(gui)
    want = {f"{on_screen}@{s}" for s in SIZES}
    if got != want:
        fails.append(f"grid Approve on soma {on_screen}: approved {sorted(got)},"
                     f" expected {sorted(want)}")

    # --- single view: Approve cascades to the smaller masks -----------------
    gui = build(app)
    gui.mask_qa_idx = 3                   # s1's largest
    gui._show_current_mask()
    gui.approve_current_mask()
    got = approved(gui)
    want = {f"s1@{s}" for s in SIZES}
    if got != want:
        fails.append(f"single Approve: approved {sorted(got)}, "
                     f"expected {sorted(want)} (largest plus every smaller)")

    # --- paint/erase edits must reach the array that gets exported ----------
    gui = build(app)
    gui.mask_qa_idx = 0
    gui._show_current_mask()
    md = gui.all_masks_flat[gui.mask_qa_idx]['mask_data']
    if gui.mask_label.mask_overlay is not md['mask']:
        fails.append("the painted overlay is a copy, not the mask itself — "
                     "paint/erase edits would be dropped when the mask is saved")
    else:
        before = int(md['mask'].sum())
        gui.mask_label.mask_overlay[0:3, 0:3] = 1      # a paint stroke
        if int(md['mask'].sum()) <= before:
            fails.append("a paint stroke did not change the stored mask")

    # --- a zoom-out is held across the rest of that cell's sizes ------------
    # Zooming out is a decision about the cell, and the next size up or down is
    # the same cell in the same place. Snapping back in on every accept undid
    # that view over and over. It must hold until the cell changes -- and no
    # further, because the next cell is somewhere else and has to be found.
    gui = build(app)
    gui.resize(900, 700)
    gui.mask_label.resize(600, 500)
    gui.qa_autozoom_spin.setValue(4.0)
    gui.mask_qa_idx = 0
    gui._qa_last_shown_soma = None
    gui._show_current_mask()
    if gui.mask_label.zoom_level <= 1.0:
        fails.append("the first mask of a cell did not auto-zoom at all")
    gui._reset_current_zoom()                       # the user presses U
    first_soma = gui.all_masks_flat[0]['mask_data']['soma_id']
    for _ in range(len(SIZES) - 1):                 # the rest of THIS cell
        gui.reject_current_mask()
        md = gui.all_masks_flat[gui.mask_qa_idx]['mask_data']
        if md['soma_id'] != first_soma:
            fails.append("test drifted off the first cell too early")
            break
        if gui.mask_label.zoom_level > 1.0:
            fails.append(f"zoom snapped back to {gui.mask_label.zoom_level:.1f}x "
                         f"on {md['soma_id']}@{md['target_area_um2']} — a "
                         f"zoom-out must hold across one cell's sizes")
            break
    else:
        gui.reject_current_mask()                   # on to the NEXT cell
        md = gui.all_masks_flat[gui.mask_qa_idx]['mask_data']
        if md['soma_id'] == first_soma:
            fails.append("test never reached a second cell")
        elif gui.mask_label.zoom_level <= 1.0:
            fails.append("auto-zoom did not come back for the next cell — a "
                         "new cell is elsewhere and has to be found")

    # --- approving the LAST soma must end the pass, like rejecting does ----
    # _show_qa_grid only advanced while there was a later soma, so on the final
    # one it redrew the finished grid and the click looked like it did nothing.
    # Reject never had the bug: it ends via _qa_grid_next.
    for action, label in ((lambda g: g.approve_current_mask(), 'Approve'),
                          (lambda g: g.reject_current_mask(), 'Reject')):
        gui = build(app, n_somas=2)
        for f in gui.all_masks_flat:          # everything but the last is done
            if f['mask_data']['soma_id'] != 's1':
                f['mask_data']['approved'] = True
                gui._qa_approved_count += 1
        gui._qa_use_grid = True
        gui._qa_grid_soma_idx = len(gui._qa_soma_order) - 1
        gui._show_qa_grid()
        action(gui)
        if gui.mask_qa_active:
            fails.append(f"{label} on the final soma left QA running — the "
                         f"grid redrew instead of finishing the pass")

    # --- Reject still works off the displayed soma in grid view -------------
    gui = build(app)
    gui._qa_use_grid = False
    gui._toggle_qa_mode()
    gui._qa_grid_soma_idx = 1
    gui._show_qa_grid()
    target = gui._qa_soma_order[gui._qa_grid_soma_idx][1]
    gui.reject_current_mask()
    rejected = {f"{f['mask_data']['soma_id']}@{f['mask_data']['target_area_um2']}"
                for f in gui.all_masks_flat
                if f['mask_data']['approved'] is False}
    if rejected != {f"{target}@{s}" for s in SIZES}:
        fails.append(f"grid Reject on soma {target}: rejected {sorted(rejected)}")

    # --- a view change must not move you off the cell you went Back to ------
    # _show_qa_grid skips forward past a cell whose masks are all decided,
    # which is right when the pass is walking itself along but wrong on a plain
    # redraw. Back lands you on a decided cell on purpose; the colour toggle and
    # the view switch redrew without allow_reviewed, so either one jumped ahead
    # again and the Back looked like it had been undone.
    for label, change_view in (
            ('toggling colour', lambda g: g.toggle_color_view()),
            ('switching to single view and back',
             lambda g: (g._toggle_qa_mode(), g._toggle_qa_mode()))):
        gui = build(app, n_somas=3)
        gui._qa_use_grid = True
        gui._qa_grid_soma_idx = 0
        gui._show_qa_grid()
        gui.approve_current_mask()            # cell 1 decided, grid moves on
        moved_to = gui._qa_grid_soma_idx
        gui._qa_grid_back()                   # back onto the decided cell
        back_to = gui._qa_grid_soma_idx
        if back_to >= moved_to:
            fails.append(f"Back did not go back (cell {moved_to + 1} -> "
                         f"{back_to + 1})")
            continue
        change_view(gui)
        if gui._qa_grid_soma_idx != back_to:
            fails.append(f"{label} after Back moved from cell {back_to + 1} to "
                         f"cell {gui._qa_grid_soma_idx + 1} — a view change "
                         f"must only redraw")

    # --- a mask that is not a full-frame image must not crash the grid ------
    # The grid crops every mask as [r1:r2, c1:c2]. One mask that came back off
    # disk as a 1-D array took the whole pass down with an IndexError mid-click.
    # The crop-extent loop only looks at the FIRST mask of the ladder, so pin
    # both positions: a bad first mask and a bad later one fail differently.
    for pos in (0, 1):
        gui = build(app, n_somas=2)
        gui._qa_use_grid = True
        gui._qa_grid_soma_idx = 0
        soma_key = gui._qa_soma_order[0]
        flat_idx = gui._qa_soma_mask_index[soma_key][pos]
        gui.all_masks_flat[flat_idx]['mask_data']['mask'] = \
            np.zeros(400, dtype=np.uint8)
        try:
            gui._show_qa_grid()
        except Exception as e:
            fails.append(f"a 1-D mask at ladder position {pos} crashed the QA "
                         f"grid: {type(e).__name__}: {e}")

    # --- single view always opens on the cell the grid was showing ----------
    # Whichever cell that is and whatever state it is in: the mask it lands on
    # has to belong to that cell, or the two views disagree about where you are.
    for decided in (False, True):
        gui = build(app, n_somas=3)
        gui._qa_use_grid = True
        gui._qa_grid_soma_idx = 1
        want = gui._qa_soma_order[1]
        if decided:
            for fi in gui._qa_soma_mask_index[want]:
                gui.all_masks_flat[fi]['mask_data']['approved'] = True
                gui._qa_approved_count += 1
        gui._toggle_qa_mode()                 # into single view
        flat = gui.all_masks_flat[gui.mask_qa_idx]
        got = (flat['image_name'], flat['mask_data']['soma_id'])
        if got != want:
            fails.append(f"single view opened on {got[1]} when the grid was on "
                         f"{want[1]} ({'decided' if decided else 'unreviewed'})")

    # --- masks read off disk are checked before they are stored -------------
    # Catching it at load names the file; catching it later only names a crash.
    gui = build(app, n_somas=1)
    h, w = gui.images['a.tif']['processed'].shape[:2]
    for label, arr, want_ok in (
            ('1-D', np.zeros(h * w, dtype=np.uint8), False),
            ('wrong-sized', np.zeros((h // 2, w), dtype=np.uint8), False),
            ('one-page stack', np.ones((1, h, w), dtype=np.uint8), True),
            ('one-sample plane', np.ones((h, w, 1), dtype=np.uint8), True),
            ('plain 2-D', np.ones((h, w), dtype=np.uint8), True)):
        got = gui._mask_array_from_tiff(arr, 'a.tif', f'{label}.tif')
        if want_ok and (got is None or got.shape != (h, w)):
            fails.append(f"a {label} mask came back as "
                         f"{None if got is None else got.shape}, wanted {(h, w)}")
        elif not want_ok and got is not None:
            fails.append(f"a {label} mask was accepted as {got.shape} — it "
                         f"cannot be cropped or measured")

    # --- the space bar must not approve anything ---------------------------
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QKeyEvent
    gui = build(app, n_somas=2)
    gui.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Space, Qt.NoModifier))
    if any(f['mask_data']['approved'] is not None for f in gui.all_masks_flat):
        fails.append("pressing Space approved a mask; that binding was removed")
    gui.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_A, Qt.NoModifier))
    if not any(f['mask_data']['approved'] is True for f in gui.all_masks_flat):
        fails.append("pressing A no longer approves — removing Space took the "
                     "A binding with it")

    if fails:
        print("FAIL")
        for f in fails:
            print("  " + f)
        sys.exit(1)
    print("OK: QA acts on the cell on screen and keeps the zoom you chose")


if __name__ == '__main__':
    main()
