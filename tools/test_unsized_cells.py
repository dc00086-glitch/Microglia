#!/usr/bin/env python3
"""Fail if a cell the sizing model could not decide leaves no trace.

A cell with no approved mask is never measured, so it used to leave the
results file with no row and nothing to say it had been picked. That is
not evenly spread: the model is least sure about the biggest, bushiest
cells, so the cells that vanished were the large ones -- and when one
treatment group holds more large cells than the other, losing them moves
the group means apart by itself. A filter correlated with both the
measurement and the group label manufactures a treatment effect, and it is
the one failure that cannot be seen in the results afterwards.

Pinned here:
  - a cell with no accepted size keeps the model's best guess
  - with no proposal at all, it keeps the largest size that was grown
  - a cell that already has a size is untouched, and its spare rungs are
    still rejected
  - a cell with no masks is left alone, not invented
  - the kept rows are flagged, and the flag column only appears when
    something is flagged
  - soma_counts.csv says how many cells were marked against how many were
    measured, because a count off the results file is the second number

    python3 tools/test_unsized_cells.py
"""
import os
import sys
import csv
import tempfile

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    import numpy as np
    from PyQt5.QtWidgets import QApplication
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


def build(n_somas=3):
    """One image, n_somas cells, three grown sizes each, nothing decided."""
    gui = mmps.MicrogliaAnalysisGUI()
    gui.masks_dir = None
    gui.output_dir = None
    masks, somas, sids = [], [], []
    for si in range(n_somas):
        somas.append((float(10 + 20 * si), float(10 + 20 * si)))
        sids.append(f's{si}')
        for area in SIZES:
            masks.append({'soma_id': f's{si}', 'soma_idx': si,
                          'target_area_um2': area, 'approved': None,
                          'mask': np.ones((4, 4), dtype=np.uint8)})
    gui.images['a.tif'] = {
        'raw_path': '/x/a.tif', 'processed': None, 'processed_path': None,
        'somas': somas, 'soma_ids': sids, 'soma_groups': [],
        'soma_outlines': [], 'masks': masks, 'status': 'masks_generated',
        'selected': True, 'animal_id': 'YR 1-0', 'treatment': 'Vehicle',
        'region': 'Cortex', 'timepoint': '1d', 'rolling_ball_radius': 50,
        'pixel_size': None}
    gui._mq_proposals = {}
    gui._flatten_masks()
    return gui


def leftovers(gui):
    return [f for f in gui.all_masks_flat
            if f['mask_data'].get('approved') is None
            and not f['mask_data'].get('duplicate', False)]


def sizes_of(gui, sid, state=True):
    return sorted(m['target_area_um2'] for m in gui.images['a.tif']['masks']
                  if m['soma_id'] == sid and m.get('approved') is state)


def main():
    app = QApplication([])
    fails = []

    # --- the model's own proposal is used when its confidence fell short ---
    gui = build()
    gui._mq_proposals[('a.tif', 's1')] = {'chosen': 200, 'confidence': 0.3}
    kept = gui._keep_unsized_cells(leftovers(gui))
    if kept != 3:
        fails.append(f"kept {kept} cells, expected all 3")
    got = sizes_of(gui, 's1')
    if got != [100, 200]:
        fails.append(f"s1 kept {got}, expected the proposed 200 and below")
    if sizes_of(gui, 's1', False) != [300]:
        fails.append("the size above the proposal was not rejected")
    if not all(m.get('size_unreviewed') for m in gui.images['a.tif']['masks']
               if m['soma_id'] == 's1' and m.get('approved') is True):
        fails.append("a kept row was not flagged size_unreviewed")

    # --- no single size cleared the bar: use the one it scored highest ----
    # Taking the largest grown size instead oversized small cells by 1.4x
    # against the hand measurement, while the model's own picks came in at
    # 1.05 -- its scores are a real answer even when none of them wins.
    gui = build()
    gui._mq_proposals[('a.tif', 's0')] = {
        'chosen': None, 'confidence': 0.2,
        'probs': [(300, 0.11), (200, 0.44), (100, 0.20)]}
    gui._keep_unsized_cells(leftovers(gui))
    if sizes_of(gui, 's0') != [100, 200]:
        fails.append(f"with scores but no winner s0 kept "
                     f"{sizes_of(gui, 's0')}, expected the best-scoring 200 "
                     f"and below")

    # --- no scores at all: then, and only then, the largest grown size ----
    gui = build()
    gui._keep_unsized_cells(leftovers(gui))
    if sizes_of(gui, 's0') != sorted(SIZES):
        fails.append(f"with nothing scored s0 kept {sizes_of(gui, 's0')}, "
                     f"expected every size up to the largest")

    # --- a cell that already has a size is left where it is ---------------
    gui = build()
    for m in gui.images['a.tif']['masks']:
        if m['soma_id'] == 's2' and m['target_area_um2'] == 100:
            m['approved'] = True
    kept = gui._keep_unsized_cells(leftovers(gui))
    if sizes_of(gui, 's2') != [100]:
        fails.append(f"s2 was re-sized to {sizes_of(gui, 's2')}; a decided "
                     f"cell must not be touched")
    if any(m.get('size_unreviewed') for m in gui.images['a.tif']['masks']
           if m['soma_id'] == 's2'):
        fails.append("a cell that was already sized got flagged")
    if kept != 2:
        fails.append(f"kept {kept} cells, expected only the 2 undecided ones")

    # --- a cell with no masks at all is not invented ----------------------
    gui = build()
    gui.images['a.tif']['masks'] = [
        m for m in gui.images['a.tif']['masks'] if m['soma_id'] != 's0']
    gui._flatten_masks()
    gui._keep_unsized_cells(leftovers(gui))
    if any(m['soma_id'] == 's0' for m in gui.images['a.tif']['masks']):
        fails.append("a mask was created for a cell that had none")

    # --- the flag reaches the results, and only when it is set ------------
    gui = build()
    gui._keep_unsized_cells(leftovers(gui))
    rows = [{'image_name': 'a', 'soma_id': 's0', 'target_area_um2': 300}]
    gui._flag_unreviewed_sizes(rows)
    if rows[0].get('size_unreviewed') != 'no size proposed':
        fails.append(f"a cell the model proposed nothing for is flagged "
                     f"{rows[0].get('size_unreviewed')!r}")

    # The model's own size, held back by the threshold, is different
    # evidence from a rule of thumb, and the two must not read the same.
    gui = build()
    gui._mq_proposals[('a.tif', 's1')] = {'chosen': 200, 'confidence': 0.3}
    gui._keep_unsized_cells(leftovers(gui))
    rows = [{'image_name': 'a', 'soma_id': 's1', 'target_area_um2': 200}]
    gui._flag_unreviewed_sizes(rows)
    if rows[0].get('size_unreviewed') != 'low confidence':
        fails.append(f"a cell the model did size is flagged "
                     f"{rows[0].get('size_unreviewed')!r}")

    gui = build()
    for m in gui.images['a.tif']['masks']:
        m['approved'] = True            # an ordinary reviewed run
    rows = [{'image_name': 'a', 'soma_id': 's0', 'target_area_um2': 300}]
    gui._flag_unreviewed_sizes(rows)
    if 'size_unreviewed' in rows[0]:
        fails.append("a hand-reviewed run gained a size_unreviewed column")

    # --- the counts say how many cells were there, not how many survived --
    gui = build()
    with tempfile.TemporaryDirectory() as out:
        gui.output_dir = out
        gui._pipeline_quiet = True      # no popup in the harness
        gui._write_cell_audit(
            [{'image_name': 'a', 'soma_id': 's0', 'target_area_um2': 300}])
        path = os.path.join(out, 'soma_counts.csv')
        if not os.path.exists(path):
            fails.append("soma_counts.csv was not written")
        else:
            row = next(iter(csv.DictReader(open(path))))
            if row['somas_marked'] != '3' or row['cells_measured'] != '1':
                fails.append(f"counts read {row['somas_marked']} marked / "
                             f"{row['cells_measured']} measured, expected 3/1")
            if row['cells_lost'] != '2':
                fails.append(f"cells_lost read {row['cells_lost']}, wanted 2")
        miss = os.path.join(out, 'cells_not_measured.csv')
        if not os.path.exists(miss):
            fails.append("cells_not_measured.csv was not written")
        else:
            got = {r['soma_id'] for r in csv.DictReader(open(miss))}
            if got != {'s1', 's2'}:
                fails.append(f"missing cells listed as {sorted(got)}, "
                             f"expected s1 and s2")

    if fails:
        print("FAIL")
        for f in fails:
            print("  " + f)
        sys.exit(1)
    print("OK: an undecided cell keeps a size, is flagged, and is counted")


if __name__ == '__main__':
    main()
