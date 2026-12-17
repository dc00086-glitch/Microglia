#!/usr/bin/env python3
"""Clicking a mark removes it, and everything keyed to its position moves.

Automatic picking marks things that are not cells, so they have to come off
by clicking them. The deletion itself is easy; the bookkeeping is not.
Everything about a soma -- its id, its group, its ML confidence, any outline
already drawn -- is keyed to its POSITION in the image's lists. Remove one
from the middle without renumbering the rest and every remaining entry
describes its neighbour, quietly, on screen and in the exported feedback
file both.

Also pinned: while deleting, a click on empty space must add nothing. Going
through a field of automatic marks is a lot of clicking and a miss would
otherwise place the very thing being removed.

    python3 tools/test_soma_mark_delete.py
"""

import importlib.util
import os
import sys
import warnings

warnings.filterwarnings('ignore')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

spec = importlib.util.spec_from_file_location(
    "mmps_app", os.path.join(ROOT, "MMPSv2.12.py"))
app = importlib.util.module_from_spec(spec)
sys.modules["mmps_app"] = app
spec.loader.exec_module(app)

from PyQt5.QtWidgets import QApplication, QWidget                # noqa: E402

_qapp = QApplication.instance() or QApplication([])

fails = []


def check(name, ok, detail=''):
    if not ok:
        fails.append("%s%s" % (name, (': ' + detail) if detail else ''))
    print("  %-58s %s" % (name, 'ok' if ok else 'FAIL  ' + detail))


CLS = None
for _n in dir(app):
    o = getattr(app, _n)
    if isinstance(o, type) and hasattr(o, 'remove_soma_at'):
        CLS = o
        break
check("removal is a method on the window", CLS is not None)


class Win(QWidget):
    remove_soma_at = CLS.remove_soma_at
    # The click path delegates to this; the automatic rejection uses it too.
    _remove_soma = CLS._remove_soma
    _toggle_soma_delete_mode = CLS._toggle_soma_delete_mode
    _drop_ml_confidence_at = CLS._drop_ml_confidence_at

    def __init__(self, n=4, outlines=None):
        QWidget.__init__(self)
        self.current_image_name = 'a.tif'
        self.images = {'a.tif': {
            'somas': [(10 * i, 10 * i) for i in range(n)],
            'soma_ids': ['soma_%d' % i for i in range(n)],
            'soma_groups': ['g%d' % i for i in range(n)],
            'soma_outlines': list(outlines or []),
            'status': 'somas_picked',
        }}
        # Keyed (image, index), the way the app keys them.
        self.ml_confidence = {('a.tif', i): 0.1 * i for i in range(n)}
        self.logs = []
        self.redrawn = 0
        self.soma_delete_mode = False

    def log(self, m):
        self.logs.append(str(m))

    def _update_file_list_item(self, name):
        pass

    def _load_image_for_soma_picking(self):
        self.redrawn += 1


def outline(i):
    return {'soma_idx': i, 'soma_id': 'soma_%d' % i, 'points': [(0, 0)]}


print("\n1. the mark goes, and so does everything keyed to it")
w = Win(4)
w.remove_soma_at(1)
d = w.images['a.tif']
check("one fewer soma", len(d['somas']) == 3, str(len(d['somas'])))
check("the right one went", (10, 10) not in d['somas'], str(d['somas']))
check("ids stay with their somas",
      d['soma_ids'] == ['soma_0', 'soma_2', 'soma_3'], str(d['soma_ids']))
check("groups stay with their somas",
      d['soma_groups'] == ['g0', 'g2', 'g3'], str(d['soma_groups']))
check("the canvas is redrawn", w.redrawn == 1, str(w.redrawn))
check("it says what went", any('Removed' in m for m in w.logs),
      str(w.logs))

print("\n2. the confidences renumber with the list")
got = {k: round(v, 3) for k, v in w.ml_confidence.items()}
check("one confidence fewer", len(got) == 3, str(got))
check("what was 2 is now 1", got.get(('a.tif', 1)) == 0.2, str(got))
check("what was 3 is now 2", got.get(('a.tif', 2)) == 0.3, str(got))
check("the untouched one stayed put", got.get(('a.tif', 0)) == 0.0, str(got))

print("\n3. outlines follow their own soma")
w2 = Win(4, outlines=[outline(0), outline(1), outline(3)])
w2.remove_soma_at(1)
idxs = sorted(o['soma_idx'] for o in w2.images['a.tif']['soma_outlines'])
check("the deleted soma's outline went", len(idxs) == 2, str(idxs))
check("the ones above shifted down", idxs == [0, 2], str(idxs))
check("their ids were not rewritten",
      sorted(o['soma_id'] for o in w2.images['a.tif']['soma_outlines'])
      == ['soma_0', 'soma_3'],
      str([o['soma_id'] for o in w2.images['a.tif']['soma_outlines']]))

print("\n4. removing the last one takes the image back a step")
w3 = Win(1)
w3.remove_soma_at(0)
check("no somas left", w3.images['a.tif']['somas'] == [])
check("status goes back to processed",
      w3.images['a.tif']['status'] == 'processed',
      w3.images['a.tif']['status'])

print("\n5. a bad index changes nothing")
w4 = Win(3)
before = list(w4.images['a.tif']['somas'])
for bad in (-1, 3, 99):
    w4.remove_soma_at(bad)
check("out of range is ignored", w4.images['a.tif']['somas'] == before,
      str(w4.images['a.tif']['somas']))
check("nothing was redrawn", w4.redrawn == 0, str(w4.redrawn))
w5 = Win(2)
w5.current_image_name = None
w5.remove_soma_at(0)
check("no current image is ignored", len(w5.images['a.tif']['somas']) == 2)

print("\n6. the toggle sets the mode and says so")
w6 = Win(2)
w6._toggle_soma_delete_mode(True)
check("mode on", w6.soma_delete_mode is True)
check("it is announced", any('ON' in m for m in w6.logs), str(w6.logs))
w6._toggle_soma_delete_mode(False)
check("mode off", w6.soma_delete_mode is False)

print("\n7. the click handling is wired the way it is described")
src = open(os.path.join(ROOT, "MMPSv2.12.py"), encoding='utf-8').read()
seg = src.split("if self.soma_mode and self.parent_widget:")[1][:2000]
check("right-click removes whatever the mode",
      'event.button() == Qt.RightButton' in seg and
      'remove_soma_at' in seg)
check("left-click removes while deleting", seg.count('remove_soma_at') >= 2,
      "%d" % seg.count('remove_soma_at'))
check("empty space adds nothing while deleting",
      'if deleting:' in seg and seg.index('if deleting:') <
      seg.index('add_soma'))
check("deleting reaches further than dragging",
      'reach = 14 if deleting else 6' in seg)
check("dragging still works when not deleting",
      'self.dragging_centroid = True' in seg)

print("\n8. the control appears for picking and goes away after")
check("a toggle exists", 'soma_delete_btn = QPushButton(' in src)
check("it is hidden to start with",
      'self.soma_delete_btn.setVisible(False)' in src)
check("shown while picking",
      'self.soma_delete_btn.setVisible(True)' in src)
check("D toggles it", 'if key == Qt.Key_D:' in src)
check("automatic picking arrives with it on",
      'self._somas_came_from_auto = True' in src and
      '_auto = getattr(self, \'_somas_came_from_auto\', False)' in src)

print()
if fails:
    print("%d FAILED" % len(fails))
    for f in fails:
        print("  - %s" % f)
    sys.exit(1)
print("all checks passed")
