#!/usr/bin/env python3
"""The metadata dialog reads what the file names already say.

Typing an animal id and a treatment for every image is typing out what
is written on the tin: YR_13-1_V_1d__Slice_1.tif is animal YR 13-1,
vehicle, one day. Thirty images is sixty fields of transcription, and
transcription is where animals get pooled by a typo.

Two halves, and the second matters more. Known treatment words are read
straight off. Everything else -- a study that calls its groups "new
drug" or "low dose" -- cannot be known by any word list, so the names
are asked instead which PHRASES split the set: a phrase in every file
says nothing, a phrase in one file is its section number, and what is
left is almost always the group names. The user says what each one
means, once per group.

What has to hold:

  - a wrong answer is never invented. A name that cannot be read gives
    an empty string, because a wrong animal id silently pools two
    animals while a blank one stops and asks;
  - "Slice" is not read as "Sham", and the section number is not read as
    a timepoint;
  - separators do not matter: "new drug", "new_drug" and "NEW-DRUG" are
    one phrase;
  - the phrases offered are the group names, not the timepoint they sit
    beside nor the animal digits they sit after.

    python3 tools/test_metadata_from_names.py
"""

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'MMPSv2.12.py')

# The parsers only need re and os, so they are pulled out and run on their
# own -- importing the app would need PyQt5 and a display for a test about
# string handling.
src = open(SRC, encoding='utf-8').read()
start = src.index('# Treatment words that mean the same thing')
end = src.index('class _MLSomaOutliner:')
mod = {'re': re, 'os': os}
exec(compile(src[start:end], 'mmps_parsers', 'exec'), mod)
meta = mod['metadata_from_filename']
phrases = mod['filename_phrases']
norm = mod['_normalise_name']

fails = []


def check(name, ok, detail=''):
    if not ok:
        fails.append("%s%s" % (name, (': ' + detail) if detail else ''))
    print("  %-58s %s" % (name, 'ok' if ok else 'FAIL  ' + detail))


print("\n1. the study's own names are read in full")
cases = [
    ("YR_13-1_V_1d__Slice_1.tif", "YR 13-1", "Vehicle", "1d"),
    ("Yr_13-0_1d_Nl-1__Slice_2.tif", "YR 13-0", "NL-1", "1d"),
    ("YR_23-1_1d_NL-1__Slice_3.tif", "YR 23-1", "NL-1", "1d"),
    ("Yr_15-0_1d_V__Slice_2.tif", "YR 15-0", "Vehicle", "1d"),
    ("YR_41-0_28d_S__Slice_1.tif", "YR 41-0", "Sham", "28d"),
]
for nm, a, t, d in cases:
    g = meta(nm)
    check("%s" % nm, (g['animal_id'], g['treatment'], g['timepoint']) ==
          (a, t, d), "%s / %s / %s" % (g['animal_id'], g['treatment'],
                                       g['timepoint']))

print("\n2. a typo in the section word changes nothing")
g = meta("Yr_17-0_1d_V__Sluice_1.tif")
check("Sluice still reads the animal", g['animal_id'] == "YR 17-0",
      g['animal_id'])
check("and is not read as Sham", g['treatment'] == "Vehicle", g['treatment'])

print("\n3. nothing is invented")
for nm in ("", "untitled.tif", "image001.tif", "a_b_c.tif"):
    g = meta(nm)
    check("%-18s gives nothing rather than a guess" % ("'%s'" % nm),
          g['animal_id'] == "" or not re.search(r'\d', g['animal_id']),
          str(g))
g = meta("Slice_3.tif")
check("a section number is not a timepoint", g['timepoint'] == "",
      g['timepoint'])
g = meta("YR_13-1_V_1d__Slice_1.tif")
check("the section number is not the animal", g['animal_id'] == "YR 13-1",
      g['animal_id'])

print("\n4. separators do not make a difference")
check("space, underscore and hyphen agree",
      norm("Rat_01-2_new drug_7d") == norm("Rat 01 2 NEW-DRUG 7d"),
      "%r vs %r" % (norm("Rat_01-2_new drug_7d"),
                    norm("Rat 01 2 NEW-DRUG 7d")))

print("\n5. the group names are offered, and nothing else")
batch = ["Rat_01-2_new drug_7d_Slice_1.tif",
         "Rat_01-2_new drug_7d_Slice_2.tif",
         "Rat_02-1_new-drug_7d_Slice_1.tif",
         "Rat_03-1_control_7d_Slice_1.tif",
         "Rat_03-1_Control_7d_Slice_2.tif",
         "Rat_04-2_CONTROL_7d_Slice_1.tif",
         "Rat_05-1_low dose_7d_Slice_1.tif",
         "Rat_06-1_low_dose_7d_Slice_2.tif"]
got = phrases(batch)
names = [p for p, _c in got]
check("'new drug' is offered", "new drug" in names, str(names))
check("'control' is offered", "control" in names, str(names))
check("'low dose' is offered", "low dose" in names, str(names))
check("with the right counts",
      dict(got).get("new drug") == 3 and dict(got).get("control") == 3
      and dict(got).get("low dose") == 2, str(got))
check("the timepoint is not offered",
      not any("7d" in p for p in names), str(names))
check("animal digits are not offered",
      not any(re.search(r'\d', p) for p in names), str(names))
check("the section word is not offered",
      not any("slice" in p for p in names), str(names))
check("'new' and 'drug' are not offered beside 'new drug'",
      "new" not in names and "drug" not in names, str(names))
check("nothing else crept in", len(names) == 3, str(names))

print("\n6. a phrase in every file, or in only one, says nothing")
same = ["Rat_01-1_drugA_7d_Slice_1.tif", "Rat_02-1_drugA_7d_Slice_2.tif"]
check("a phrase common to all is not offered",
      "druga" not in [p for p, _c in phrases(same)],
      str(phrases(same)))
one = ["Rat_01-1_alpha_7d_Slice_1.tif", "Rat_02-1_beta_7d_Slice_1.tif",
       "Rat_03-1_gamma_7d_Slice_1.tif"]
check("a phrase unique to one file is not offered",
      phrases(one) == [], str(phrases(one)))
check("a single file offers nothing at all", phrases(["one.tif"]) == [])

print("\n7. the dialog is wired to all of it")
check("it fills from the names on open",
      "or g['animal_id']" in src and "or g['treatment']" in src)
# Re-reading the names is the way back from any mistake, so it stays in
# plain sight rather than behind the fold -- and separately per field, so
# fixing a treatment cannot undo a corrected animal id.
check("there is a button to do it again",
      'QPushButton("Fill both from file names")' in src)
check("and one for each field on its own",
      'QPushButton("Animal IDs only")' in src and
      'QPushButton("Treatments only")' in src)
check("the rest folds away when nothing needs doing",
      "helper.setVisible(_n_left > 0)" in src)
check("setting every image at once asks before overwriting",
      "This replaces values on %d image" in src)
check("a letter-digit hyphen survives normalising",
      "(?<=[a-z])-(?=[0-9])|(?<=[0-9])-(?=[a-z])" in src)
check("there is a row for a phrase the word list cannot know",
      'phrase_btn = QPushButton("Apply to those")' in src)
# The phrases are read out of the user's own file names, but a prefilled
# box reads as a suggestion -- and the first group offered is not every
# study's first group.
check("the phrase box starts blank",
      'phrase_box.addItem("", "")' in src and
      "phrase_box.setCurrentIndex(0)" in src)
check("and one to set every image at once",
      'apply_btn = QPushButton("Apply to all")' in src)
check("what is typed beats a stale selection",
      "typed and (ph is None or not typed.startswith(ph))" in src)
check("the timepoint is kept when nothing would be overwritten",
      "if tp and not self.images[img_name].get('timepoint')" in src)

print()
if fails:
    print("%d FAILED" % len(fails))
    for f in fails:
        print("  - %s" % f)
    sys.exit(1)
print("all checks passed")
