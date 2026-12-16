# Export SNT's own Sholl profile, and the mask shape measures, for one image.
#
# Run this in Fiji: Plugins > Scripting > Script Editor, set the language to
# Python (Jython), paste or open this file, edit the two settings below, and
# press Run.
#
# Why this exists: the Python port of Sholl agrees with SNT on most cells
# and not all, and the only way to see WHERE a profile parts company is to
# have SNT's own profile radius by radius. The full analysis script would
# produce that too, but it also runs the skeleton, fractal and hull work on
# every image in the folder, which takes hours. This does the Sholl parse
# and the shape measurement and nothing else, for one image.
#
# It writes, into <Output>/sholl_profiles_for_comparison/ :
#     <mask name>_profile.csv     radius_um,intersections   (SNT's own)
#     shape_measures.csv          the five Set Measurements descriptors
#
# The SNT calls below are copied from the analysis script rather than
# rewritten, so that what comes out is what that script would have written.

import os
import csv
import math

# ---------------------------------------------------------------------
# SETTINGS
#
# Either edit these, or set MMPS_OUTPUT_DIR / MMPS_IMAGE_NAME /
# MMPS_PIXEL_SIZE in the environment, which is how the wrapper script
# tools/collect_sholl_evidence.sh drives this without editing anything.
# Environment wins where it is set.
# ---------------------------------------------------------------------

# The MMPS Output folder: the one holding masks/ and somas/.
OUTPUT_DIR = "/Volumes/Expansion/CCI Young Rat NL1 Study Data/Raw Data/TREM2 IBA1 Cortex CCI 63x/1d/Output"

# Which image to export. Use the name as it appears in the mask filenames,
# with no extension. Set to "" to do every image in the folder, which will
# take a while.
IMAGE_NAME = "YR_13-1_V_1d__Slice_1"

# Microns per pixel.
PIXEL_SIZE = 0.104

OUTPUT_DIR = os.environ.get("MMPS_OUTPUT_DIR", OUTPUT_DIR)
if "MMPS_IMAGE_NAME" in os.environ:
    IMAGE_NAME = os.environ["MMPS_IMAGE_NAME"]
try:
    PIXEL_SIZE = float(os.environ.get("MMPS_PIXEL_SIZE", PIXEL_SIZE))
except ValueError:
    pass

# ---------------------------------------------------------------------

from ij import IJ
from ij.measure import Calibration, ResultsTable
from ij.process import ImageProcessor
from ij.plugin.filter import ThresholdToSelection


def openImageQuiet(path):
    """Open a TIFF without a dialog.

    ImageJ's own reader first. Bio-Formats is the fallback, and it is
    reached through getattr because `in` is a Python keyword, so
    `loci.plugins.in` cannot be imported by name. Both arms use a bare
    except: Jython raises package-attribute failures outside Exception.
    """
    try:
        imp = IJ.openImage(path)
        if imp is not None:
            return imp
    except:
        pass
    try:
        import loci.plugins
        importer_pkg = getattr(loci.plugins, "in")
        ImporterOptions = getattr(importer_pkg, "ImporterOptions")
        from loci.plugins import BF
        opts = ImporterOptions()
        opts.setId(path)
        opts.setQuiet(True)
        opts.setWindowless(True)
        imps = BF.openImagePlus(opts)
        if imps is not None and len(imps) > 0:
            return imps[0]
    except:
        pass
    return None


def getSomaCentroid(somaPath):
    somaImp = openImageQuiet(somaPath)
    if somaImp is None:
        return None
    ip = somaImp.getProcessor()
    ip.threshold(1)
    stats = ip.getStatistics()
    somaImp.close()
    if stats.mean == 0:
        return None
    return (int(round(stats.xCenterOfMass)), int(round(stats.yCenterOfMass)))


def getSomaRadius(somaPath, pixelSize):
    somaImp = openImageQuiet(somaPath)
    if somaImp is None:
        return 0.0, 0.0
    hist = somaImp.getProcessor().getHistogram()
    count = sum(hist[1:])
    somaImp.close()
    areaUm2 = count * (pixelSize ** 2)
    radiusUm = math.sqrt(areaUm2 / math.pi) if count > 0 else 0.0
    return radiusUm, areaUm2


def shapeMeasures(maskPath, pixelSize):
    """The five Set Measurements descriptors, measured on a SELECTION.

    A threshold alone does not make a selection, and Measure with no
    selection measures the whole frame -- which is the fault that made
    every cell report a perimeter of 6720.
    """
    imp = openImageQuiet(maskPath)
    if imp is None:
        return None
    cal = Calibration(imp)
    cal.pixelWidth = pixelSize
    cal.pixelHeight = pixelSize
    cal.setUnit("micron")
    imp.setCalibration(cal)

    pixelCount = sum(imp.getProcessor().getHistogram()[1:])
    areaUm2 = pixelCount * (pixelSize * pixelSize)

    imp.getProcessor().setThreshold(1, 255, ImageProcessor.NO_LUT_UPDATE)
    roi = ThresholdToSelection.run(imp)
    IJ.run(imp, "Set Measurements...",
           "area perimeter shape redirect=None decimal=9")
    out = None
    if roi is not None:
        imp.setRoi(roi)
        IJ.run(imp, "Measure", "")
        rt = ResultsTable.getResultsTable()
        out = {
            'mask_area_um2': areaUm2,
            'mask_perimeter_um': rt.getValue("Perim.", rt.size() - 1),
            'mask_circularity': rt.getValue("Circ.", rt.size() - 1),
            'mask_aspect_ratio': rt.getValue("AR", rt.size() - 1),
            'mask_roundness': rt.getValue("Round", rt.size() - 1),
            'mask_solidity': rt.getValue("Solidity", rt.size() - 1),
        }
        rt.reset()
        imp.deleteRoi()
    imp.close()
    return out


def shollProfile(maskPath, centroid, startRad, pixelSize):
    """SNT's profile for one cell: (radii, counts), trimmed as SNT trims it."""
    from sc.fiji.snt.analysis.sholl.math import LinearProfileStats
    from sc.fiji.snt.analysis.sholl.parsers import ImageParser2D

    imp = openImageQuiet(maskPath)
    if imp is None:
        return None, None

    cal = Calibration(imp)
    cal.pixelWidth = pixelSize
    cal.pixelHeight = pixelSize
    cal.setUnit("um")
    imp.setCalibration(cal)
    imp.getProcessor().setThreshold(1, 255, ImageProcessor.NO_LUT_UPDATE)

    parser = ImageParser2D(imp)
    parser.setRadiiSpan(0, ImageParser2D.MEAN)
    parser.setPosition(1, 1, 1)

    cx, cy = centroid
    parser.setCenter(cx * pixelSize, cy * pixelSize)

    effectiveStep = pixelSize
    roi = ThresholdToSelection.run(imp)
    if roi is not None:
        b = roi.getBounds()
        corners = [(b.x, b.y), (b.x + b.width, b.y),
                   (b.x, b.y + b.height), (b.x + b.width, b.y + b.height)]
        endRad = max(((bx - cx) ** 2 + (by - cy) ** 2) ** 0.5
                     for bx, by in corners) * pixelSize
    else:
        endRad = parser.maxPossibleRadius()

    parser.setRadii(startRad, effectiveStep, endRad)
    parser.setHemiShells('none')
    parser.parse()

    profile = parser.getProfile()
    if profile is None or profile.isEmpty():
        imp.close()
        return None, None, None

    # The UNTRIMMED profile first. This is the one that settles arguments:
    # it shows every radius SNT actually evaluated, zeros included, so a
    # disagreement about WHICH RADII were sampled can be told apart from a
    # disagreement about the COUNT at a shared radius. The trimmed profile
    # cannot distinguish "SNT counted zero here" from "SNT never looked
    # here", and that ambiguity has cost three wrong guesses.
    raw = []
    try:
        for entry in profile.entries():
            raw.append((entry.radius, entry.count))
    except:
        try:
            rx = profile.radii()
            rc = profile.counts()
            for i in range(len(rx)):
                raw.append((rx[i], rc[i]))
        except:
            raw = []

    profile.trimZeroCounts()
    lStats = LinearProfileStats(profile)
    xs = lStats.getXvalues()
    ys = lStats.getYvalues()
    imp.close()
    return (list(xs), list(ys)), (startRad, effectiveStep, endRad, cx, cy,
                                  len(raw)), raw


# ---------------------------------------------------------------------

def main():
    masksDir = os.path.join(OUTPUT_DIR, "masks")
    somasDir = os.path.join(OUTPUT_DIR, "somas")
    outDir = os.path.join(OUTPUT_DIR, "sholl_profiles_for_comparison")

    if not os.path.isdir(masksDir):
        print("ERROR: no masks/ folder in " + OUTPUT_DIR)
        print("OUTPUT_DIR should be the MMPS Output folder.")
        return
    if not os.path.isdir(somasDir):
        print("ERROR: no somas/ folder in " + OUTPUT_DIR)
        return
    if not os.path.isdir(outDir):
        os.makedirs(outDir)

    allMasks = sorted([f for f in os.listdir(masksDir)
                       if f.endswith("_mask.tif")])
    if IMAGE_NAME:
        masks = [f for f in allMasks if f.startswith(IMAGE_NAME + "_soma_")]
    else:
        masks = allMasks
    if not masks:
        print("No masks found for '" + str(IMAGE_NAME) + "' in " + masksDir)
        print("The first few masks that ARE there:")
        for f in allMasks[:5]:
            print("   " + f)
        return

    print("=" * 62)
    print("Exporting SNT profiles for " + str(len(masks)) + " mask(s)")
    print("into " + outDir)
    print("=" * 62)

    shapeRows = []
    paramRows = []
    done = 0
    for maskFile in masks:
        print("")
        print("[" + str(done + 1) + "/" + str(len(masks)) + "] " + maskFile)
        maskPath = os.path.join(masksDir, maskFile)

        base = maskFile
        for suffix in ("_mask.tif",):
            if base.endswith(suffix):
                base = base[:-len(suffix)]
        # strip the _areaNNN part to find the soma
        somaBase = base
        idx = somaBase.rfind("_area")
        if idx > 0:
            somaBase = somaBase[:idx]
        somaPath = os.path.join(somasDir, somaBase + "_soma.tif")
        if not os.path.exists(somaPath):
            print("   no soma file: " + os.path.basename(somaPath))
            continue

        centroid = getSomaCentroid(somaPath)
        if centroid is None:
            print("   could not read the soma centroid")
            continue
        startRad, somaArea = getSomaRadius(somaPath, PIXEL_SIZE)

        shp = shapeMeasures(maskPath, PIXEL_SIZE)
        if shp is not None:
            shp['mask_file'] = maskFile
            shapeRows.append(shp)
            print("   perimeter %.4f um, solidity %.4f"
                  % (shp['mask_perimeter_um'], shp['mask_solidity']))

        try:
            prof, params, raw = shollProfile(maskPath, centroid, startRad,
                                             PIXEL_SIZE)
        except Exception as e:
            print("   Sholl failed: " + str(e))
            prof, params, raw = None, None, None

        if prof is None:
            print("   no profile")
        else:
            xs, ys = prof
            p = os.path.join(outDir, base + "_profile.csv")
            f = open(p, "w")
            f.write("radius_um,intersections\n")
            for i in range(len(xs)):
                f.write(str(xs[i]) + "," + str(ys[i]) + "\n")
            f.close()
            print("   %d radii, %.4f to %.4f um, %d intersections total"
                  % (len(xs), xs[0], xs[-1], int(sum(ys))))
            if params is not None:
                print("   start=%.6f step=%.6f end=%.6f centre=(%d, %d) "
                      "radii before trim=%d"
                      % (params[0], params[1], params[2], params[3],
                         params[4], params[5]))
                paramRows.append({
                    'mask_file': maskFile,
                    'centre_x_px': params[3], 'centre_y_px': params[4],
                    'start_radius_um': params[0], 'step_um': params[1],
                    'end_radius_um': params[2],
                    'n_radii_before_trim': params[5],
                    'n_radii_after_trim': len(xs),
                    'first_radius_um': xs[0], 'last_radius_um': xs[-1],
                    'sum_of_intersections': int(sum(ys)),
                })
            if raw:
                pr = os.path.join(outDir, base + "_profile_raw.csv")
                f = open(pr, "w")
                f.write("radius_um,intersections\n")
                for rr, cc in raw:
                    f.write(str(rr) + "," + str(cc) + "\n")
                f.close()
        done += 1

    if shapeRows:
        cols = ['mask_file', 'mask_area_um2', 'mask_perimeter_um',
                'mask_circularity', 'mask_aspect_ratio', 'mask_roundness',
                'mask_solidity']
        p = os.path.join(outDir, "shape_measures.csv")
        f = open(p, "w")
        f.write(",".join(cols) + "\n")
        for row in shapeRows:
            f.write(",".join([str(row.get(c, '')) for c in cols]) + "\n")
        f.close()
        print("")
        print("Shape measures: " + p)

    if paramRows:
        cols = ['mask_file', 'centre_x_px', 'centre_y_px', 'start_radius_um',
                'step_um', 'end_radius_um', 'n_radii_before_trim',
                'n_radii_after_trim', 'first_radius_um', 'last_radius_um',
                'sum_of_intersections']
        p = os.path.join(outDir, "sholl_parameters.csv")
        f = open(p, "w")
        f.write(",".join(cols) + "\n")
        for row in paramRows:
            f.write(",".join([str(row.get(c, '')) for c in cols]) + "\n")
        f.close()
        print("")
        print("Parameters: " + p)

    print("")
    print("=" * 62)
    print("Done. " + str(done) + " cell(s).")
    print("Everything is in: " + outDir)
    print("=" * 62)


main()
