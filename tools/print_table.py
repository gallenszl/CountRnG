"""Print the CountRnG row of the paper's table from the two evaluation folders written by scripts/eval_gso.sh.

    python tools/print_table.py <novel_view folder> <source_view folder> [number of input views, default 4]

Where each column comes from:
    RA@5, RT@5, AUC@30                 pose of the input views, novel_view pass   (average_metrics_pose.txt)
    novel-view depth Rel, a1           novel_view pass                            (average_metrics_depth.txt)
    PSNR, SSIM, LPIPS                  novel_view pass                            (summary.csv, last row)
    source-view depth Rel, a1          source_view pass                           (average_metrics_depth.txt)
Rel and a1 are printed as percentages, as in the paper. The paper row is Tab. 1 for 4 input views and the table
"Different numbers of input views" of the supplementary material for 1, 2 and 8.
"""
import os
import sys

COLS = ["RA@5", "RT@5", "AUC@30", "src Rel", "src a1", "nv Rel", "nv a1", "PSNR", "SSIM", "LPIPS"]
PAPER = {
    1: [None, None, None, 2.518, 99.461, 2.768, 98.627, 20.553, 0.828, 0.1638],
    2: [92.621, 94.854, 93.084, 0.637, 99.947, 0.934, 99.769, 24.943, 0.882, 0.1042],
    4: [94.078, 93.786, 94.511, 0.419, 99.955, 0.539, 99.890, 28.282, 0.915, 0.0740],
    8: [93.786, 94.369, 95.168, 0.390, 99.950, 0.442, 99.912, 29.773, 0.929, 0.0602],
}
FORMAT = dict(zip(COLS, ["%.3f"] * 9 + ["%.4f"]))


def read_pose(folder):
    out = {}
    with open(os.path.join(folder, "average_metrics_pose.txt")) as f:
        for line in f:
            if ":" in line and line.split(":")[0] in ("Racc_5", "Tacc_5", "Auc_30"):
                out[line.split(":")[0]] = float(line.split(":")[1].strip().rstrip("%"))
    return out      # empty for a single input view (no relative pose)


def read_depth(folder):
    with open(os.path.join(folder, "average_metrics_depth.txt")) as f:
        lines = [l.strip() for l in f if l.strip()]
    return dict(zip(lines[1].split(","), [float(x) for x in lines[2].split(",")]))


def read_image(folder):
    with open(os.path.join(folder, "summary.csv")) as f:
        lines = [l.strip() for l in f if l.strip()]
    names = lines[0].split(",")[1:]
    assert lines[-1].startswith("average,"), lines[-1][:40]
    return dict(zip(names, [float(x) for x in lines[-1].split(",")[1:]]))


def count_objects(folder):
    return sum(1 for d in os.listdir(folder) if d.isdigit() and os.path.isdir(os.path.join(folder, d)))


def cell(fmt, value):
    return "%10s" % ("n/a" if value is None else fmt % value)


def main(novel, source, n_input=4):
    pose, depth_nv, image, depth_src = read_pose(novel), read_depth(novel), read_image(novel), read_depth(source)
    row = {"RA@5": pose.get("Racc_5"), "RT@5": pose.get("Tacc_5"), "AUC@30": pose.get("Auc_30"),
           "src Rel": depth_src["abs_rel"] * 100, "src a1": depth_src["d1"] * 100,
           "nv Rel": depth_nv["abs_rel"] * 100, "nv a1": depth_nv["d1"] * 100,
           "PSNR": image["psnr"], "SSIM": image["ssim"], "LPIPS": image["lpips"]}
    print(f"CountRnG on GSO, {n_input} input view(s): {count_objects(novel)} objects (novel-view pass), "
          f"{count_objects(source)} objects (source-view pass)")
    print("src = source (input) views, nv = novel views; Rel and a1 in percent")
    print("%-16s" % "" + "".join("%10s" % c for c in COLS))
    if n_input in PAPER:
        print("%-16s" % "paper" + "".join(cell(FORMAT[c], v) for c, v in zip(COLS, PAPER[n_input])))
    print("%-16s" % "this run" + "".join(cell(FORMAT[c], row[c]) for c in COLS))
    print("%-16s" % "this run, full" + "".join(cell("%.5f", row[c]) for c in COLS))


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) == 4 else 4)
