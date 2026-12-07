"""Generate a SYNTHETIC dataset with the same layout/schema as ROCOv2.

Use it to develop and test the pipeline without downloading ~80k images.
The captions/CUIs are made up (CUI codes are illustrative, not authoritative UMLS).

Layout produced (identical to the real raw zone):
  <out>/raw/images/<split>/<ID>.jpg
  <out>/raw/metadata/<split>_captions.csv   (ID,Caption)
  <out>/raw/metadata/<split>_concepts.csv   (ID,CUIs  ; separated)
  <out>/raw/metadata/cui_names.csv          (CUI,Name)

Deliberate defects are injected (duplicate row, null caption, tiny caption,
unknown CUI) so the data-quality report has something to detect.
"""
import argparse, csv, random
from pathlib import Path
from PIL import Image, ImageDraw

MODALITIES = {  # name -> (caption words, cui)
    "CT": (["axial CT", "contrast-enhanced CT", "coronal CT reconstruction"], "C0040405"),
    "MRI": (["T1-weighted MRI", "T2-weighted MRI", "FLAIR MRI", "magnetic resonance imaging"], "C0024485"),
    "X-ray": (["chest X-ray", "plain radiograph", "frontal radiograph"], "C1306645"),
    "Ultrasound": (["ultrasound", "Doppler ultrasonography"], "C0041618"),
    "PET": (["PET-CT", "FDG PET"], "C0032743"),
    "Angiography": (["digital subtraction angiography", "CT angiography"], "C0002978"),
}
REGIONS = {"chest": "C0817096", "abdomen": "C0000726", "brain": "C0006104", "pelvis": "C0030647",
           "knee": "C0022742", "spine": "C0037949", "liver": "C0023884", "heart": "C0018787"}
FINDINGS = {"a nodule": "C0028259", "a mass lesion": "C0577559", "pleural effusion": "C0032227",
            "a fracture": "C0016658", "edema": "C0013604", "calcification": "C0006663",
            "hemorrhage": "C0019080", "inflammation": "C0021368", "no acute abnormality": "C1275506"}
NAMES = {"C0040405": "X-Ray Computed Tomography", "C0024485": "Magnetic Resonance Imaging",
         "C1306645": "Plain x-ray", "C0041618": "Ultrasonography", "C0032743": "Positron-Emission Tomography",
         "C0002978": "Angiography", "C0817096": "Chest", "C0000726": "Abdomen", "C0006104": "Brain",
         "C0030647": "Pelvis", "C0022742": "Knee", "C0037949": "Spine", "C0023884": "Liver",
         "C0018787": "Heart", "C0028259": "Nodule", "C0577559": "Mass of body structure",
         "C0032227": "Pleural effusion", "C0016658": "Fracture", "C0013604": "Edema",
         "C0006663": "Calcification", "C0019080": "Hemorrhage", "C0021368": "Inflammation",
         "C1275506": "No abnormality"}
TAILS = ["in a 54-year-old patient.", "(arrow).", "at admission.", "after treatment.", "on follow-up.", ""]


def make_row(rng):
    mod = rng.choice(list(MODALITIES))
    words, mod_cui = MODALITIES[mod]
    region = rng.choice(list(REGIONS)); finding = rng.choice(list(FINDINGS))
    cap = f"{(lambda s: s[0].upper() + s[1:])(rng.choice(words))} of the {region} showing {finding} {rng.choice(TAILS)}".strip()
    cuis = [mod_cui, REGIONS[region], FINDINGS[finding]]
    return mod, cap, cuis


def make_image(path, label, rng):
    img = Image.new("L", (128, 128))
    px = img.load()
    for x in range(128):
        for y in range(128):
            px[x, y] = int(60 + 90 * (x + y) / 256 + rng.randint(-15, 15))
    ImageDraw.Draw(img).text((8, 8), label, fill=255)
    img.convert("RGB").save(path, quality=70)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=900)
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out) / "raw"
    (out / "metadata").mkdir(parents=True, exist_ok=True)
    sizes = {"train": int(a.n * .7), "valid": int(a.n * .15)}
    sizes["test"] = a.n - sizes["train"] - sizes["valid"]
    with open(out / "metadata" / "cui_names.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["CUI", "Name"]); w.writerows(NAMES.items())
    k = 0
    for split, n in sizes.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        caps, cons = [], []
        for _ in range(n):
            k += 1
            iid = f"ROCOv2_2023_{split}_{k:06d}"
            mod, cap, cuis = make_row(rng)
            make_image(out / "images" / split / f"{iid}.jpg", mod, rng)
            caps.append([iid, cap]); cons.append([iid, ";".join(cuis)])
        # --- injected defects ---
        caps.append(caps[0][:]); cons.append(cons[0][:])           # duplicate ID
        caps.append([f"ROCOv2_2023_{split}_NULL", ""])             # empty caption
        cons.append([f"ROCOv2_2023_{split}_NULL", "C0040405"])
        caps.append([f"ROCOv2_2023_{split}_SHORT", "CT"])          # too-short caption
        cons.append([f"ROCOv2_2023_{split}_SHORT", "C0040405"])
        cons[1][1] += ";C9999999"                                  # CUI absent from dictionary
        for name, rows, head in [("captions", caps, ["ID", "Caption"]), ("concepts", cons, ["ID", "CUIs"])]:
            with open(out / "metadata" / f"{split}_{name}.csv", "w", newline="") as f:
                w = csv.writer(f); w.writerow(head); w.writerows(rows)
    print(f"Synthetic dataset written to {out} ({a.n} images)")


if __name__ == "__main__":
    main()
