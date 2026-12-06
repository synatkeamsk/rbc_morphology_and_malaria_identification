"""
src/prepare_malaria.py
Combines MP-IDB (4 species x 4 stages), Broad BBBC041 (P. vivax stages + uninfected),
and NIH Cell Images (uninfected + P. falciparum) with LEAKAGE-FREE slide/patient splitting.
"""

import json
import subprocess
import urllib.request
import zipfile
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

NIH_URL = "https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip"
BBBC_URL = "https://data.broadinstitute.org/bbbc/BBBC041/malaria.zip"
MPIDB_GIT = "https://github.com/AndreaLoddo/MP-IDB.git"

SPECIES_CLASSES = ["falciparum", "malariae", "ovale", "uninfected", "vivax"]
STAGE_CLASSES = ["gametocyte", "ring", "schizont", "trophozoite", "uninfected"]

STAGE_MAP_MPIDB = {
    "R": "ring",
    "T": "trophozoite",
    "S": "schizont",
    "G": "gametocyte",
}


def download_file(url: str, dst: Path):
    print(f"Downloading {url} -> {dst} ...")
    try:
        subprocess.run(["curl", "-fL", url, "-o", str(dst)], check=True)
    except Exception:
        urllib.request.urlretrieve(url, dst)


def crop_square_reflect(image: np.ndarray, cx: int, cy: int, crop_size: int) -> np.ndarray:
    h, w = image.shape[:2]
    half = crop_size // 2
    x1, x2 = cx - half, cx + half
    y1, y2 = cy - half, cy + half
    pl, pt = max(0, -x1), max(0, -y1)
    pr, pb = max(0, x2 - w), max(0, y2 - h)
    if pl or pt or pr or pb:
        padded = cv2.copyMakeBorder(image, pt, pb, pl, pr, borderType=cv2.BORDER_REFLECT)
        return padded[y1 + pt : y2 + pt, x1 + pl : x2 + pl]
    return image[y1:y2, x1:x2]


def process_mpidb(raw_dir: Path, crop_dir: Path) -> list[dict]:
    repo_dir = raw_dir / "MP-IDB"
    if not repo_dir.exists():
        import shutil
        z = raw_dir / "mpidb.zip"
        for url in [
            "https://github.com/Suryakant13/MP-IDB/archive/refs/heads/master.zip",
            "https://github.com/AndreaLoddo/MP-IDB/archive/refs/heads/master.zip",
        ]:
            r = subprocess.run(["curl", "-fL", url, "-o", str(z)])
            if r.returncode == 0 and z.exists() and z.stat().st_size > 1_000_000:
                with zipfile.ZipFile(z, "r") as zf:
                    zf.extractall(raw_dir / "_mp_tmp")
                falc = next((raw_dir / "_mp_tmp").rglob("Falciparum"), None)
                if falc:
                    shutil.move(str(falc.parent), str(repo_dir))
                    break
        if not repo_dir.exists():
            print("[!] MP-IDB unavailable without Kaggle auth; skipping MP-IDB.")
            return []

    out_dir = crop_dir / "mpidb"
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    idx = 0

    for sp_folder, sp_name in [("Falciparum", "falciparum"), ("Malariae", "malariae"), ("Ovale", "ovale"), ("Vivax", "vivax")]:
        img_dir = repo_dir / sp_folder / "img"
        gt_dir = repo_dir / sp_folder / "gt"
        if not img_dir.exists() or not gt_dir.exists():
            continue

        gt_by_stem = {p.stem: p for p in gt_dir.iterdir() if p.is_file()}
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
                continue
            gt_path = gt_by_stem.get(img_path.stem)
            if gt_path is None:
                continue

            bgr = cv2.imread(str(img_path))
            mask = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
            if bgr is None or mask is None:
                continue

            tokens = [t for t in img_path.stem.upper().split("-") if t in STAGE_MAP_MPIDB]
            stage_name = STAGE_MAP_MPIDB[tokens[0]] if len(tokens) == 1 else "unknown"

            h, w = bgr.shape[:2]
            patch_size = max(180, int(round(min(h, w) * 0.12)))
            num_lbls, _, stats, centroids = cv2.connectedComponentsWithStats((mask > 127).astype(np.uint8))

            slide_id = f"mpidb_{sp_name}_{img_path.stem}"
            for lbl in range(1, num_lbls):
                if stats[lbl, cv2.CC_STAT_AREA] < 20:
                    continue
                cx, cy = int(centroids[lbl, 0]), int(centroids[lbl, 1])
                patch = crop_square_reflect(bgr, cx, cy, patch_size)
                out_path = out_dir / f"mpidb_{sp_name}_{idx:06d}.png"
                cv2.imwrite(str(out_path), patch)
                records.append({
                    "image_path": str(out_path),
                    "slide_id": slide_id,
                    "species": sp_name,
                    "stage": stage_name,
                    "source": "mpidb",
                })
                idx += 1

    print(f"[*] MP-IDB extracted {len(records)} infected crops across 4 species.")
    return records


def process_bbbc041(raw_dir: Path, crop_dir: Path, max_uninfected: int = 4000) -> list[dict]:
    bbbc_dir = raw_dir / "bbbc041"
    bbbc_dir.mkdir(parents=True, exist_ok=True)
    zip_path = bbbc_dir / "malaria.zip"

    json_files = list(bbbc_dir.rglob("training.json")) + list(bbbc_dir.rglob("test.json"))
    if not json_files:
        if not zip_path.exists():
            download_file(BBBC_URL, zip_path)
        print("Extracting BBBC041 ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(bbbc_dir)
        json_files = list(bbbc_dir.rglob("training.json")) + list(bbbc_dir.rglob("test.json"))

    out_dir = crop_dir / "bbbc041"
    out_dir.mkdir(parents=True, exist_ok=True)

    infected_records = []
    uninfected_candidates = []
    idx = 0

    for jf in json_files:
        root_dir = jf.parent
        data = json.loads(jf.read_text())
        for item in data:
            rel_img = item["image"]["pathname"].lstrip("/")
            img_path = root_dir / rel_img
            if not img_path.exists():
                continue
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue

            slide_id = f"bbbc041_{img_path.stem}"
            for obj in item.get("objects", []):
                cat = obj.get("category", "").lower()
                bb = obj["bounding_box"]
                r0, c0 = int(bb["minimum"]["r"]), int(bb["minimum"]["c"])
                r1, c1 = int(bb["maximum"]["r"]), int(bb["maximum"]["c"])
                bw, bh = max(10, c1 - c0), max(10, r1 - r0)
                cx, cy = (c0 + c1) // 2, (r0 + r1) // 2
                crop_sz = max(96, int(round(max(bw, bh) * 1.4)))

                if cat in {"ring", "trophozoite", "schizont", "gametocyte"}:
                    patch = crop_square_reflect(bgr, cx, cy, crop_sz)
                    out_path = out_dir / f"bbbc_{cat}_{idx:06d}.png"
                    cv2.imwrite(str(out_path), patch)
                    infected_records.append({
                        "image_path": str(out_path),
                        "slide_id": slide_id,
                        "species": "vivax",
                        "stage": cat,
                        "source": "bbbc041",
                    })
                    idx += 1
                elif cat == "red blood cell":
                    uninfected_candidates.append((str(img_path), slide_id, cx, cy, crop_sz))

    rng = np.random.default_rng(42)
    if len(uninfected_candidates) > max_uninfected:
        sel = rng.choice(len(uninfected_candidates), size=max_uninfected, replace=False)
        uninfected_candidates = [uninfected_candidates[i] for i in sel]

    by_img = {}
    for img_p, slide_id, cx, cy, crop_sz in uninfected_candidates:
        by_img.setdefault(img_p, []).append((slide_id, cx, cy, crop_sz))

    uninfected_records = []
    for img_p, items in by_img.items():
        bgr = cv2.imread(img_p)
        if bgr is None:
            continue
        for slide_id, cx, cy, crop_sz in items:
            patch = crop_square_reflect(bgr, cx, cy, crop_sz)
            out_path = out_dir / f"bbbc_uninf_{idx:06d}.png"
            cv2.imwrite(str(out_path), patch)
            uninfected_records.append({
                "image_path": str(out_path),
                "slide_id": slide_id,
                "species": "uninfected",
                "stage": "uninfected",
                "source": "bbbc041",
            })
            idx += 1

    all_recs = infected_records + uninfected_records
    print(f"[*] BBBC041 extracted {len(infected_records)} P. vivax stage crops + {len(uninfected_records)} uninfected crops.")
    return all_recs


def process_nih(raw_dir: Path, max_per_class: int = 3500) -> list[dict]:
    nih_dir = raw_dir / "nih"
    nih_dir.mkdir(parents=True, exist_ok=True)
    cell_dir = nih_dir / "cell_images"
    if not (cell_dir / "Parasitized").exists():
        zip_path = nih_dir / "cell_images.zip"
        if not zip_path.exists():
            download_file(NIH_URL, zip_path)
        print("Extracting NIH Malaria ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(nih_dir)

    rng = np.random.default_rng(42)
    exts = {".png", ".jpg", ".jpeg"}
    records = []
    for folder, sp, stg in [("Parasitized", "falciparum", "unknown"), ("Uninfected", "uninfected", "uninfected")]:
        files = sorted([p for p in (cell_dir / folder).iterdir() if p.suffix.lower() in exts])
        if len(files) > max_per_class:
            sel = rng.choice(len(files), size=max_per_class, replace=False)
            files = [files[i] for i in sorted(sel)]
        for p in files:
            records.append({
                "image_path": str(p),
                "slide_id": f"nih_{p.stem.split('_')[0]}",
                "species": sp,
                "stage": stg,
                "source": "nih",
            })
    print(f"[*] NIH indexed {len(records)} cell crops.")
    return records


def main():
    raw_dir = Path("data/raw/malaria")
    crop_dir = Path("data/processed/malaria_crops")
    splits_dir = Path("data/splits_malaria")
    splits_dir.mkdir(parents=True, exist_ok=True)

    records = []
    records.extend(process_mpidb(raw_dir, crop_dir))
    records.extend(process_bbbc041(raw_dir, crop_dir))
    records.extend(process_nih(raw_dir))

    df = pd.DataFrame(records)
    species_to_idx = {c: i for i, c in enumerate(SPECIES_CLASSES)}
    stage_to_idx = {c: i for i, c in enumerate(STAGE_CLASSES)}

    df["species_label"] = df["species"].map(species_to_idx)
    df["stage_label"] = df["stage"].map(lambda s: stage_to_idx.get(s, -100))

    with open(splits_dir / "class_mapping.json", "w") as f:
        json.dump({"species": species_to_idx, "stage": stage_to_idx}, f, indent=2)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(sgkf.split(df, df["species_label"], groups=df["slide_id"]))

    train_df = df.iloc[train_idx].copy()
    val_df = df.iloc[val_idx].copy()
    assert len(set(train_df["slide_id"]).intersection(set(val_df["slide_id"]))) == 0

    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir / "val.csv", index=False)

    print(f"\n[*] LEAKAGE-FREE MULTI-SPECIES SPLIT COMPLETE:")
    print(f"    Train: {len(train_df)} cells | Val: {len(val_df)} cells")
    print("    Species counts:\n", df["species"].value_counts())
    print("    Stage counts:\n", df["stage"].value_counts())


if __name__ == "__main__":
    main()
