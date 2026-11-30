import os
import shutil
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

# ─────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────
CLAHE_DIR  = r"D:\Ripening Detection of Mango\clahe_preprocessed"
SPLITS_DIR = r"D:\Ripening Detection of Mango\splits"

CLASSES = [
    "Stage_0 (Unripe)",
    "Stage_1(Early Ripe)",
    "Stage_2 (Partially Ripe)",
    "Stage_3 (Ripe)",
]

# Ratios for new split
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.10
TEST_RATIO  = 0.20

# Golden ratio
PHI = 1.618

# How many golden crops per image (max 4: TL, TR, BL, BR)
GOLDEN_CROPS_PER_IMAGE = 4

# Extra standard augmentations per image (flip / rotate / etc.)
EXTRA_AUG_PER_IMAGE = 2  # keep small to avoid exploding dataset


# ─────────────────────────────────────────
# CREATE OUTPUT FOLDERS
# ─────────────────────────────────────────
for split in ["train", "val", "test"]:
    for cls in CLASSES:
        os.makedirs(os.path.join(SPLITS_DIR, split, cls), exist_ok=True)


# ─────────────────────────────────────────
# GOLDEN RATIO CROPS
# ─────────────────────────────────────────
def golden_crops(image):
    """
    Divide image into 4 parts using golden ratio and return 4 crops:
    top-left, top-right, bottom-left, bottom-right.
    Each resized back to original size.
    """
    h, w = image.shape[:2]

    x = int(w / PHI)  # vertical split
    y = int(h / PHI)  # horizontal split

    # Ensure bounds
    x = max(1, min(w-1, x))
    y = max(1, min(h-1, y))

    crops = []

    # Top-left
    tl = image[0:y, 0:x]
    if tl.size != 0:
        crops.append(cv2.resize(tl, (w, h)))

    # Top-right
    tr = image[0:y, x:w]
    if tr.size != 0:
        crops.append(cv2.resize(tr, (w, h)))

    # Bottom-left
    bl = image[y:h, 0:x]
    if bl.size != 0:
        crops.append(cv2.resize(bl, (w, h)))

    # Bottom-right
    br = image[y:h, x:w]
    if br.size != 0:
        crops.append(cv2.resize(br, (w, h)))

    return crops


# ─────────────────────────────────────────
# EXTRA AUGMENTATIONS (ON TRAIN ONLY)
# ─────────────────────────────────────────
def extra_augment(image, aug_idx):
    """
    Simple extra augmentations:
      0: horizontal flip
      1: small rotation
      2: brightness/contrast jitter
    """
    h, w = image.shape[:2]

    if aug_idx == 0:
        # Horizontal flip
        return cv2.flip(image, 1)

    elif aug_idx == 1:
        # Small rotation ±15°
        angle  = np.random.uniform(-15, 15)
        center = (w // 2, h // 2)
        M      = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, M, (w, h),
                              borderMode=cv2.BORDER_REFLECT)

    elif aug_idx == 2:
        # Brightness/contrast jitter
        alpha = np.random.uniform(0.8, 1.2)    # contrast
        beta  = np.random.randint(-20, 20)     # brightness
        aug   = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
        return aug

    return image


# ─────────────────────────────────────────
# STEP 1 — BUILD SPLIT LISTS
# ─────────────────────────────────────────
def build_splits():
    print("\n" + "=" * 70)
    print("STEP 1 — Creating 70/10/20 stratified split from CLAHE-preprocessed data")
    print("=" * 70)

    split_data = {"train": [], "val": [], "test": []}

    for cls in CLASSES:
        cls_dir = os.path.join(CLAHE_DIR, cls)
        files   = sorted([
            f for f in os.listdir(cls_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])

        # First split train+val vs test
        train_val, test = train_test_split(
            files,
            test_size=TEST_RATIO,
            random_state=42
        )

        # Then split train vs val within train_val
        val_size_adj = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
        train, val   = train_test_split(
            train_val,
            test_size=val_size_adj,
            random_state=42
        )

        print(f"\n  📂 {cls}")
        print(f"     Total : {len(files)}")
        print(f"     Train : {len(train)}")
        print(f"     Val   : {len(val)}")
        print(f"     Test  : {len(test)}")

        split_data["train"].append((cls, train))
        split_data["val"].append((cls, val))
        split_data["test"].append((cls, test))

    return split_data


# ─────────────────────────────────────────
# STEP 2 — COPY VAL & TEST (NO AUGMENTATION)
# ─────────────────────────────────────────
def copy_val_test(split_data):
    print("\n" + "=" * 70)
    print("STEP 2 — Copying validation and test sets (no augmentation)")
    print("=" * 70)

    for split in ["val", "test"]:
        total = 0
        for cls, files in split_data[split]:
            src_dir = os.path.join(CLAHE_DIR, cls)
            dst_dir = os.path.join(SPLITS_DIR, split, cls)

            for fname in files:
                src = os.path.join(src_dir, fname)
                dst = os.path.join(dst_dir, fname)
                shutil.copy2(src, dst)
                total += 1

        print(f"  ✅ {split.upper()} — {total} images copied.")


# ─────────────────────────────────────────
# STEP 3 — TRAIN SET: COPY + GOLDEN RATIO CROPS + EXTRA AUG
# ─────────────────────────────────────────
def build_train_with_golden(split_data):
    print("\n" + "=" * 70)
    print("STEP 3 — Building TRAIN set with golden-ratio crops + extra augmentation")
    print("=" * 70)

    for cls, files in split_data["train"]:
        src_dir = os.path.join(CLAHE_DIR, cls)
        dst_dir = os.path.join(SPLITS_DIR, "train", cls)

        saved = 0

        for fname in files:
            img_path = os.path.join(src_dir, fname)
            img      = cv2.imread(img_path)

            if img is None:
                continue

            h, w = img.shape[:2]
            if (h, w) != (224, 224):
                img = cv2.resize(img, (224, 224))

            stem = Path(fname).stem

            # 1) Save original
            out_orig = os.path.join(dst_dir, f"{stem}_orig.jpg")
            cv2.imwrite(out_orig, img)
            saved += 1

            # 2) Golden ratio crops (up to GOLDEN_CROPS_PER_IMAGE)
            crops = golden_crops(img)
            for i, crop in enumerate(crops[:GOLDEN_CROPS_PER_IMAGE]):
                out_gc = os.path.join(dst_dir, f"{stem}_golden{i+1}.jpg")
                cv2.imwrite(out_gc, crop)
                saved += 1

            # 3) Extra augmentations on original (not on every golden crop to limit size)
            for aug_i in range(EXTRA_AUG_PER_IMAGE):
                aug_img = extra_augment(img, aug_i)
                out_aug = os.path.join(dst_dir, f"{stem}_aug{aug_i+1}.jpg")
                cv2.imwrite(out_aug, aug_img)
                saved += 1

        print(f"  📂 {cls} → {saved} train images (orig + golden + aug)")


# ─────────────────────────────────────────
# STEP 4 — VERIFY FINAL SPLITS
# ─────────────────────────────────────────
def verify_splits():
    print("\n📁 Final split structure (after golden-ratio augmentation):")
    print("=" * 70)

    grand_total = 0
    for split in ["train", "val", "test"]:
        split_total = 0
        print(f"\n  📂 {split}/")
        for cls in CLASSES:
            cls_dir = os.path.join(SPLITS_DIR, split, cls)
            count   = len([
                f for f in os.listdir(cls_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ])
            print(f"       📂 {cls}/  →  {count} images")
            split_total += count
        print(f"     Subtotal: {split_total}")
        grand_total += split_total

    print("=" * 70)
    print(f"  ✅ Grand Total (all splits): {grand_total} images")


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
if __name__ == "__main__":
    splits = build_splits()
    copy_val_test(splits)
    build_train_with_golden(splits)
    verify_splits()

    print("\n✅ Phase 3 Complete!")
    print(f"   Splits saved in: {SPLITS_DIR}")
