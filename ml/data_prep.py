"""
CropGuard Data Preparation and Manifest Generator.

Optimized Pipeline:
1. Scan raw images from data/raw/<source>/<crop>__<disease>/.
2. Drop corrupt images and exact SHA-256 byte duplicates.
3. Vectorized cross-domain deduplication:
   - Compute perceptual hash arrays (bool[64]).
   - Drop field images that are near-duplicates (Hamming dist <= 4) of ANY lab image.
4. Vectorized field-only clustering:
   - Pairwise distance computed ONLY among remaining field images.
   - Lab-vs-lab clustering is skipped.
5. Strict group-aware partitioning:
   - Val and test contain ONLY field images.
   - Supergroups (plots + near-duplicate clusters) never split across partitions.
   - Requires every class to have at least 1 val and 1 test image (warns loudly otherwise).
6. Comprehensive metric logging to data/processed/prep_report.json.
"""

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from PIL import Image

try:
    import imagehash
except ImportError:
    imagehash = None

logger = logging.getLogger("CropGuard.DataPrep")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def load_domain_mapping(config_path: Path) -> Dict[str, str]:
    """Load source to domain mapping. Unknown sources raise ValueError."""
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_sha256(filepath: Path) -> str:
    """Compute exact SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_phash(filepath: Path) -> str | None:
    """Compute perceptual hash if imagehash is available."""
    if imagehash is None:
        return None
    try:
        with Image.open(filepath) as img:
            return str(imagehash.phash(img))
    except Exception:
        return None


def verify_image(filepath: Path) -> bool:
    """Verify that an image is valid and not corrupted."""
    try:
        with Image.open(filepath) as img:
            img.verify()
        with Image.open(filepath) as img:
            img.load()
        return True
    except Exception:
        return False


def hex_to_bool_array(hex_str: str) -> np.ndarray:
    """Convert a 16-character hex hash string into a 64-element boolean array."""
    val = int(hex_str, 16)
    return np.array([(val >> (63 - i)) & 1 for i in range(64)], dtype=bool)


def filter_and_cluster_perceptual(
    records: List[Dict], max_hamming_distance: int = 4
) -> Tuple[List[Dict], int, int]:
    """
    Optimized vectorized perceptual hashing:
    1. Filter out field images that are near-duplicates of ANY lab image.
    2. Cluster only remaining field images against each other.
    3. Skip lab-vs-lab clustering (lab images get independent dummy cluster IDs).

    Returns:
        (filtered_records, dropped_cross_domain_count, num_field_clusters)
    """
    has_any_phash = any(r.get("phash") for r in records)
    if (imagehash is None and not has_any_phash) or not records:
        for idx, rec in enumerate(records):
            rec["cluster_id"] = f"cluster_{idx}"
        return records, 0, 0

    lab_records = [r for r in records if r["domain"] == "lab"]
    field_records = [r for r in records if r["domain"] == "field"]

    # Assign distinct trivial cluster IDs to all lab records
    for idx, r in enumerate(lab_records):
        r["cluster_id"] = f"lab_c_{idx}"

    if not field_records:
        return lab_records, 0, 0

    # Build boolean arrays for field images
    valid_field_mask = [r.get("phash") is not None for r in field_records]
    field_hashes = np.array(
        [hex_to_bool_array(r["phash"]) for r in field_records if r.get("phash") is not None]
    )

    dropped_cross_domain = 0
    clean_field_records: List[Dict] = []
    clean_field_hashes: List[np.ndarray] = []

    # 1. Vectorized Cross-Domain Filtering: Drop field images near any lab image
    if lab_records and len(field_hashes) > 0:
        lab_valid_hashes = [
            hex_to_bool_array(r["phash"]) for r in lab_records if r.get("phash") is not None
        ]
        if lab_valid_hashes:
            lab_arr = np.array(lab_valid_hashes)  # shape (L, 64)
            # Compute pairwise distance between each field image and all lab images
            # field_hashes: (F, 64)
            field_idx = 0
            for r in field_records:
                if r.get("phash") is None:
                    clean_field_records.append(r)
                    continue

                f_vec = field_hashes[field_idx]
                field_idx += 1
                # Vectorized Hamming distance against all lab images: sum(f_vec != lab_arr, axis=1)
                dists = np.count_nonzero(f_vec != lab_arr, axis=1)
                if np.any(dists <= max_hamming_distance):
                    dropped_cross_domain += 1
                    logger.debug(f"Dropping field image {r['path']} (near-duplicate of lab image)")
                else:
                    clean_field_records.append(r)
                    clean_field_hashes.append(f_vec)
        else:
            clean_field_records = field_records
            clean_field_hashes = list(field_hashes)
    else:
        clean_field_records = field_records
        clean_field_hashes = list(field_hashes)

    # 2. Vectorized Pairwise Clustering among Field Images Only
    n_field = len(clean_field_records)
    parent = list(range(n_field))

    def find(i: int) -> int:
        if parent[i] == i:
            return i
        parent[i] = find(parent[i])
        return parent[i]

    def union(i: int, j: int) -> None:
        root_i = find(i)
        root_j = find(j)
        if root_i != root_j:
            parent[root_i] = root_j

    if len(clean_field_hashes) > 1:
        f_matrix = np.array(clean_field_hashes)  # shape (M, 64)
        m = len(f_matrix)
        # Vectorized pairwise computation across M field images
        for i in range(m):
            # Compute distances from i to all j > i
            diffs = np.count_nonzero(f_matrix[i] != f_matrix[i + 1 :], axis=1)
            matching_offsets = np.where(diffs <= max_hamming_distance)[0]
            for offset in matching_offsets:
                j = (i + 1) + offset
                union(i, j)

    for i in range(n_field):
        root = find(i)
        clean_field_records[i]["cluster_id"] = f"field_cluster_{root}"

    num_clusters = len({r["cluster_id"] for r in clean_field_records})
    combined = lab_records + clean_field_records
    return combined, dropped_cross_domain, num_clusters


def split_groups(
    groups: List[str],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Tuple[Set[str], Set[str], Set[str]]:
    """Deterministically partition group IDs into train, val, and test disjoint sets."""
    import random

    rng = random.Random(seed)
    unique_groups = sorted(list(set(groups)))
    rng.shuffle(unique_groups)

    n = len(unique_groups)
    if n == 0:
        return set(), set(), set()
    if n == 1:
        return set(), set(unique_groups), set()

    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    if n_val == 0 and n > 1:
        n_val = 1
    if (n_train + n_val) >= n:
        n_train = max(0, n - n_val - 1)

    train_set = set(unique_groups[:n_train])
    val_set = set(unique_groups[n_train : n_train + n_val])
    test_set = set(unique_groups[n_train + n_val :])

    if not test_set and n >= 2:
        if val_set:
            last = sorted(list(val_set))[-1]
            val_set.remove(last)
            test_set.add(last)

    return train_set, val_set, test_set


def assign_splits(records: List[Dict], mode: str, seed: int = 42) -> List[Dict]:
    """
    Assign samples to train, val, test splits.
    Constraint:
    - Val and Test contain ONLY field-domain images in BOTH modes.
    - lab_to_field: train = lab only; val & test = field split by plot/cluster.
    - mixed: train = lab + subset of field plots; val & test = remaining field plots.
    - Connected near-duplicate clusters must never be split across different partitions.
    """
    parent: Dict[str, str] = {}

    def get_parent(item: str) -> str:
        if item not in parent:
            parent[item] = item
        if parent[item] == item:
            return item
        parent[item] = get_parent(parent[item])
        return parent[item]

    def join_items(a: str, b: str) -> None:
        ra = get_parent(a)
        rb = get_parent(b)
        if ra != rb:
            parent[ra] = rb

    for rec in records:
        p_id = f"plot:{rec['plot_id']}"
        c_id = f"cluster:{rec['cluster_id']}"
        join_items(p_id, c_id)

    for rec in records:
        rec["supergroup"] = get_parent(f"plot:{rec['plot_id']}")

    lab_records = [r for r in records if r["domain"] == "lab"]
    field_records = [r for r in records if r["domain"] == "field"]

    for r in lab_records:
        r["split"] = "train"

    field_supergroups = list({r["supergroup"] for r in field_records})

    if mode == "lab_to_field":
        _, val_groups, test_groups = split_groups(
            field_supergroups, train_ratio=0.0, val_ratio=0.5, seed=seed
        )
        for r in field_records:
            if r["supergroup"] in val_groups:
                r["split"] = "val"
            else:
                r["split"] = "test"

    elif mode == "mixed":
        train_fg, val_fg, test_fg = split_groups(
            field_supergroups, train_ratio=0.5, val_ratio=0.25, seed=seed
        )
        for r in field_records:
            if r["supergroup"] in train_fg:
                r["split"] = "train"
            elif r["supergroup"] in val_fg:
                r["split"] = "val"
            else:
                r["split"] = "test"
    else:
        raise ValueError(f"Unsupported mode: {mode}. Must be 'lab_to_field' or 'mixed'.")

    return records


def verify_per_class_coverage(df: pd.DataFrame) -> List[str]:
    """
    Check that every crop__disease class has at least 1 image in val and 1 in test.
    Returns list of warning messages for missing classes.
    """
    warnings: List[str] = []
    df["full_class"] = df["crop"] + "__" + df["disease"]
    classes = sorted(df["full_class"].unique().tolist())

    for c in classes:
        c_df = df[df["full_class"] == c]
        val_count = int(np.sum(c_df["split"] == "val"))
        test_count = int(np.sum(c_df["split"] == "test"))

        if val_count == 0 or test_count == 0:
            msg = (
                f"⚠️ CLASS COVERAGE WARNING: Class '{c}' has {val_count} val images "
                f"and {test_count} test images! Every class should ideally have at least 1 in val and 1 in test."
            )
            warnings.append(msg)
            logger.warning(msg)

    return warnings


def prepare_dataset(
    raw_dir: Path,
    config_sources_path: Path,
    out_manifest_path: Path,
    report_path: Path = Path("data/processed/prep_report.json"),
    mode: str = "lab_to_field",
    seed: int = 42,
) -> pd.DataFrame:
    """Scan raw images, deduplicate, cluster, split, check coverage, and export report."""
    source_to_domain = load_domain_mapping(config_sources_path)

    own_metadata = {}
    own_meta_path = raw_dir / "own" / "metadata.csv"
    if own_meta_path.exists():
        df_meta = pd.read_csv(own_meta_path)
        for _, row in df_meta.iterrows():
            if "filename" in row and "plot_id" in row:
                own_metadata[str(row["filename"]).strip()] = str(row["plot_id"]).strip()

    seen_hashes: Set[str] = set()
    records: List[Dict] = []
    raw_scanned_count = 0
    corrupt_dropped_count = 0
    exact_sha_dropped_count = 0

    for source_dir in sorted(raw_dir.glob("*")):
        if not source_dir.is_dir() or source_dir.name.startswith("."):
            continue

        source_name = source_dir.name
        if source_name not in source_to_domain:
            raise ValueError(
                f"Unknown data source '{source_name}' in {source_dir}. "
                f"Source must be defined in {config_sources_path}."
            )
        domain = source_to_domain[source_name]

        for class_dir in sorted(source_dir.glob("*")):
            if not class_dir.is_dir() or "__" not in class_dir.name:
                continue

            crop, disease = class_dir.name.split("__", 1)

            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                    continue

                raw_scanned_count += 1

                if not verify_image(img_path):
                    corrupt_dropped_count += 1
                    continue

                file_hash = compute_sha256(img_path)
                if file_hash in seen_hashes:
                    exact_sha_dropped_count += 1
                    continue
                seen_hashes.add(file_hash)

                phash_val = compute_phash(img_path)

                plot_id = own_metadata.get(img_path.name)
                if not plot_id:
                    plot_id = f"{source_name}_{class_dir.name}_{img_path.stem}"

                records.append(
                    {
                        "path": str(img_path.as_posix()),
                        "crop": crop,
                        "disease": disease,
                        "source": source_name,
                        "domain": domain,
                        "plot_id": plot_id,
                        "sha256": file_hash,
                        "phash": phash_val,
                    }
                )

    if not records:
        out_manifest_path.parent.mkdir(parents=True, exist_ok=True)
        empty_df = pd.DataFrame(
            columns=["path", "crop", "disease", "source", "domain", "plot_id", "split"]
        )
        empty_df.to_csv(out_manifest_path, index=False)
        return empty_df

    # 1. Vectorized Cross-Domain Filtering & Field-Only Clustering
    records, dropped_cross_domain, num_field_clusters = filter_and_cluster_perceptual(
        records, max_hamming_distance=4
    )

    # 2. Partition splits
    records = assign_splits(records, mode=mode, seed=seed)

    df_out = pd.DataFrame(records)
    cols = ["path", "crop", "disease", "source", "domain", "plot_id", "split"]
    df_manifest = df_out[cols]

    out_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    df_manifest.to_csv(out_manifest_path, index=False)

    # 3. Class coverage validation
    coverage_warnings = verify_per_class_coverage(df_manifest)

    # 4. Generate & Save Preparation Report
    split_counts = df_manifest["split"].value_counts().to_dict()
    report = {
        "raw_images_scanned": raw_scanned_count,
        "corrupt_images_dropped": corrupt_dropped_count,
        "exact_sha_duplicates_dropped": exact_sha_dropped_count,
        "cross_domain_near_duplicates_dropped": dropped_cross_domain,
        "total_clean_manifest_samples": len(df_manifest),
        "field_clusters_formed": num_field_clusters,
        "split_distribution": split_counts,
        "coverage_warnings": coverage_warnings,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== Data Preparation Summary ===")
    print(f"Scanned: {raw_scanned_count}")
    print(f"Dropped Corrupt: {corrupt_dropped_count}")
    print(f"Dropped Exact SHA: {exact_sha_dropped_count}")
    print(f"Dropped Field-Near-Lab Duplicates: {dropped_cross_domain}")
    print(f"Clean Manifest: {len(df_manifest)} samples across splits: {split_counts}")
    print(f"Report saved to: {report_path}\n")

    return df_manifest


def main():
    parser = argparse.ArgumentParser(description="CropGuard Data Preparation")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--config-sources", type=Path, default=Path("config/data_sources.json")
    )
    parser.add_argument(
        "--out-manifest", type=Path, default=Path("data/processed/manifest.csv")
    )
    parser.add_argument(
        "--report-path", type=Path, default=Path("data/processed/prep_report.json")
    )
    parser.add_argument(
        "--mode",
        choices=["lab_to_field", "mixed"],
        default="lab_to_field",
        help="lab_to_field or mixed split mode",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting")
    args = parser.parse_args()

    prepare_dataset(
        raw_dir=args.raw_dir,
        config_sources_path=args.config_sources,
        out_manifest_path=args.out_manifest,
        report_path=args.report_path,
        mode=args.mode,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
