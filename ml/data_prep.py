"""
CropGuard Data Preparation and Manifest Generator.

Handles:
1. Scanning data/raw/<source>/<crop>__<disease>/
2. SHA-256 exact deduplication and corrupt image filtering
3. Perceptual hashing (imagehash) near-duplicate cluster detection
4. Domain mapping via config/data_sources.json
5. Plot-based and cluster-based group splitting
   (val and test are strictly field-only in both lab_to_field and mixed modes)
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd
from PIL import Image

try:
    import imagehash
except ImportError:
    imagehash = None


def load_domain_mapping(config_path: Path) -> Dict[str, str]:
    """Load source to domain mapping. Unknown sources will raise a ValueError."""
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
        # Verify can leave file pointer in dirty state, test reload
        with Image.open(filepath) as img:
            img.load()
        return True
    except Exception:
        return False


def cluster_near_duplicates(
    records: List[Dict], max_hamming_distance: int = 4
) -> List[Dict]:
    """
    Cluster near-duplicate images using perceptual hash Hamming distance.
    Uses connected components: images within threshold distance share a cluster_id.
    """
    if imagehash is None or not records:
        for idx, rec in enumerate(records):
            rec["cluster_id"] = f"cluster_{idx}"
        return records

    hashes = []
    for rec in records:
        ph = rec.get("phash")
        hashes.append(imagehash.hex_to_hash(ph) if ph else None)

    n = len(records)
    parent = list(range(n))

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

    # Compute pairwise distances
    for i in range(n):
        if hashes[i] is None:
            continue
        for j in range(i + 1, n):
            if hashes[j] is None:
                continue
            if (hashes[i] - hashes[j]) <= max_hamming_distance:
                union(i, j)

    for i in range(n):
        root = find(i)
        records[i]["cluster_id"] = f"cluster_{root}"

    return records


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
    if n == 1:
        # If only 1 group exists, assign to test or val per field requirement
        return set(), set(), set(unique_groups)

    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    if n_val == 0 and n > 1:
        n_val = 1
    if (n_train + n_val) >= n:
        n_train = max(0, n - n_val - 1)

    train_set = set(unique_groups[:n_train])
    val_set = set(unique_groups[n_train : n_train + n_val])
    test_set = set(unique_groups[n_train + n_val :])
    if not test_set and n > 2:
        test_set.add(unique_groups[-1])
        val_set.discard(unique_groups[-1])

    return train_set, val_set, test_set


def assign_splits(
    records: List[Dict], mode: str, seed: int = 42
) -> List[Dict]:
    """
    Assign samples to train, val, test splits.
    Constraint:
    - Val and Test contain ONLY field-domain images in BOTH modes.
    - lab_to_field: train = lab only; val & test = field split by plot/cluster.
    - mixed: train = lab + subset of field plots; val & test = remaining field plots.
    - Connected near-duplicate clusters must never be split across different partitions.
    """
    # 1. Merge plot_id and cluster_id into atomic supergroups
    # If two images share a cluster or plot, they must stay in the same supergroup
    supergroup_map: Dict[str, str] = {}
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

    # All lab records go to train in both modes
    for r in lab_records:
        r["split"] = "train"

    field_supergroups = list({r["supergroup"] for r in field_records})

    if mode == "lab_to_field":
        # Val and Test split field data 50/50; Train has no field data
        _, val_groups, test_groups = split_groups(
            field_supergroups, train_ratio=0.0, val_ratio=0.5, seed=seed
        )
        for r in field_records:
            if r["supergroup"] in val_groups:
                r["split"] = "val"
            else:
                r["split"] = "test"

    elif mode == "mixed":
        # Train takes lab + a portion of field (e.g. 50%), Val takes 25%, Test takes 25%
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


def prepare_dataset(
    raw_dir: Path,
    config_sources_path: Path,
    out_manifest_path: Path,
    mode: str = "lab_to_field",
    seed: int = 42,
) -> pd.DataFrame:
    """Scan raw images, deduplicate, cluster, split, and generate manifest."""
    source_to_domain = load_domain_mapping(config_sources_path)

    # Ingest metadata.csv for 'own' source if present
    own_metadata = {}
    own_meta_path = raw_dir / "own" / "metadata.csv"
    if own_meta_path.exists():
        df_meta = pd.read_csv(own_meta_path)
        for _, row in df_meta.iterrows():
            if "filename" in row and "plot_id" in row:
                own_metadata[str(row["filename"]).strip()] = str(row["plot_id"]).strip()

    seen_hashes: Set[str] = set()
    records: List[Dict] = []

    # Iterate over data/raw/<source>/<crop>__<disease>/*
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

                if not verify_image(img_path):
                    continue  # Skip corrupt images

                file_hash = compute_sha256(img_path)
                if file_hash in seen_hashes:
                    continue  # Exact duplicate drop
                seen_hashes.add(file_hash)

                phash_val = compute_phash(img_path)

                # Determine plot_id
                plot_id = own_metadata.get(img_path.name)
                if not plot_id:
                    # Synthetic individual plot for lab or unmapped field images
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

    # 1. Perceptual near-duplicate clustering
    records = cluster_near_duplicates(records, max_hamming_distance=4)

    # 2. Partition splits respecting plot and cluster isolation
    records = assign_splits(records, mode=mode, seed=seed)

    df_out = pd.DataFrame(records)
    cols = ["path", "crop", "disease", "source", "domain", "plot_id", "split"]
    df_manifest = df_out[cols]

    out_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    df_manifest.to_csv(out_manifest_path, index=False)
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
        "--mode",
        choices=["lab_to_field", "mixed"],
        default="lab_to_field",
        help="lab_to_field or mixed split mode",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting")
    args = parser.parse_args()

    manifest = prepare_dataset(
        raw_dir=args.raw_dir,
        config_sources_path=args.config_sources,
        out_manifest_path=args.out_manifest,
        mode=args.mode,
        seed=args.seed,
    )
    print(f"Generated manifest with {len(manifest)} samples saved to {args.out_manifest}")


if __name__ == "__main__":
    main()
