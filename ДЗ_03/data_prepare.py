"""Prepare Oxford-IIIT Pet and the breed-disjoint HW03 retrieval manifest.

Run from the project directory:
    python data_prepare.py

The reviewed pairs below are fixed data-quality annotations for the official
Oxford-IIIT Pet release. A pHash shortlist and the images were inspected before
training. All choices are independent of learned embeddings or retrieval scores.
"""

import argparse
import csv
import hashlib
import io
import json
import random
import shutil
import tarfile
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn
from scipy.ndimage import uniform_filter


RESOURCES = (
    ("images.tar.gz", "5c4f3ee8e5d25df40f4fd59a7f44e54c"),
    ("annotations.tar.gz", "95a8c909bbe2e81eed6a22bccdf3f68f"),
)
DOWNLOAD_BASE = "https://thor.robots.ox.ac.uk/~vgg/data/pets/"

# Pairs accepted after inspecting the pHash <= 12 shortlist. The last connected
# Christmas-photo sequence was merged across the accepted Yorkshire pairs.
REVIEWED_PAIRS = (
    ('Abyssinian_11', 'Abyssinian_177'),
    ('Abyssinian_122', 'Abyssinian_172'),
    ('Abyssinian_151', 'Abyssinian_99'),
    ('Abyssinian_24', 'Abyssinian_56'),
    ('Abyssinian_24', 'Abyssinian_80'),
    ('Abyssinian_40', 'Abyssinian_63'),
    ('Abyssinian_5', 'Abyssinian_87'),
    ('Abyssinian_56', 'Abyssinian_80'),
    ('Birman_199', 'Birman_25'),
    ('Bombay_107', 'Bombay_132'),
    ('Bombay_107', 'Bombay_19'),
    ('Bombay_113', 'Bombay_157'),
    ('Bombay_114', 'Bombay_139'),
    ('Bombay_132', 'Bombay_19'),
    ('Bombay_136', 'Bombay_150'),
    ('Bombay_146', 'Bombay_82'),
    ('Bombay_38', 'Bombay_57'),
    ('Bombay_79', 'Bombay_97'),
    ('British_Shorthair_120', 'British_Shorthair_175'),
    ('British_Shorthair_160', 'British_Shorthair_278'),
    ('British_Shorthair_186', 'British_Shorthair_271'),
    ('Egyptian_Mau_100', 'Egyptian_Mau_44'),
    ('Egyptian_Mau_138', 'Egyptian_Mau_219'),
    ('Egyptian_Mau_186', 'Egyptian_Mau_6'),
    ('Egyptian_Mau_42', 'Egyptian_Mau_90'),
    ('Ragdoll_160', 'Ragdoll_161'),
    ('boxer_162', 'boxer_172'),
    ('chihuahua_64', 'chihuahua_65'),
    ('english_setter_92', 'english_setter_94'),
    ('german_shorthaired_150', 'german_shorthaired_3'),
    ('german_shorthaired_179', 'german_shorthaired_19'),
    ('german_shorthaired_180', 'german_shorthaired_20'),
    ('great_pyrenees_173', 'great_pyrenees_89'),
    ('havanese_16', 'havanese_24'),
    ('japanese_chin_137', 'japanese_chin_85'),
    ('japanese_chin_140', 'japanese_chin_88'),
    ('japanese_chin_158', 'japanese_chin_81'),
    ('japanese_chin_176', 'japanese_chin_20'),
    ('japanese_chin_187', 'japanese_chin_200'),
    ('japanese_chin_188', 'japanese_chin_78'),
    ('japanese_chin_194', 'japanese_chin_79'),
    ('keeshond_101', 'keeshond_162'),
    ('keeshond_103', 'keeshond_167'),
    ('keeshond_104', 'keeshond_170'),
    ('keeshond_139', 'keeshond_151'),
    ('keeshond_140', 'keeshond_97'),
    ('keeshond_141', 'keeshond_47'),
    ('keeshond_152', 'keeshond_99'),
    ('keeshond_175', 'keeshond_27'),
    ('leonberger_1', 'leonberger_187'),
    ('leonberger_145', 'leonberger_146'),
    ('leonberger_189', 'leonberger_2'),
    ('newfoundland_149', 'newfoundland_172'),
    ('newfoundland_149', 'newfoundland_2'),
    ('newfoundland_160', 'newfoundland_161'),
    ('newfoundland_172', 'newfoundland_2'),
    ('scottish_terrier_78', 'scottish_terrier_94'),
    ('shiba_inu_183', 'shiba_inu_186'),
    ('staffordshire_bull_terrier_143', 'staffordshire_bull_terrier_155'),
    ('staffordshire_bull_terrier_169', 'staffordshire_bull_terrier_171'),
    ('yorkshire_terrier_173', 'yorkshire_terrier_174'),
    ('yorkshire_terrier_173', 'yorkshire_terrier_175'),
    ('yorkshire_terrier_173', 'yorkshire_terrier_177'),
    ('yorkshire_terrier_173', 'yorkshire_terrier_180'),
    ('yorkshire_terrier_173', 'yorkshire_terrier_182'),
    ('yorkshire_terrier_175', 'yorkshire_terrier_182'),
    ('yorkshire_terrier_177', 'yorkshire_terrier_180'),
)


def digest_file(path, algorithm="sha256"):
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_annotations(data_root):
    records = []
    for original_split in ("trainval", "test"):
        source = data_root / "annotations" / f"{original_split}.txt"
        for line in source.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            image_id, class_id, _, _ = line.split()
            records.append({"image_id": image_id, "class_id": int(class_id)})
    records.sort(key=lambda row: row["image_id"])
    assert len({row["image_id"] for row in records}) == len(records)
    assert sorted({row["class_id"] for row in records}) == list(range(1, 38))
    return records


def ensure_data(data_root):
    """Fetch only if the two annotation lists or one listed JPEG is missing."""
    lists_exist = all((data_root / "annotations" / name).is_file()
                      for name in ("trainval.txt", "test.txt"))
    if lists_exist:
        records = read_annotations(data_root)
        if all((data_root / "images" / f"{row['image_id']}.jpg").is_file() for row in records):
            return
    archives = data_root / "archives"
    archives.mkdir(parents=True, exist_ok=True)
    for filename, md5 in RESOURCES:
        archive = archives / filename
        if not archive.is_file() or digest_file(archive, "md5") != md5:
            temporary = archive.with_suffix(".part")
            with urllib.request.urlopen(DOWNLOAD_BASE + filename, timeout=180) as source:
                with temporary.open("wb") as destination:
                    shutil.copyfileobj(source, destination, length=1024 * 1024)
            if digest_file(temporary, "md5") != md5:
                raise IOError(f"Archive checksum mismatch: {filename}. Run preparation again.")
            temporary.replace(archive)
        with tarfile.open(archive, "r:gz") as contents:
            for member in contents:
                name = Path(member.name)
                wanted = (member.isfile() and name.parts and name.parts[0] == "images"
                          and name.suffix == ".jpg") or member.name in {
                    "annotations/trainval.txt", "annotations/test.txt", "annotations/list.txt",
                    "annotations/README",
                }
                if not wanted:
                    continue
                if name.is_absolute() or ".." in name.parts:
                    raise ValueError(f"Invalid archive path: {name}")
                destination = data_root / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                with contents.extractfile(member) as source, destination.open("wb") as target:
                    shutil.copyfileobj(source, target)


def phash(image):
    gray = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    values = dctn(gray, type=2, norm="ortho")[:8, :8].reshape(-1)
    return np.packbits(values > np.median(values[1:]))


def inspect_images(data_root, source_rows):
    valid, exclusions, thumbs, hashes, flipped = [], [], [], [], []
    for row in source_rows:
        path = data_root / "images" / f"{row['image_id']}.jpg"
        try:
            raw = path.read_bytes()
            with Image.open(io.BytesIO(raw)) as opened:
                opened.load()
                image = ImageOps.exif_transpose(opened).convert("RGB")
        except (OSError, ValueError) as error:
            exclusions.append({"image_id": row["image_id"], "reason": f"unreadable: {error}",
                               "kept_image_id": ""})
            continue
        pixel_bytes = str(image.size).encode() + b"\0" + image.tobytes()
        valid.append({**row, "path": path.as_posix(), "raw_sha256": hashlib.sha256(raw).hexdigest(),
                      "pixel_sha256": hashlib.sha256(pixel_bytes).hexdigest()})
        thumbs.append(np.asarray(image.resize((64, 64), Image.Resampling.BILINEAR)))
        hashes.append(phash(image))
        flipped.append(phash(ImageOps.mirror(image)))
    return valid, exclusions, np.array(thumbs), np.array(hashes), np.array(flipped)


def deduplicate(records):
    raw_groups, pixel_groups = defaultdict(list), defaultdict(list)
    for row in records:
        raw_groups[row["raw_sha256"]].append(row)
        pixel_groups[row["pixel_sha256"]].append(row)
    kept, excluded = [], []
    for group in pixel_groups.values():
        group.sort(key=lambda row: row["image_id"])
        conflicting = len({row["class_id"] for row in group}) > 1
        if conflicting:
            removed, reason, representative = group, "exact_duplicate_conflicting_labels", ""
        else:
            kept.append(group[0])
            removed, reason, representative = group[1:], "exact_duplicate_rgb", group[0]["image_id"]
        for row in removed:
            excluded.append({"image_id": row["image_id"], "reason": reason,
                             "kept_image_id": representative})
    kept.sort(key=lambda row: row["image_id"])
    counts = {"raw_duplicates": sum(len(v) - 1 for v in raw_groups.values()),
              "pixel_duplicates": sum(len(v) - 1 for v in pixel_groups.values())}
    return kept, excluded, counts


def thumbnail_ssim(left, right):
    left, right = left.mean(axis=2) / 255.0, right.mean(axis=2) / 255.0
    mean_l, mean_r = uniform_filter(left, 7), uniform_filter(right, 7)
    var_l = uniform_filter(left * left, 7) - mean_l * mean_l
    var_r = uniform_filter(right * right, 7) - mean_r * mean_r
    covariance = uniform_filter(left * right, 7) - mean_l * mean_r
    numerator = (2 * mean_l * mean_r + 0.01 ** 2) * (2 * covariance + 0.03 ** 2)
    denominator = (mean_l * mean_l + mean_r * mean_r + 0.01 ** 2) * (var_l + var_r + 0.03 ** 2)
    return float((numerator / denominator)[3:-3, 3:-3].mean())


def near_candidates(records, thumbs, hashes, flipped):
    """64-bit DCT pHash distance <= 12, checking normal and mirrored images."""
    bit_counts = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    accepted = {tuple(sorted(pair)) for pair in REVIEWED_PAIRS}
    candidates = []
    for start in range(0, len(records), 64):
        query_hashes = hashes[start:start + 64, None, :]
        normal = bit_counts[query_hashes ^ hashes[None, :, :]].sum(axis=2)
        mirror = bit_counts[query_hashes ^ flipped[None, :, :]].sum(axis=2)
        best = np.minimum(normal, mirror)
        query, gallery = np.where(best <= 12)
        for q, g in zip(query + start, gallery):
            if g <= q or records[q]["pixel_sha256"] == records[g]["pixel_sha256"]:
                continue
            use_mirror = mirror[q - start, g] < normal[q - start, g]
            right = thumbs[g][:, ::-1] if use_mirror else thumbs[g]
            ids = records[q]["image_id"], records[g]["image_id"]
            candidates.append({"image_1": ids[0], "image_2": ids[1],
                               "class_1": records[q]["class_id"], "class_2": records[g]["class_id"],
                               "phash_distance": int(best[q - start, g]),
                               "mirror": bool(use_mirror),
                               "thumbnail_ssim": thumbnail_ssim(thumbs[q], right),
                               "accepted": tuple(sorted(ids)) in accepted})
    candidates.sort(key=lambda pair: (pair["phash_distance"], pair["image_1"], pair["image_2"]))
    return candidates


def assign_manifest(records):
    class_ids = sorted({row["class_id"] for row in records})
    random.Random(42).shuffle(class_ids)
    split_classes = {"train": class_ids[:23], "val": class_ids[23:30], "test": class_ids[30:]}
    class_split = {class_id: split for split, classes in split_classes.items() for class_id in classes}
    by_class = defaultdict(list)
    for row in records:
        by_class[row["class_id"]].append(row)
    manifest = []
    for class_id in sorted(by_class):
        split = class_split[class_id]
        for position, row in enumerate(sorted(by_class[class_id], key=lambda r: r["image_id"]), 1):
            role = "train" if split == "train" else "query" if position % 3 == 0 else "gallery"
            manifest.append({key: row[key] for key in ("image_id", "path", "class_id")}
                            | {"split": split, "role": role})

    parent = {row["image_id"]: row["image_id"] for row in records}
    by_id = {row["image_id"]: row for row in manifest}

    def find(image_id):
        while parent[image_id] != image_id:
            parent[image_id] = parent[parent[image_id]]
            image_id = parent[image_id]
        return image_id

    for left, right in REVIEWED_PAIRS:
        if left not in parent or right not in parent:
            continue
        assert by_id[left]["class_id"] == by_id[right]["class_id"]
        a, b = find(left), find(right)
        parent[max(a, b)] = min(a, b)
    groups = defaultdict(list)
    for image_id in by_id:
        groups[find(image_id)].append(image_id)
    near_rows, changes = [], []
    for group_id, ids in sorted(groups.items()):
        if len(ids) < 2:
            continue
        ids.sort()
        target_role = by_id[ids[0]]["role"]
        for image_id in ids:
            row = by_id[image_id]
            near_rows.append({"group_id": group_id, "image_id": image_id,
                              "class_id": row["class_id"], "split": row["split"],
                              "initial_role": row["role"], "role": target_role})
            if row["role"] != target_role:
                changes.append({"image_id": image_id, "split": row["split"],
                                "from_role": row["role"], "to_role": target_role, "group_id": group_id})
            row["role"] = target_role
    for split in ("val", "test"):
        gallery_counts = Counter(row["class_id"] for row in manifest
                                 if row["split"] == split and row["role"] == "gallery")
        gallery_size = sum(gallery_counts.values())
        for row in manifest:
            if row["split"] == split and row["role"] == "query":
                assert 0 < gallery_counts[row["class_id"]] < gallery_size
    assert len({row["image_id"] for row in manifest}) == len(manifest)
    assert set(split_classes["train"]).isdisjoint(split_classes["val"] + split_classes["test"])
    assert set(split_classes["val"]).isdisjoint(split_classes["test"])
    return manifest, near_rows, changes, split_classes


def prepare_dataset(data_root=Path("data/oxford-iiit-pet"), output_dir=Path(".")):
    data_root, output_dir = Path(data_root), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ensure_data(data_root)
    source_rows = read_annotations(data_root)
    valid, invalid, thumbs, hashes, flipped = inspect_images(data_root, source_rows)
    records, duplicate_rows, duplicate_counts = deduplicate(valid)
    candidates = near_candidates(valid, thumbs, hashes, flipped)
    manifest, near_rows, changes, split_classes = assign_manifest(records)
    unlisted = sorted({p.stem for p in (data_root / "images").glob("*.jpg")}
                      - {row["image_id"] for row in source_rows})
    exclusions = invalid + duplicate_rows + [
        {"image_id": name, "reason": "not_in_trainval_or_test_lists", "kept_image_id": ""}
        for name in unlisted
    ]
    write_csv(output_dir / "manifest.csv", manifest, ["image_id", "path", "class_id", "split", "role"])
    write_csv(output_dir / "near_groups.csv", near_rows,
              ["group_id", "image_id", "class_id", "split", "initial_role", "role"])
    write_csv(output_dir / "role_changes.csv", changes,
              ["image_id", "split", "from_role", "to_role", "group_id"])
    write_csv(output_dir / "exclusions.csv", exclusions, ["image_id", "reason", "kept_image_id"])
    write_csv(output_dir / "data" / "candidate_pairs.csv", candidates,
              ["image_1", "image_2", "class_1", "class_2", "phash_distance", "mirror",
               "thumbnail_ssim", "accepted"])
    accepted = [{"image_1": a, "image_2": b, "reason": "visually_confirmed_near_identical_or_same_series"}
                for a, b in REVIEWED_PAIRS]
    write_csv(output_dir / "data" / "accepted_pairs.csv", accepted, ["image_1", "image_2", "reason"])
    class_names = {str(row["class_id"]): row["image_id"].rsplit("_", 1)[0] for row in records}
    (output_dir / "class_names.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    counts = {split: dict(Counter(row["role"] for row in manifest if row["split"] == split))
              for split in split_classes}
    audit = {"source_images": len(source_rows), "included_images": len(manifest),
             "excluded_images": len(invalid) + len(duplicate_rows), "unlisted_jpeg_files": len(unlisted),
             "invalid_images": len(invalid), **duplicate_counts,
             "class_ids": split_classes, "counts": counts,
             "near_groups": len({row["group_id"] for row in near_rows}), "near_images": len(near_rows),
             "phash_candidates": len(candidates), "accepted_near_pairs": len(accepted),
             "changed_roles": len(changes),
             "role_rule": "Sorted image_id per class, 1-based positions 3,6,... query; each reviewed "
                          "near group inherits the earliest image_id role",
             "exact_hashes": "SHA256 encoded bytes and decoded RGB pixels+size after EXIF transpose",
             "near_method": "64-bit DCT pHash of original and horizontally reflected image; "
                            "within-breed candidates at Hamming<=12 visually reviewed before training; top cross-breed candidates rejected as unrelated images. Confirmed "
                            "near-identical photos and sequences are grouped; no near-duplicate removal.",
             "near_coverage": "Heuristic detection and visual review; unrecognized similar scenes may remain.",
             "archive_md5": dict(RESOURCES)}
    (output_dir / "data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest, audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data/oxford-iiit-pet"))
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    _, result = prepare_dataset(args.data_root, args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
