"""Extract frozen MagFace-iResNet50 embeddings from SurvFace image manifests.

This uses the official QMagFace/MagFace inference architecture, the released
MagFace iResNet-50 checkpoint, BGR ToTensor scaling, and the study's existing
whole-crop 112x112 INTER_LINEAR resize. It reads archive members in place and
does not extract or rewrite the source dataset.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import zipfile
from collections import namedtuple
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
QMAGFACE_ROOT = ROOT / "research/external/qmagface"
CHECKPOINT = ROOT / "models/qmagface/magface_iresnet50_MS1MV2_ddp_fp32.pth"
sys.path.insert(0, str(QMAGFACE_ROOT))

from preprocessing.magface.network_inf import builder_inf  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def repo_commit() -> str:
    result = subprocess.run(
        ["git", "-C", str(QMAGFACE_ROOT), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    )
    return result.stdout.strip()


def parse_archive_path(value: str) -> tuple[Path, str]:
    archive_rel, separator, member = value.partition("::")
    if not separator or not archive_rel or not member:
        raise ValueError(f"Expected archive::member path, got {value!r}")
    archive = (ROOT / archive_rel).resolve()
    archive.relative_to(ROOT.resolve())
    return archive, member


def load_image(row: dict[str, str], archive_cache: dict[Path, zipfile.ZipFile]) -> np.ndarray:
    archive_path, member = parse_archive_path(row["path"])
    archive = archive_cache.get(archive_path)
    if archive is None:
        archive = zipfile.ZipFile(archive_path)
        archive_cache[archive_path] = archive
    encoded = archive.read(member)
    actual_hash = sha256_bytes(encoded)
    if actual_hash != row["sha256"]:
        raise RuntimeError(f"Image hash mismatch for {row['path']}: {actual_hash}")
    image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise RuntimeError(f"Unreadable 3-channel image: {row['path']}")
    image = cv2.resize(image, (112, 112), interpolation=cv2.INTER_LINEAR)
    # The official MagFace/QMagFace inference code uses cv2.imread (BGR) and
    # torchvision.transforms.ToTensor(), which converts HWC [0,255] to CHW [0,1].
    tensor = np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32) / 255.0
    return tensor


def make_manifest(images_csv: Path, out_dir: Path, image_rows: list[dict[str, Any]],
                  embeddings: np.ndarray, batch_size: int, device: torch.device) -> dict[str, Any]:
    embeddings_path = out_dir / "magface_embeddings.npy"
    features_path = out_dir / "magface_image_features.csv"
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "extractor_script": str(Path(__file__).relative_to(ROOT)),
        "extractor_script_sha256": sha256_file(Path(__file__)),
        "source_image_manifest": str(images_csv.relative_to(ROOT)),
        "source_image_manifest_sha256": sha256_file(images_csv),
        "image_count": len(image_rows),
        "image_hashes_verified": True,
        "preprocessing": "BGR; resize whole provided crop to 112x112 with OpenCV INTER_LINEAR; float32 ToTensor scaling to [0,1]; NCHW",
        "architecture": "MagFace iResNet-50, 512-d embedding, official QMagFace inference implementation",
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": sha256_file(CHECKPOINT),
        "qmagface_repository_commit": repo_commit(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "batch_size": batch_size,
        "embedding_array_sha256": sha256_file(embeddings_path),
        "image_feature_manifest_sha256": sha256_file(features_path),
        "embedding_shape": list(embeddings.shape),
        "embedding_dtype": str(embeddings.dtype),
    }


def extract(images_csv: Path, out_dir: Path, batch_size: int, device_name: str) -> dict[str, Any]:
    images_csv = images_csv.resolve()
    out_dir = out_dir.resolve()
    if not images_csv.is_file() or not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Missing input manifest or checkpoint: {images_csv}, {CHECKPOINT}")
    rows = read_rows(images_csv)
    paths = [row["path"] for row in rows]
    if len(paths) != len(set(paths)):
        raise ValueError("Image manifest contains duplicate paths")
    if not rows:
        raise ValueError("Image manifest is empty")

    embeddings_path = out_dir / "magface_embeddings.npy"
    features_path = out_dir / "magface_image_features.csv"
    manifest_path = out_dir / "extract_manifest.json"
    if out_dir.exists() and any(out_dir.iterdir()):
        existing = {path.name for path in out_dir.iterdir()}
        if existing == {embeddings_path.name, features_path.name}:
            saved_embeddings = np.load(embeddings_path, allow_pickle=False)
            saved_rows = read_rows(features_path)
            if saved_embeddings.shape != (len(rows), 512) or len(saved_rows) != len(rows):
                raise RuntimeError("Existing partial output does not match the source image manifest")
            for i, (source, saved) in enumerate(zip(rows, saved_rows)):
                if (saved["identity"] != source["identity"] or saved["path"] != source["path"]
                        or saved["sha256"] != source["sha256"] or int(saved["embedding_index"]) != i):
                    raise RuntimeError(f"Existing partial output differs from source row {i}")
            archive_cache: dict[Path, zipfile.ZipFile] = {}
            try:
                for source in rows:
                    load_image(source, archive_cache)
            finally:
                for archive in archive_cache.values():
                    archive.close()
            if not np.isfinite(saved_embeddings).all():
                raise RuntimeError("Existing partial embedding array contains non-finite values")
            device = torch.device(device_name)
            manifest = make_manifest(images_csv, out_dir, saved_rows, saved_embeddings,
                                     batch_size, device)
            manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                     encoding="utf-8")
            return manifest
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {out_dir}")

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this runtime")
    device = torch.device(device_name)
    Args = namedtuple("Args", ["arch", "resume", "embedding_size", "cpu_mode"])
    model_args = Args("iresnet50", str(CHECKPOINT), 512, device.type == "cpu")
    model = builder_inf(model_args).to(device).eval()

    all_embeddings: list[np.ndarray] = []
    image_rows: list[dict[str, Any]] = []
    archive_cache: dict[Path, zipfile.ZipFile] = {}
    try:
        with torch.inference_mode():
            for start in range(0, len(rows), batch_size):
                batch_rows = rows[start:start + batch_size]
                batch = np.stack([load_image(row, archive_cache) for row in batch_rows])
                output = model(torch.from_numpy(batch).to(device))
                if output.ndim != 2 or output.shape != (len(batch_rows), 512):
                    raise RuntimeError(f"Unexpected MagFace embedding shape: {tuple(output.shape)}")
                embeddings = output.detach().to(device="cpu", dtype=torch.float32).numpy()
                if not np.isfinite(embeddings).all():
                    raise RuntimeError(f"Non-finite MagFace embedding in rows {start}:{start + len(batch_rows)}")
                all_embeddings.append(embeddings)
                for offset, (row, embedding) in enumerate(zip(batch_rows, embeddings)):
                    image_rows.append({
                        "identity": row["identity"],
                        "path": row["path"],
                        "sha256": row["sha256"],
                        "embedding_index": start + offset,
                        "embedding_l2_norm": float(np.linalg.norm(embedding)),
                    })
                print(f"Extracted {min(start + len(batch_rows), len(rows))}/{len(rows)} images", flush=True)
    finally:
        for archive in archive_cache.values():
            archive.close()

    embeddings = np.concatenate(all_embeddings, axis=0).astype(np.float32, copy=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_path, embeddings, allow_pickle=False)
    write_csv(
        features_path,
        ["identity", "path", "sha256", "embedding_index", "embedding_l2_norm"],
        image_rows,
    )

    manifest = make_manifest(images_csv, out_dir, image_rows, embeddings, batch_size, device)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-csv", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    print(json.dumps(extract(args.images_csv, args.out_dir, args.batch_size, args.device), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
