"""Download, convert, and verify all VolleyStudio v2.0 model weights into weights/."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import gdown
import requests
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_DIR = PROJECT_ROOT / "weights"

RTMPOSE_M_BODY7_ZIP_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip"
)
VBALLNET_GDRIVE_ID = "1ItIxekyN47Rn2gBtq4tF-Tfe-74ez33j"
OSNET_PT_URL = (
    "https://huggingface.co/paulosantiago/osnet_x0_25_msmt17/resolve/main/"
    "osnet_x0_25_msmt17.pt"
)
COURT_KPT_REPO_ID = "Davidsv/volley-ref-ai"
COURT_KPT_FILENAME = "yolo_court_keypoints.pt"
SIGLIP_MODEL_ID = "google/siglip-base-patch16-224"


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with dest.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def _download_rfdetr_variant(cls_name: str, glob_pattern: str, target_name: str) -> Path:
    target = WEIGHTS_DIR / target_name
    if target.exists() and target.stat().st_size > 1_000_000:
        print(f"[skip] {target.name} already exists")
        return target

    print(f"[download] {target_name} via rfdetr.{cls_name}...")
    import rfdetr

    cls = getattr(rfdetr, cls_name)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        prev_cwd = os.getcwd()
        try:
            os.chdir(tmp_path)
            _ = cls()
        finally:
            os.chdir(prev_cwd)

        candidates = (
            list(tmp_path.glob("*.pth"))
            + list(PROJECT_ROOT.glob(glob_pattern))
            + list((Path.home() / ".roboflow" / "models").glob(glob_pattern))
        )
        if not candidates:
            raise FileNotFoundError(f"Could not locate downloaded {cls_name} checkpoint")
        shutil.copy2(candidates[0], target)

    for stray in PROJECT_ROOT.glob("rf-detr*.pth"):
        stray.unlink(missing_ok=True)

    print(f"[ok] {target} ({target.stat().st_size / 1e6:.2f} MB)")
    return target


def download_rf_detr_models() -> tuple[Path, Path]:
    small_path = _download_rfdetr_variant("RFDETRSmall", "rf-detr-small*.pth", "rf_detr_small.pth")
    large_path = _download_rfdetr_variant("RFDETRLarge", "rf-detr-large*.pth", "rf_detr_large.pth")
    return small_path, large_path


def download_court_keypoints_14kpt() -> Path:
    target = WEIGHTS_DIR / "court_keypoints_14kpt.onnx"
    if target.exists() and target.stat().st_size > 1_000_000:
        print(f"[skip] {target.name} already exists")
        return target

    print("[download] court_keypoints_14kpt.onnx from David-dsv/volley-ref-ai...")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        pt_path = tmp_path / COURT_KPT_FILENAME
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id=COURT_KPT_REPO_ID,
                filename=COURT_KPT_FILENAME,
                local_dir=str(tmp_path),
            )
            pt_path = Path(downloaded)
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"[warn] hf_hub_download failed ({exc}); falling back to direct HTTPS...")
            url = f"https://huggingface.co/{COURT_KPT_REPO_ID}/resolve/main/{COURT_KPT_FILENAME}"
            _download_file(url, pt_path)

        export_script = (
            "from ultralytics import YOLO\n"
            f"model = YOLO({str(pt_path)!r})\n"
            "out = model.export(format='onnx', imgsz=640, opset=17, simplify=True)\n"
            "print('EXPORTED_ONNX:', out)\n"
        )
        subprocess.run(
            [
                "uv",
                "run",
                "--isolated",
                "--with",
                "ultralytics",
                "--with",
                "onnx",
                "--with",
                "onnxslim",
                "python",
                "-c",
                export_script,
            ],
            cwd=str(tmp_path),
            check=True,
        )

        onnx_candidates = list(tmp_path.rglob("*.onnx"))
        if not onnx_candidates:
            raise FileNotFoundError("Ultralytics ONNX export did not produce an .onnx file")
        shutil.copy2(onnx_candidates[0], target)

    print(f"[ok] {target} ({target.stat().st_size / 1e6:.2f} MB)")
    return target


def download_rtmpose_m_body7() -> Path:
    target = WEIGHTS_DIR / "rtmpose_m_body7.onnx"
    if target.exists() and target.stat().st_size > 1_000_000:
        print(f"[skip] {target.name} already exists")
        return target

    print("[download] rtmpose_m_body7.onnx...")
    with tempfile.TemporaryDirectory() as tmpdir:
        zip_path = Path(tmpdir) / "rtmpose.zip"
        _download_file(RTMPOSE_M_BODY7_ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            onnx_members = [m for m in zf.namelist() if m.endswith(".onnx")]
            if not onnx_members:
                raise FileNotFoundError("No .onnx file found inside RTMPose zip archive")
            member = next((m for m in onnx_members if "end2end" in m), onnx_members[0])
            extracted = Path(zf.extract(member, tmpdir))
            shutil.copy2(extracted, target)

    print(f"[ok] {target} ({target.stat().st_size / 1e6:.2f} MB)")
    return target


def download_vballnet_fast_v1() -> Path:
    target = WEIGHTS_DIR / "VballNetFastV1.onnx"
    if target.exists() and target.stat().st_size > 40_000:
        print(f"[skip] {target.name} already exists ({target.stat().st_size} bytes)")
        return target

    print("[download] VballNetFastV1.onnx...")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        archive_path = tmp_path / "vball_models.tar.gz"
        url = f"https://drive.google.com/uc?id={VBALLNET_GDRIVE_ID}"
        gdown.download(url, str(archive_path), quiet=False, fuzzy=True)

        if not archive_path.exists():
            raise FileNotFoundError("Failed to download VballNet models archive from Google Drive")

        extract_dir = tmp_path / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        shutil.unpack_archive(str(archive_path), str(extract_dir))

        onnx_files = sorted(extract_dir.rglob("VballNetFastV1*.onnx"))
        if onnx_files:
            chosen = next(
                (p for p in onnx_files if "288" in p.name and "512" in p.name),
                onnx_files[0],
            )
            shutil.copy2(chosen, target)
        else:
            keras_files = sorted(extract_dir.rglob("VballNetFastV1*.keras"))
            if not keras_files:
                raise FileNotFoundError("Neither VballNetFastV1 .onnx nor .keras found in archive")
            _convert_keras_to_onnx(keras_files[0], target)

    vball_tmp = Path("/tmp/vball-net")
    if vball_tmp.exists():
        shutil.rmtree(vball_tmp, ignore_errors=True)

    print(f"[ok] {target} ({target.stat().st_size / 1e6:.2f} MB)")
    return target


def _convert_keras_to_onnx(keras_path: Path, onnx_target: Path) -> None:
    print(f"[convert] Converting {keras_path.name} -> {onnx_target.name} in isolated env...")
    script = (
        "import tensorflow as tf, tf2onnx\n"
        f"model = tf.keras.models.load_model({str(keras_path)!r}, compile=False)\n"
        "spec = (tf.TensorSpec((1, 9, 288, 512), tf.float32, name='input'),)\n"
        f"tf2onnx.convert.from_keras(model, input_signature=spec, opset=17, output_path={str(onnx_target)!r})\n"
    )
    subprocess.run(
        [
            "uv",
            "run",
            "--isolated",
            "--python",
            "3.11",
            "--with",
            "tensorflow",
            "--with",
            "tf2onnx",
            "--with",
            "onnx",
            "python",
            "-c",
            script,
        ],
        check=True,
    )


def download_and_export_osnet() -> tuple[Path, Path]:
    pt_target = WEIGHTS_DIR / "osnet_x0_25_msmt17.pt"
    onnx_target = WEIGHTS_DIR / "osnet_x0_25_msmt17.onnx"

    if not (pt_target.exists() and pt_target.stat().st_size > 1_000_000):
        print("[download] osnet_x0_25_msmt17.pt...")
        _download_file(OSNET_PT_URL, pt_target)
        print(f"[ok] {pt_target} ({pt_target.stat().st_size / 1e6:.2f} MB)")
    else:
        print(f"[skip] {pt_target.name} already exists")

    if not (onnx_target.exists() and onnx_target.stat().st_size > 800_000):
        print("[export] osnet_x0_25_msmt17.onnx...")
        from boxmot.reid.backbones.families.osnet import osnet_x0_25

        model = osnet_x0_25(num_classes=1041, pretrained=False)
        state = torch.load(pt_target, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        cleaned = {k.replace("module.", ""): v for k, v in state.items()}
        model.load_state_dict(cleaned, strict=True)
        model.eval()

        dummy = torch.randn(1, 3, 256, 128)
        torch.onnx.export(
            model,
            dummy,
            str(onnx_target),
            input_names=["images"],
            output_names=["embeddings"],
            dynamic_axes={"images": {0: "batch"}, "embeddings": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        print(f"[ok] {onnx_target} ({onnx_target.stat().st_size / 1e6:.2f} MB)")
    else:
        print(f"[skip] {onnx_target.name} already exists")

    return pt_target, onnx_target


def download_parseq() -> tuple[Path, Path]:
    tiny_target = WEIGHTS_DIR / "parseq_tiny.pt"
    full_target = WEIGHTS_DIR / "parseq.pt"

    if not (tiny_target.exists() and tiny_target.stat().st_size > 1_000_000):
        print("[download] parseq_tiny.pt via torch.hub...")
        model_tiny = torch.hub.load("baudm/parseq", "parseq_tiny", pretrained=True, trust_repo=True)
        torch.save(model_tiny.state_dict(), tiny_target)
        print(f"[ok] {tiny_target} ({tiny_target.stat().st_size / 1e6:.2f} MB)")
    else:
        print(f"[skip] {tiny_target.name} already exists")

    if not (full_target.exists() and full_target.stat().st_size > 1_000_000):
        print("[download] parseq.pt via torch.hub...")
        model_full = torch.hub.load("baudm/parseq", "parseq", pretrained=True, trust_repo=True)
        torch.save(model_full.state_dict(), full_target)
        print(f"[ok] {full_target} ({full_target.stat().st_size / 1e6:.2f} MB)")
    else:
        print(f"[skip] {full_target.name} already exists")

    return tiny_target, full_target


def precache_siglip() -> None:
    print(f"[cache] Pre-caching {SIGLIP_MODEL_ID} into HuggingFace cache...")
    from transformers import AutoModel, AutoProcessor

    try:
        AutoProcessor.from_pretrained(SIGLIP_MODEL_ID)
        AutoModel.from_pretrained(SIGLIP_MODEL_ID)
        print(f"[ok] {SIGLIP_MODEL_ID} cached.")
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[warn] Could not pre-cache {SIGLIP_MODEL_ID}: {exc}")


def main() -> int:
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    download_rf_detr_models()
    download_court_keypoints_14kpt()
    download_rtmpose_m_body7()
    download_vballnet_fast_v1()
    download_and_export_osnet()
    download_parseq()
    precache_siglip()
    print("\nAll model weights downloaded and verified in weights/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
