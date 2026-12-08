#!/usr/bin/env python3
"""
Export trained checkpoint and dataset hashes into:
  - public/weights/baseline_mlp.json (float32 base64 layers)
  - public/manifest.json (full model card metadata, measured metrics, and state slots)
"""

import datetime
import hashlib
import json
import os


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ckpt_path = os.path.join(root, "train", "checkpoint_baseline.json")
    hashes_path = os.path.join(root, "data", "hashes.json")

    with open(ckpt_path, "r", encoding="utf-8") as f:
        ckpt = json.load(f)
    with open(hashes_path, "r", encoding="utf-8") as f:
        data_hashes = json.load(f)

    weights_dir = os.path.join(root, "public", "weights")
    os.makedirs(weights_dir, exist_ok=True)

    weights_payload = {
        "format": "float32-base64-v1",
        "stateId": "baseline",
        "architecture": ckpt["architecture"],
        "layers": ckpt["weightsBase64Float32"],
    }
    weights_bytes = json.dumps(weights_payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    weights_path = os.path.join(weights_dir, "baseline_mlp.json")
    with open(weights_path, "wb") as f:
        f.write(weights_bytes)
    weights_sha256 = hashlib.sha256(weights_bytes).hexdigest()

    tr = ckpt["training"]
    manifest = {
        "schemaVersion": "1.0",
        "generatedAt": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "title": "MNIST Reference Digit Classifier (Stage 1)",
        "organization": "Unseen Engine / ATDIGIT",
        "dataset": {
            "name": data_hashes["dataset"],
            "citation": data_hashes["citation"],
            "canonicalUrl": data_hashes["canonical_url"],
            "mirrorUrl": data_hashes["mirror_url"],
            "inputDimensions": [28, 28],
            "numClasses": 10,
            "trainSplit": tr["trainCount"],
            "valSplit": tr["valCount"],
            "testSplit": tr["testCount"],
            "files": data_hashes["files"],
        },
        "model": {
            "id": "mlp-784-64-10",
            "architecture": ckpt["architecture"],
            "seed": ckpt["seed"],
            "trainingRecipe": {
                "optimizer": tr["optimizer"],
                "learningRate": tr["learningRate"],
                "batchSize": tr["batchSize"],
                "weightDecay": tr["weightDecay"],
                "maxEpochs": tr["maxEpochs"],
                "earlyStoppingPatience": tr["patience"],
                "bestEpoch": tr["bestEpoch"],
                "epochsExecuted": tr["epochsExecuted"],
                "augmentation": tr["augmentation"],
                "normalization": "[0, 1]",
            },
            "history": tr["history"],
            "scripts": {
                "download": "data/download_mnist.py",
                "train": "train/train_reference.ts",
                "trainPythonRef": "train/train_reference.py",
                "export": "export/export_manifest.py",
                "parityTest": "tests/parity_test.py",
            },
        },
        "states": [
            {
                "id": "baseline",
                "slotOrder": 0,
                "available": True,
                "labels": {
                    "en": "Baseline",
                    "ru": "Исходная",
                    "uk": "Вихідна",
                },
                "method": {
                    "en": "Standard Adam training (no augmentation)",
                    "ru": "Стандартное обучение Adam (без аугментации)",
                    "uk": "Стандартне навчання Adam (без аугментації)",
                },
                "weightsFile": "/weights/baseline_mlp.json",
                "weightsSizeBytes": len(weights_bytes),
                "weightsSha256": weights_sha256,
                "changedWeightsCount": 0,
                "diff": None,
                "cost": {
                    "wallTimeSeconds": tr["wallTimeSeconds"],
                    "hardware": tr["hardware"],
                    "runtime": tr["runtime"],
                    "trainFlopsEstimate": tr["trainFlopsEstimate"],
                    "inferenceFlopsPerSample": tr["inferenceFlopsPerSample"],
                    "peakMemoryBytes": tr["peakMemoryBytes"],
                },
                "metrics": {
                    "mnist_val": ckpt["metrics"]["mnist_val"],
                    "mnist_test": ckpt["metrics"]["mnist_test"],
                    "repair_R": None,
                    "blind_B": None,
                    "fonts_F": None,
                },
            },
            {
                "id": "patch",
                "slotOrder": 1,
                "available": False,
                "labels": {
                    "en": "Patch",
                    "ru": "Патч",
                    "uk": "Патч",
                },
                "method": None,
                "weightsFile": None,
                "weightsSizeBytes": None,
                "weightsSha256": None,
                "changedWeightsCount": None,
                "diff": None,
                "cost": None,
                "metrics": None,
            },
            {
                "id": "cwsr",
                "slotOrder": 2,
                "available": False,
                "labels": {
                    "en": "CWSR Method",
                    "ru": "Метод CWSR",
                    "uk": "Метод CWSR",
                },
                "method": None,
                "weightsFile": None,
                "weightsSizeBytes": None,
                "weightsSha256": None,
                "changedWeightsCount": None,
                "diff": None,
                "cost": None,
                "metrics": None,
            },
            {
                "id": "finetune",
                "slotOrder": 3,
                "available": False,
                "labels": {
                    "en": "Fine-tuning",
                    "ru": "Дообучение",
                    "uk": "Донавчання",
                },
                "method": None,
                "weightsFile": None,
                "weightsSizeBytes": None,
                "weightsSha256": None,
                "changedWeightsCount": None,
                "diff": None,
                "cost": None,
                "metrics": None,
            },
        ],
    }

    manifest_path = os.path.join(root, "public", "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"Wrote {weights_path} ({len(weights_bytes)} bytes, sha256={weights_sha256[:16]}...)")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
