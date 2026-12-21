"""Browser adapter for the exported notebook functions."""
import base64
import json

import cv2
import joblib
import numpy as np
import pandas as pd

import image_pipeline as pipeline

BUNDLE = joblib.load("/models.joblib")


def read_slice(data):
    raw = np.frombuffer(data, dtype=np.uint8)
    gray = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH)
    if gray is None:
        raise ValueError("Choose a readable JPEG, PNG, or WebP image.")
    if min(gray.shape) < 2 or max(gray.shape) > 4096 or np.ptp(gray) == 0:
        raise ValueError("Use a nonblank slice between 2 and 4096 pixels on each side.")
    if gray.dtype != np.uint8:
        gray = np.clip(np.rint(gray.astype(np.float32) * (255 / max(1, float(gray.max())))),
                       0, 255).astype(np.uint8)
    return gray


def apply_perturbation(gray, kind):
    if kind == "none":
        return gray
    if kind == "noise":
        rng = np.random.default_rng(42)
        return np.clip(gray.astype(np.float32) + rng.normal(0, 12, gray.shape), 0, 255).astype(np.uint8)
    if kind == "dim":
        return np.clip(gray.astype(np.float32) * 0.7, 0, 255).astype(np.uint8)
    if kind == "bright":
        return np.clip(gray.astype(np.float32) * 1.3, 0, 255).astype(np.uint8)
    if kind == "blur":
        return cv2.GaussianBlur(gray, (5, 5), 0)
    if kind in {"rot_m10", "rot_p10"}:
        h, w = gray.shape
        deg = -10 if kind == "rot_m10" else 10
        matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), deg, 1.0)
        return cv2.warpAffine(gray, matrix, (w, h))
    raise ValueError("Choose a supported perturbation.")


def nonzero_histogram(image, bins=32):
    vals = image[image > 0]
    if vals.size == 0:
        return [0.0] * bins
    counts, _ = np.histogram(vals, bins=bins, range=(0, 256))
    peak = max(1, int(counts.max()))
    return [round(float(c) / peak, 4) for c in counts]


def png(image):
    if image.dtype == bool:
        image = image.astype(np.uint8) * 255
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Could not render this stage.")
    return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")


def score_models(row):
    results = {}
    for family, models in BUNDLE["models"].items():
        gate, subtype, direct = (models[role] for role in ("gate", "subtype", "direct"))
        p_tumor = float(gate.predict_proba(row)[0, list(gate.classes_).index(True)])
        direct_probabilities = direct.predict_proba(row)[0]
        direct_index = int(np.argmax(direct_probabilities))
        if p_tumor >= 0.5:
            probabilities = subtype.predict_proba(row)[0]
            index = int(np.argmax(probabilities))
            label = str(subtype.classes_[index])
            route_score = p_tumor * float(probabilities[index])
        else:
            label, route_score = "notumor", 1 - p_tumor
        results[family] = {
            "cascade": {"label": label, "score": route_score, "gate": p_tumor},
            "direct": {"label": str(direct.classes_[direct_index]),
                       "score": float(direct_probabilities[direct_index]), "gate": None},
        }
    return results


def analyze(data, normalizer, tumor_percentile=95.0, erosion_frac=0.08, perturbation="none"):
    if normalizer not in {"stretch", "hist_eq", "clahe"}:
        raise ValueError("Choose a supported normalization method.")
    gray = apply_perturbation(read_slice(data), perturbation)
    orig_norm = pipeline.NORM_METHOD
    orig_pct = pipeline.TUMOR_PERCENTILE
    orig_ero = pipeline.EROSION_FRAC
    try:
        pipeline.NORM_METHOD = normalizer
        pipeline.TUMOR_PERCENTILE = float(np.clip(tumor_percentile, 85.0, 99.5))
        pipeline.EROSION_FRAC = float(np.clip(erosion_frac, 0.03, 0.16))
        steps = pipeline.process_image(gray)
        features = pipeline.extract_features(steps)
    finally:
        pipeline.NORM_METHOD = orig_norm
        pipeline.TUMOR_PERCENTILE = orig_pct
        pipeline.EROSION_FRAC = orig_ero

    row = pd.DataFrame([features], columns=BUNDLE["features"])
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    mask = pipeline.to_original(steps["candidate"], steps)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 215, 116), max(1, min(gray.shape) // 170))
    frames = {key: png(steps[key]) for key in
              ("original", "cropped", "denoised", "normalized", "head", "brain", "candidate")}
    frames["overlay"] = png(overlay)
    histograms = {
        "before": nonzero_histogram(steps["denoised"]),
        "after": nonzero_histogram(steps["normalized"]),
    }
    return json.dumps({
        "frames": frames,
        "histograms": histograms,
        "results": score_models(row),
        "location": steps["location"],
        "features": {key: float(value) for key, value in features.items()},
        "width": gray.shape[1],
        "height": gray.shape[0],
    })
