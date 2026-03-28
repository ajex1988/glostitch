from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .io_utils import ensure_uint8_gray
from .types import MatchResult


@dataclass
class _DetectorBundle:
    detector: object
    norm_type: int
    is_binary: bool


def _make_detector(name: str) -> _DetectorBundle:
    name = name.lower()
    if name == "sift":
        if hasattr(cv2, "SIFT_create"):
            return _DetectorBundle(cv2.SIFT_create(nfeatures=4000), cv2.NORM_L2, False)
        name = "orb"
    if name == "orb":
        return _DetectorBundle(cv2.ORB_create(nfeatures=4000), cv2.NORM_HAMMING, True)
    raise ValueError(f"Unsupported detector: {name}")


def detect_and_match(
    image1: np.ndarray,
    image2: np.ndarray,
    detector_name: str = "sift",
    ratio_test: float = 0.75,
) -> MatchResult:
    """Detect and match local features.

    A SIFT detector is preferred when available; ORB is used as a fallback.
    """
    gray1 = ensure_uint8_gray(image1)
    gray2 = ensure_uint8_gray(image2)

    detector_bundle = _make_detector(detector_name)
    kp1, desc1 = detector_bundle.detector.detectAndCompute(gray1, None)
    kp2, desc2 = detector_bundle.detector.detectAndCompute(gray2, None)

    if desc1 is None or desc2 is None or len(kp1) < 4 or len(kp2) < 4:
        if detector_name.lower() != "orb":
            return detect_and_match(image1, image2, detector_name="orb", ratio_test=ratio_test)
        raise RuntimeError("Feature detection failed on one or both images.")

    matcher = cv2.BFMatcher(detector_bundle.norm_type, crossCheck=False)
    knn_matches = matcher.knnMatch(desc1, desc2, k=2)

    good_matches = []
    for pair in knn_matches:
        if len(pair) != 2:
            continue
        m, n = pair
        if m.distance < ratio_test * n.distance:
            good_matches.append(m)

    if len(good_matches) < 4 and detector_name.lower() != "orb":
        return detect_and_match(image1, image2, detector_name="orb", ratio_test=ratio_test)

    good_matches = sorted(good_matches, key=lambda m: m.distance)
    points1 = np.float32([kp1[m.queryIdx].pt for m in good_matches])
    points2 = np.float32([kp2[m.trainIdx].pt for m in good_matches])

    return MatchResult(
        points1=points1,
        points2=points2,
        method=detector_name.lower(),
        raw_match_count=len(good_matches),
        inlier_mask=None,
    )
