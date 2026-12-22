import cv2
import numpy as np



def affine_transform(img: np.ndarray,
                     angle: float = 20.0,
                     scale: float = 1.0,
                     tx: float = 0.0,
                     ty: float = 0.0) -> np.ndarray:
    """
    Rotate + scale + translate via an affine matrix.

    Parameters
    ----------
    angle : float  Rotation in degrees (counter-clockwise).
    scale : float  Uniform scale factor.
    tx, ty : float Translation in pixels.
    """
    h, w = img.shape[:2]
    cx, cy = w / 2, h / 2
    M = cv2.getRotationMatrix2D((cx, cy), angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    return cv2.warpAffine(img.copy(), M, (w, h))

def horizontal_flip(img: np.ndarray) -> np.ndarray:
    """Mirror image left-right."""
    return cv2.flip(img.copy(), 1)

def perspective_warp(img: np.ndarray, strength: float = 0.2) -> np.ndarray:
    """
    Apply a random-ish perspective warp.

    Parameters
    ----------
    strength : float
        Fraction of image dimension shifted per corner (0 = no warp, ~0.2 = heavy).
    """
    h, w = img.shape[:2]
    d = strength
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([
        [w * d,       h * d      ],
        [w * (1 - d), h * d * 0.5],
        [w * (1 - d * 0.5), h * (1 - d)],
        [w * d * 0.5, h * (1 - d * 0.5)],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img.copy(), M, (w, h))

def apply_transforms(img:np.ndarray,transforms:list):
    for tfm in transforms:
        img = tfm(img)
    return img
