#
import numpy as np
from PIL import Image
from torch.distributions import Beta

_HED_NORMALIZATION_MATRIX = np.array(
    [
        [0.65, 0.70, 0.29],  # Hematoxylin
        [0.07, 0.99, 0.11],  # Eosin
        [0.27, 0.57, 0.78],  # DAB
    ],
    dtype=np.float32,
)
_HED_NORMALIZATION_MATRIX /= np.linalg.norm(_HED_NORMALIZATION_MATRIX, axis=1, keepdims=True)
RGB_FROM_HED = _HED_NORMALIZATION_MATRIX  # (3, 3)
HED_FROM_RGB = np.linalg.inv(RGB_FROM_HED).astype(np.float32)  # (3, 3)
EPS = 1e-6


class HEDJitter:
    # given
    # image patch P (N X 3) RGB pixels
    # normalized Optical Density (OD) matrix M (3x3)
    # RGB -> HED ; P -> S
    def __init__(
        self,
        sigma: float = 0.05,
        p: float = 0.5,
    ):
        self.sigma = sigma
        self.p = p

    def __call__(self, img: Image.Image, *args, **kwds):
        if np.random.rand() > self.p:
            return img

        # convert to HED space
        rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        rgb = np.clip(rgb, EPS, 1.0)
        od = -np.log(rgb)
        hed = od.reshape(-1, 3) @ HED_FROM_RGB

        # make perturbations
        alpha = 1 + np.random.uniform(-self.sigma, self.sigma, (1, 2))
        beta = np.rando.uniform(-self.sigma, self.sigma, (1, 2))
        hed[:, :2] = hed[:, :2] * alpha + beta

        # convert back to RGB
        od_ = hed @ HED_FROM_RGB
        img_ = np.exp(-od_).reshape(rgb.shape)
        rgb_ = np.clip(img_, 0.0, 1.0)

        return Image.fromarray((rgb_ * 255.0).astype(np.uint8))
