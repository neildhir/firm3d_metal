"""The paper's figures as readers with colour-vision deficiencies see them.

Dichromacies are simulated with the severity-1.0 matrices of Machado,
Oliveira & Fernandes (2009), "A physiologically-based model for simulation
of color vision deficiency", IEEE TVCG 15(6), 1291-1298, from the authors'
table (https://www.inf.ufrgs.br/~oliveira/pubs_files/CVD_Simulation/
CVD_Simulation.html), applied to linear RGB. Achromatopsia (no colour vision)
keeps only the relative luminance.

Usage, from benchmarks/
-----------------------
python -m paper_figures.vision OUT figure.png [figure.png ...]

writes OUT/<figure>_vision.png, each a sheet of the figure as seen normally
and under each deficiency, and prints how far apart (CIE76 Delta E) the
palette's colours stay under each. Rasterise a PDF first, e.g.
pdftoppm -png -r 150 figure.pdf figure.
"""

import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from paper_figures import style

MACHADO = {  # severity 1.0, linear RGB
    "protanopia": np.array(
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ]
    ),
    "deuteranopia": np.array(
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ]
    ),
    "tritanopia": np.array(
        [
            [1.255528, -0.076749, -0.178779],
            [-0.078411, 0.930809, 0.147602],
            [0.004733, 0.691367, 0.303900],
        ]
    ),
}
LUMINANCE = np.array([0.2126, 0.7152, 0.0722])  # of linear sRGB (Rec. 709)
DEFICIENCIES = (*MACHADO, "achromatopsia")
D65_WHITE = np.array([0.95047, 1.0, 1.08883])  # sRGB's white point, XYZ
SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)


def simulate(rgb: np.ndarray, deficiency: str) -> np.ndarray:
    """sRGB colours as a reader with the deficiency sees them.

    Parameters
    ----------
    rgb : np.ndarray
        (..., 3) sRGB values in [0, 1].
    deficiency : str
        One of DEFICIENCIES.

    Returns
    -------
    np.ndarray
        (..., 3) sRGB values in [0, 1].

    Raises
    ------
    ValueError
        If the deficiency is not one of DEFICIENCIES.
    """
    linear = to_linear(rgb)
    if deficiency == "achromatopsia":
        seen = np.repeat((linear @ LUMINANCE)[..., None], 3, axis=-1)
    elif deficiency in MACHADO:
        seen = linear @ MACHADO[deficiency].T
    else:
        raise ValueError(f"unknown deficiency {deficiency!r}; one of {DEFICIENCIES}")
    return to_srgb(np.clip(seen, 0.0, 1.0))


def to_linear(rgb: np.ndarray) -> np.ndarray:
    """sRGB in [0, 1] to linear RGB."""
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def to_srgb(linear: np.ndarray) -> np.ndarray:
    """Linear RGB in [0, 1] to sRGB."""
    return np.where(
        linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055
    )


def to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB in [0, 1], (..., 3), to CIE L*a*b* (D65)."""
    xyz = (to_linear(rgb) @ SRGB_TO_XYZ.T) / D65_WHITE
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack(
        [
            116 * f[..., 1] - 16,
            500 * (f[..., 0] - f[..., 1]),
            200 * (f[..., 1] - f[..., 2]),
        ],
        axis=-1,
    )


def hex_rgb(colour: str) -> np.ndarray:
    """A hex colour as sRGB in [0, 1]."""
    return np.array([int(colour[i : i + 2], 16) for i in (1, 3, 5)]) / 255


def separations(colours: dict[str, str]) -> dict[str, dict[tuple[str, str], float]]:
    """CIE76 Delta E between each pair of the colours, as seen normally and
    under each deficiency."""
    rgb = {name: hex_rgb(c) for name, c in colours.items()}
    found = {}
    for kind in ("normal", *DEFICIENCIES):
        lab = {
            n: to_lab(c if kind == "normal" else simulate(c, kind))
            for n, c in rgb.items()
        }
        found[kind] = {
            (a, b): float(np.linalg.norm(lab[a] - lab[b]))
            for a, b in combinations(colours, 2)
        }
    return found


def sheet(png: Path, out: Path) -> Path:
    """The figure normally and under each deficiency, one panel each."""
    image = plt.imread(png)[..., :3]
    panels = [("normal vision", image)] + [
        (kind, simulate(image, kind)) for kind in DEFICIENCIES
    ]
    fig, axes = plt.subplots(
        len(panels), 1, figsize=(8, 3.2 * len(panels)), layout="constrained"
    )
    for ax, (title, img) in zip(axes, panels, strict=True):
        ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")
    path = out / f"{png.stem}_vision.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def report(colours: dict[str, str]) -> str:
    """The closest pairs under each deficiency, as text."""
    lines = []
    for kind, pairs in separations(colours).items():
        closest = sorted(pairs.items(), key=lambda kv: kv[1])[:3]
        text = ", ".join(f"{a}/{b} {d:.0f}" for (a, b), d in closest)
        lines.append(f"{kind:14s} closest: {text}")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    used = {k: v for k, v in style.PALETTE.items() if k != "Yellow"}
    print(report(used))
    for name in sys.argv[2:]:
        print(sheet(Path(name), out))
