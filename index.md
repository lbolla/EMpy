---
layout: default
title: Home
description: EMpy (ElectroMagnetic Python) — open-source Python suite for transfer matrix methods, RCWA gratings, waveguide mode solvers, optical ring resonators, liquid crystals, and 3D vector diffraction.
---

[![CI](https://github.com/lbolla/EMpy/actions/workflows/python-app.yml/badge.svg)](https://github.com/lbolla/EMpy/actions/workflows/python-app.yml)
[![PyPI](https://badge.fury.io/py/ElectroMagneticPython.svg)](https://pypi.org/project/ElectroMagneticPython/)

**`EMpy` (ElectroMagnetic Python)** is an MIT-licensed Python library for computational electromagnetism, photonics, and integrated optics. It implements frequency-domain and modal solvers in pure Python (`numpy`, `scipy`, `matplotlib`): transfer matrices, RCWA, waveguide mode solvers, S-matrix circuits, optical ring resonators, liquid-crystal electro-optics, and 3D vector diffraction.

*(Not to be confused with the Python templating system [empy](http://www.alcyone.com/software/empy/). See [CHANGELOG.md](https://github.com/lbolla/EMpy/blob/master/CHANGELOG.md) for what changed in 3.0.)*

## Installation

Requires Python `>= 3.10`:

```bash
pip install ElectroMagneticPython
```

For local development (with [uv](https://docs.astral.sh/uv/)):

```bash
git clone https://github.com/lbolla/EMpy.git
cd EMpy
make develop
make test
```

## Quickstart

Reflectance of an 8-pair TiO₂ / SiO₂ Distributed Bragg Reflector on `BK7` glass around `1.55 µm`:

```python
import numpy as np
import EMpy

wls = np.linspace(0.95e-6, 2.15e-6, 401)
wl0 = 1.55e-6

tio2 = EMpy.materials.IsotropicMaterial(
    "TiO2", n0=EMpy.materials.RefractiveIndex(n0_const=2.45)
)
sio2 = EMpy.materials.SiO2
d_h = wl0 / (4.0 * 2.45)
d_l = wl0 / (4.0 * float(np.real(sio2.n(wl0).item())))

layers = [EMpy.utils.Layer(EMpy.materials.Air, np.inf)]
for _ in range(8):
    layers += [EMpy.utils.Layer(tio2, d_h), EMpy.utils.Layer(sio2, d_l)]
layers.append(EMpy.utils.Layer(EMpy.materials.BK7, np.inf))

sol = EMpy.transfer_matrix.IsotropicTransferMatrix(
    EMpy.utils.Multilayer(layers), theta_inc_x=0.0
).solve(wls)
```

## Modules

| Module | What it solves | Links |
| :--- | :--- | :--- |
| `EMpy.transfer_matrix` | 2×2 isotropic (`IsotropicTransferMatrix`) and 4×4 Yeh–Berreman anisotropic (`AnisotropicTransferMatrix`) multilayers | [Guide]({{ '/transfer-matrix-multilayers/' | relative_url }}) · [Theory]({{ '/methodology/#transfer-matrix' | relative_url }}) |
| `EMpy.RCWA` | Planar, conical, and 3D birefringent gratings (`IsotropicRCWA`, `AnisotropicRCWA`) with ETM stabilization | [Guide]({{ '/rcwa-gratings/' | relative_url }}) · [Theory]({{ '/methodology/#rcwa' | relative_url }}) |
| `EMpy.modesolvers.FD` & `FMM` | Semivectorial (`SVFDModeSolver`), 5-component anisotropic/gyrotropic (`VFDModeSolver`) with `stretchmesh` PMLs, and `FMM1d`/`FMM2d` | [Guide]({{ '/waveguide-mode-solvers/' | relative_url }}) · [Theory]({{ '/methodology/#modesolvers' | relative_url }}) |
| `EMpy.modesolvers.geometries` | Mode-matched waveguide junctions (`SimpleJoint`: `"passive"` and `"reciprocal"`) and Redheffer S-matrix cascades (`SWG`, `GenericDevice`) | [Guide]({{ '/waveguide-s-matrix-circuits/' | relative_url }}) · [Theory]({{ '/methodology/#modesolvers' | relative_url }}) |
| `EMpy.devices` | Optical ring resonators (`APRR`, `SRR`, `NRR`), tunable multi-coupler rings (`T_TCRR`, `T_CRTCRR`, `T_CTCRR`), thermo-optic `MZ`, and `Etalon` | [Guide]({{ '/ring-resonators-photonic-circuits/' | relative_url }}) · [Theory]({{ '/methodology/#devices-materials' | relative_url }}) |
| `EMpy.materials` & `utils` | Sellmeier/polynomial/thermo-optic materials and `LiquidCrystalCell` (1D Oseen–Frank + Laplace BVP via `solve_bvp`) | [Guide]({{ '/liquid-crystal-optics/' | relative_url }}) · [Theory]({{ '/methodology/#devices-materials' | relative_url }}) |
| `EMpy.scattering` | 3D vector Huygens–Kottler–Stratton–Chu surface-current diffraction (`currentsScatteringKottler`) | [Guide]({{ '/vector-diffraction-scattering/' | relative_url }}) · [Theory]({{ '/methodology/#devices-materials' | relative_url }}) |

Browse all [22 example scripts]({{ '/examples/' | relative_url }}) or launch the interactive Google Colab notebooks linked from each guide.

## Commercial Support & Sponsorship

`EMpy` is MIT-licensed. Commercial consulting, custom solver integration, and support retainers are available from the author ([code@lbolla.info](mailto:code@lbolla.info)), or you can sponsor maintenance on [GitHub Sponsors](https://github.com/sponsors/lbolla).

## Citation

```text
Bolla, L. (2017). EMpy - ElectroMagnetic Python [Computer software]. https://github.com/lbolla/EMpy/
```

## Contact

- **Author:** Lorenzo Bolla ([lbolla.info](https://lbolla.info) · [@lbolla](https://github.com/lbolla) · [code@lbolla.info](mailto:code@lbolla.info))
- **Source & Issues:** [github.com/lbolla/EMpy](https://github.com/lbolla/EMpy)
- **PyPI:** [pypi.org/project/ElectroMagneticPython](https://pypi.org/project/ElectroMagneticPython/)
