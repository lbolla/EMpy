---
layout: default
title: Tutorial
description: Concise API tutorial for EMpy core classes—materials, multilayer stacks, gratings, waveguide mode solvers, S-matrix circuits, and photonic devices.
permalink: /tutorial/
---

## Tutorial: Core Classes & Patterns

Every solver in `EMpy` follows the same workflow:

1. Define materials (`EMpy.materials`).
2. Assemble geometry (`Multilayer`, `CrossSection`, or `Coupler` / `SWG`).
3. Instantiate a solver and call `.solve(...)`.
4. Read fields, spectra, or modes from the returned solution object.

---

### 1. Units, Conventions & Loss Helpers

- **Units:** SI meters (`m`), radians (`rad`), Kelvin (`K`). `FMM1d`/`FMM2d` are scale-invariant (consistent length units work).
- **Phase & loss:** $$\exp(+i\omega t - i\mathbf{k}\cdot\mathbf{r})$$, passive complex refractive index $$n = n_r - i\kappa$$ ($$\kappa \ge 0$$).

```python
import EMpy

# Convert between n = n_r - i*kappa and Beer-Lambert power loss
n_lossy = EMpy.utils.loss_dBcm2rix(n_real=3.48, alpha_dBcm1=18.0, wl=1.55e-6)
n_lossy = EMpy.utils.loss_cm2rix(n_real=3.48, alpha_cm1=4.14, wl=1.55e-6)
kappa, alpha_m, alpha_cm, alpha_dBm, alpha_dBcm = EMpy.utils.rix2losses(n_lossy, wl=1.55e-6)
```

---

### 2. Materials (`EMpy.materials`)

`RefractiveIndex` accepts one of `n0_const`, `n0_poly`, `n0_smcoeffs` (Sellmeier), `n0_func(wl)`, or `n0_known` (`{wl: n}` dict).

```python
import numpy as np
import EMpy
from EMpy.constants import eps0

# Constant, functional, and tabulated isotropic materials
mgf2 = EMpy.materials.IsotropicMaterial("MgF2", n0=EMpy.materials.RefractiveIndex(n0_const=1.38))
cauchy = EMpy.materials.IsotropicMaterial(
    "SiN", n0=EMpy.materials.RefractiveIndex(n0_func=lambda wl: 1.887 + 0.01929 / (wl * 1e6) ** 2)
)

# Built-in dispersive / thermo-optic materials
air = EMpy.materials.Air
bk7 = EMpy.materials.BK7
sio2 = EMpy.materials.SiO2
si = EMpy.materials.Si

# Anisotropic permittivity tensor (3x3 in SI F/m)
eps_tensor = EMpy.materials.EpsilonTensor(eps0 * np.diag([2.25, 2.25, 2.89]))
uniaxial = EMpy.materials.AnisotropicMaterial("LC", epsilon_tensor=eps_tensor)

# Liquid crystal material for Oseen-Frank electro-optics
lc = EMpy.materials.get_10400_000_100(50.0)
```

---

### 3. 1D Multilayers & Gratings (`EMpy.utils`)

Stack `Layer(mat, thickness)` and grating objects into a `Multilayer`. Semi-infinite end media use `np.inf`.

```python
pitch, h_g, f0 = 0.88e-6, 0.18e-6, 0.22

# Planar multilayer (for IsotropicTransferMatrix / AnisotropicTransferMatrix)
stack = EMpy.utils.Multilayer([
    EMpy.utils.Layer(air, np.inf),
    EMpy.utils.Layer(mgf2, 1.55e-6 / (4 * 1.38)),
    EMpy.utils.Layer(bk7, np.inf),
])

# Grating stacks (for IsotropicRCWA / AnisotropicRCWA)
bg = EMpy.utils.BinaryGrating(cauchy, air, dc=0.5, pitch=pitch, thickness=h_g)
dg = EMpy.utils.AsymmetricDoubleGrating(
    cauchy, cauchy, air, dc1=0.25, dc2=0.19, dcM=0.28, pitch=pitch, thickness=h_g
)
```

---

### 4. Planar & Periodic Solvers (`transfer_matrix`, `RCWA`)

```python
wls = np.linspace(1.50e-6, 1.60e-6, 201)

# 2x2 Isotropic TMM: theta_inc_x in radians
sol_tm = EMpy.transfer_matrix.IsotropicTransferMatrix(stack, theta_inc_x=0.0).solve(wls)
# Outputs: sol_tm.Rs, sol_tm.Rp, sol_tm.Ts, sol_tm.Tp

# 4x4 Yeh-Berreman Anisotropic TMM: (multilayer, theta_inc_x, theta_inc_y)
sol_atm = EMpy.transfer_matrix.AnisotropicTransferMatrix(stack, 0.0, 0.0).solve(wls)
# Outputs: sol_atm.R (2x2xN), sol_atm.T (2x2xN)

# RCWA: (multilayer, alpha, delta, psi, phi, n_harmonics)
ml_g = EMpy.utils.Multilayer([EMpy.utils.Layer(air, np.inf), bg, EMpy.utils.Layer(sio2, np.inf)])
sol_rcwa = EMpy.RCWA.IsotropicRCWA(ml_g, 0.0, 0.0, np.pi / 2, np.pi / 2, n=5).solve(wls)
# Outputs: sol_rcwa.DE1 (reflection orders), sol_rcwa.DE3 (transmission orders)
```

---

### 5. Waveguide Mode Solvers & S-Matrix Circuits (`modesolvers`)

Build 2D cross-sections from `Slice` + `CrossSection` (or pass a callable `epsfunc(x, y)` directly).

```python
s_side = EMpy.utils.Slice(0.8e-6, [EMpy.utils.Layer(sio2, 1.72e-6)])
s_core = EMpy.utils.Slice(0.45e-6, [
    EMpy.utils.Layer(sio2, 0.75e-6),
    EMpy.utils.Layer(si, 0.22e-6),
    EMpy.utils.Layer(sio2, 0.75e-6),
])
cs = EMpy.utils.CrossSection([s_side, s_core, s_side])
x, y = cs.grid((12, 20, 12), (12, 16, 12))

# Optional complex-coordinate PML on outer boundaries (Im(factor) < 0)
xx, yy, _, _, _, _ = EMpy.modesolvers.FD.stretchmesh(x, y, [0, 0, 8, 8], 1.0 - 1.5j, method="PPPP")

# Full-vectorial FD solver: boundary="0000" (electric wall) or "SS00" (symmetry)
vfd = EMpy.modesolvers.FD.VFDModeSolver(
    wl=1.55e-6, x=x, y=y, epsfunc=lambda xc, yc: cs.epsfunc(xc, yc, 1.55e-6), boundary="0000"
).solve(neigs=2, tol=1e-10)

mode0 = vfd.modes[0]  # mode0.neff, mode0.Ex, mode0.Ey, mode0.Ez, mode0.Hx, mode0.Hy, mode0.Hz
te_frac = mode0.TEfrac()

# Mode-matched S-matrix junction & Redheffer cascade
joint = EMpy.modesolvers.geometries.SimpleJoint(vfd, vfd, method="passive")  # or "reciprocal"
dev = EMpy.modesolvers.geometries.GenericDevice([
    EMpy.modesolvers.geometries.SWG(vfd, length=5e-6),
    joint,
    EMpy.modesolvers.geometries.SWG(vfd, length=5e-6),
])
S = dev.S
```

---

### 6. Photonic Devices (`EMpy.devices`)

```python
wls = np.linspace(1.545e-6, 1.555e-6, 501)
swg = EMpy.devices.SWG(width=450, height=220, T=25).solve(wls)
l_ring = 2 * np.pi * 10e-6

# All-pass (APRR), add-drop (SRR), and N-ring CROW (NRR)
aprr = EMpy.devices.APRR(EMpy.devices.Coupler(wls, K=0.2), swg.neff, l_ring).solve()
srr = EMpy.devices.SRR(
    EMpy.devices.Coupler(wls, K=0.2),
    EMpy.devices.Coupler(wls, K=0.2),
    swg.neff,
    0.5 * l_ring,
    0.5 * l_ring,
).solve()
# Outputs: aprr.THRU; srr.THRU, srr.DROP
```
