# jacobian-svd-af

Code and GPU readbacks for my IF2123 Linear Algebra and Geometry paper

**Column Norms versus Singular Values: An SVD Analysis of the Screen-to-Texture Jacobian in Hardware Anisotropic Filtering on NVIDIA and Intel Laptop GPUs**

Jonathan Lewie, NIM 13525136, Teknik Informatika

## What this is about

When a texture is seen at a grazing angle, one pixel covers a thin ellipse in texture space. The ellipse is the image of the unit circle under the 2×2 screen-to-texture Jacobian `J`, so its semi-axes are the singular values σ1 ≥ σ2 of `J`. The `EXT_texture_filter_anisotropic` spec estimates the footprint from the column norms `Px = |J e1|`, `Py = |J e2|` instead. These equal the singular values only when the ellipse is aligned with the screen axes, so the gap grows when the camera rolls.

The scripts here

1. compute a closed-form 2×2 SVD per pixel and compare it with the column norms on a tilted, rolled ground plane (no GPU needed),
2. read back the mip level the GPU actually picks (texture whose level k stores k) on my laptop's RTX 5050 and Arc 140T, and check which rule it follows,
3. compare Python versions of both filters, and the GPU output, against a supersampled reference.

## Main results

Median |LOD error| at AF 16×, range over roll 0°, 15°, 30°, 45° (`results/summary_gpu_api.csv`):

| GPU | API | column-norm rule (spec) | SVD rule, no ceil |
|---|---|---:|---:|
| RTX 5050 Laptop | OpenGL | 0.153–0.499 | 0.023–0.051 |
| RTX 5050 Laptop | Vulkan / D3D12 | 0.149–0.500 | 0.023–0.051 |
| Arc 140T | Vulkan / D3D12 | 0.157–0.504 | 0.012–0.014 |

The Intel OpenGL driver blends mip levels with a narrowed ramp, so its raw readback needs a correction first (`blend_analysis.py`); with it the numbers match the Vulkan row.

PSNR of the Python filters at 16× against a 32×32 supersampled reference (`results/stage3/quality.csv`):

| Roll | isotropic | spec-AF | SVD-AF + ceil | SVD-AF |
|---:|---:|---:|---:|---:|
| 0° | 19.52 | 23.29 | 23.89 | 26.82 |
| 15° | 19.80 | 22.40 | 23.66 | 26.50 |
| 30° | 21.12 | 21.87 | 23.22 | 26.32 |
| 45° | 22.15 | 21.12 | 23.01 | 26.49 |

spec-AF → SVD-AF + ceil is the effect of using singular values instead of column norms (0.6–1.9 dB, growing with roll). SVD-AF + ceil → SVD-AF is the effect of not rounding the tap count up before choosing the LOD (2.8–3.5 dB), which is the larger of the two.

## Files

```
code/
  scene.py          camera, homography, analytic Jacobian
  svd2x2.py         closed-form 2x2 SVD (+ self-test against numpy)
  lod.py            the three LOD rules, pixel mask, blend correction
  filters.py        mip pyramid and the Python texture filters
  jacobian_map.py   stage 1: column norms vs SVD, no GPU
  compare_lod.py    stage 2: GPU readback vs the LOD rules
  quality_eval.py   stage 3: Python filters vs reference
  ...               GPU probes, extra analysis and figure scripts
results/            saved readbacks (.npz) and the CSVs behind every table
```

## Running

```bash
pip install -r requirements.txt
cd code
python svd2x2.py              # self-test
python jacobian_map.py        # stage 1
python compare_lod.py nvidia  # stage 2 (also: intel), uses saved readbacks
python table_gpu_api.py       # table above
python quality_eval.py        # stage 3, takes a few minutes
```

Only NumPy and Matplotlib are needed for the analysis. The GPU probes (`gpu_lod_probe.py`, `blend_probe.py`, `gpu_quality_render.py` for OpenGL via ModernGL, `wgpu_probe.py` for Vulkan/D3D12 via wgpu-py) need the actual GPUs and overwrite the matching folder in `results/`.

Measured on Windows 11 (build 26200), Core Ultra 9 285H, RTX 5050 Laptop (driver 616.92), Arc 140T (driver 32.0.101.8132), Python 3.14, NumPy 2.4, ModernGL 5.13, wgpu-py 0.33.

MIT license.
