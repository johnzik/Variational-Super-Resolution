# Variational Super-Resolution

[![MATLAB](https://img.shields.io/badge/MATLAB-Image%20Processing%20Toolbox-0076A8?logo=mathworks&logoColor=white)](https://www.mathworks.com/products/image.html)
[![Topic](https://img.shields.io/badge/Topic-Variational%20Super--Resolution-blue)](#mathematical-formulation)
[![Status](https://img.shields.io/badge/Type-Thesis%20Project-success)](#author)

A MATLAB implementation of convex **variational single-image super-resolution (SISR)** and joint denoising algorithms for RGB color images, developed as part of an undergraduate thesis on **Variational Super-Resolution**.

The repository implements and compares three first-order proximal splitting solvers—**Chambolle–Pock Primal-Dual (Vectorial TV)**, **Chambolle–Pock with Huber-TV**, and **Condat's Split-ADMM with Sub-Pixel Interpolated TV**—alongside synthetic degradation utilities and full-reference / no-reference image quality evaluation tools (**PSNR**, **SSIM**, and **PIQE**).

---

## Visual Results

Sample 2× super-resolution and denoising results on `smallerDiv2k/89.jpg` (Mont-Saint-Michel):

| Ground Truth (HR) | Degraded Input (s = 2, σ² = 0.01) |
| :---: | :---: |
| ![Ground Truth](datasets/smallerDiv2k/89.jpg) | ![Degraded](results/degraded/degraded_89_s2_var0.01.png) |

| Chambolle–Pock Huber-TV (λ = 0.04, 104 iters) | Condat Split-ADMM (λ = 0.05, 10 iters) |
| :---: | :---: |
| ![Chambolle-Pock Huber-TV](results/Results_VarSuperRes_ChambollePock/89/upscaledChambollePock_89_s2x_iter104_lamda0.04_var0.01_20261112_182751.png) | ![Condat Split-ADMM](results/Results_VarSuperRes_CondatSplitADMM/89/upscaledCondatADMM_89_s2x_iter10_lamda0.05_20261101_175507.png) |

---

## Mathematical Formulation

Given a noisy, low-resolution color observation $`y \in \mathbb{R}^{H \times W \times 3}`$, super-resolution by an integer scale factor $`s`$ is formulated as the convex variational inverse problem:

```math
\min_{x \in [0,1]^{sH \times sW \times 3}} \; \frac{1}{2}\lVert A x - y \rVert_2^2 + \lambda \, \mathcal{R}(Dx)
```

where:
- $`A`$ (`opA`) is the $`s \times s`$ block-averaging downsampling operator and $`A^*`$ (`opAadj`) is its adjoint (block replication scaled by $`1/s^2`$).
- $`D`$ (`opD`) is the discrete forward-difference gradient operator and $`D^*`$ (`opDadj`) is its adjoint (negative discrete divergence).
- $`\lambda > 0`$ balances data fidelity against regularization strength.
- $`\mathcal{R}(\cdot)`$ is a Total Variation (TV) regularizer designed to suppress Gaussian noise while preserving sharp edges.

---

## Implemented Algorithms

| Script | Method | Regularizer | Key Features |
| :--- | :--- | :--- | :--- |
| [`src/VarSuperRes_ChambollePock.m`](src/VarSuperRes_ChambollePock.m) | Chambolle–Pock Primal-Dual | Coupled Vectorial TV | Joint $`\ell_2`$ ball projection across spatial gradients and RGB channels to reduce color fringing; early stopping on relative change. |
| [`src/ChamPockSR_HuberTV.m`](src/ChamPockSR_HuberTV.m) | Chambolle–Pock Primal-Dual | Coupled Huber-TV | Introduces Huber threshold $`\alpha`$ to smooth small gradients and mitigate TV staircasing; tight step-size bound $`\tau < (8\sigma_1 + \sigma_2 / s^2)^{-1}`$ and $`[0,1]`$ box constraint. |
| [`src/VarSuperRes_CondatSplitADMM.m`](src/VarSuperRes_CondatSplitADMM.m) | Condat's Split-ADMM | Sub-Pixel Isotropic TV | Evaluates isotropic TV on a dense sub-pixel grid (vertical, horizontal, and central sub-grids via $`L`$, $`L^*`$) for improved rotational invariance. |

---

## Repository Structure

```text
Variational-Super-Resolution/
├── src/
│   ├── VarSuperRes_ChambollePock.m     # Chambolle-Pock solver (Vectorial TV)
│   ├── ChamPockSR_HuberTV.m            # Chambolle-Pock solver (Huber-TV)
│   ├── VarSuperRes_CondatSplitADMM.m   # Condat Split-ADMM solver (Sub-pixel TV)
│   ├── degrade_image.m                 # Synthetic degradation (imresize + Gaussian noise)
│   ├── degrade_image_v2.m              # Exact block-averaging degradation matching opA
│   ├── analyze_upscale.m               # Single-image PSNR, SSIM, and 5x error map
│   ├── analyze_upscale_v2.m            # Single-image PSNR, SSIM, and perceptual PIQE
│   ├── datasetScoring.m                # Batch evaluation table (PSNR, SSIM, PIQE)
│   └── UpscaleAnalyzeTesting.m         # Example batch-scoring script
├── datasets/
│   ├── smallerDiv2k/                   # 16 high-resolution RGB images from DIV2K
│   ├── 89.jpg
│   ├── castle.jpg
│   └── balloons_noisy.png
├── results/
│   ├── degraded/                       # Generated low-res noisy inputs
│   ├── Results_VarSuperRes_ChambollePock/
│   │   ├── 89/
│   │   ├── 94/
│   │   ├── 156/
│   │   └── 276/
│   ├── Results_VarSuperRes_CondatSplitADMM/
│   │   └── 89/
│   └── old_random_results/             # Early exploratory experiments
└── readme.md
```

---

## Requirements

- **MATLAB** (R2018b or newer recommended)
- **Image Processing Toolbox** (used for `imresize`, `imnoise`, `psnr`, `ssim`, `piqe`, `imabsdiff`, `im2double`)

---

## Getting Started

1. **Clone the repository:**
   ```bash
<<<<<<< Updated upstream
   git clone https://github.com/johnzik/Variational-Super-Resolution.git
=======
   git clone https://github.com/<your-username>/Variational-Super-Resolution.git
>>>>>>> Stashed changes
   ```

2. **Open MATLAB and navigate into the `src/` directory:**
   > **Note:** All solver and analysis scripts use relative paths (`../datasets/...` and `../results/...`), so they must be executed with `src/` as the current working directory.
   ```matlab
   cd path/to/Variational-Super-Resolution/src
   ```

3. **Run a Super-Resolution solver:**
   ```matlab
   % Chambolle-Pock with Huber-TV (recommended)
   ChamPockSR_HuberTV

   % Standard Chambolle-Pock with Coupled Vectorial TV
   VarSuperRes_ChambollePock

   % Condat's Split-ADMM with Sub-Pixel Isotropic TV
   VarSuperRes_CondatSplitADMM
   ```
   Each script degrades the selected input image, initializes with bicubic interpolation, displays live reconstruction progress, and automatically saves the timestamped output `.png` under `results/Results_VarSuperRes_<Method>/<image_name>/`.

---

## Configuration Parameters

Parameters are defined at the top of each solver script:

| Parameter | Description | Typical Default |
| :--- | :--- | :--- |
| `filepath` | Path to the ground-truth RGB image | `'../datasets/smallerDiv2k/89.jpg'` |
| `s` | Integer super-resolution scale factor | `2` (or `4`) |
| `noise_var` | Variance of additive zero-mean Gaussian noise | `0.005` – `0.02` |
| `lamda` | TV / Huber-TV regularization weight λ | `0.025` – `0.05` |
| `alpha` | Huber-TV smoothing threshold (`ChamPockSR_HuberTV.m`) | `0.04` |
| `mi` | ADMM penalty parameter μ (`VarSuperRes_CondatSplitADMM.m`) | `1` |
| `max_iter` | Maximum number of solver iterations | `10` – `100` |
| `tol` | Early-stopping relative change tolerance | `1e-5` |

---

## Evaluation & Quality Analysis

The repository includes utilities to compare reconstructed outputs against ground truth using both distortion metrics (**PSNR**, **SSIM**) and the no-reference perceptual metric (**PIQE**, where lower values indicate sharper, more natural images):

```matlab
% Single-image visual comparison with PSNR, SSIM, and 5x boosted error map
analyze_upscale('../datasets/smallerDiv2k/89.jpg', ...
    '../results/Results_VarSuperRes_ChambollePock/89/upscaledChambollePock_89_s2x_iter104_lamda0.04_var0.01_20261116_113143.png');

% Single-image analysis including perceptual PIQE score
analyze_upscale_v2('../datasets/smallerDiv2k/89.jpg', ...
    '../results/Results_VarSuperRes_ChambollePock/89/upscaledChambollePock_89_s2x_iter104_lamda0.04_var0.01_20261116_113143.png');

% Batch evaluation across multiple images (outputs a summary table)
UpscaleAnalyzeTesting
```

---

## References

1. A. Chambolle and T. Pock, *"A First-Order Primal-Dual Algorithm for Convex Problems with Applications to Imaging,"* Journal of Mathematical Imaging and Vision, vol. 40, no. 1, pp. 120–145, 2011.
2. L. Condat, *"Discrete Total Variation: New Definition and Minimization,"* SIAM Journal on Imaging Sciences, vol. 10, no. 3, pp. 1258–1290, 2017.
3. E. Agustsson and R. Timofte, *"NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study (DIV2K),"* IEEE CVPR Workshops, 2017.

---

## Author

**Giannis Zikos**  
Thesis Project — Democritus University of Thrace (DUTH)
