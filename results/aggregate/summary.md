# Results (test split, 154 dishes)

## Mean PMAE in % (seed mean)

| Model | Seeds | Mean | Std | mass | calories | fat | carb | protein |
|---|---|---|---|---|---|---|---|---|
| B1: whole image (Hand preprocessing) | 42,43,44 | 22.29 | 0.75 | 15.32 | 18.71 | 30.05 | 21.52 | 25.86 |
| B1-s: whole image (our crop) | 42 | 22.98 |  | 16.15 | 18.69 | 30.43 | 21.42 | 28.23 |
| B2: one cutout per ingredient | 42 | 28.13 |  | 20.74 | 23.37 | 37.30 | 26.50 | 32.74 |
| M1: mask pooling + global vector | 42,43,44 | 27.66 | 0.27 | 21.01 | 24.35 | 36.69 | 28.29 | 27.97 |
| M1-ng: M1 without global vector | 42 | 28.60 |  | 21.93 | 25.66 | 37.82 | 27.07 | 30.54 |
| M2: grams x table, gram + dish loss | 42 | 33.90 |  | 25.78 | 30.34 | 41.17 | 33.45 | 38.77 |
| M2 without dish loss | 42 | 30.65 |  | 20.90 | 27.54 | 41.87 | 28.51 | 34.41 |
| M3: M2-nodish + area | 42,43,44 | 23.71 | 0.46 | 14.36 | 21.19 | 35.62 | 21.91 | 25.51 |
| M3-R: M3 + residual head | 42,43,44 | 22.11 | 0.82 | 13.56 | 20.33 | 29.57 | 21.52 | 25.56 |
| M4: M3-R + height (Depth Anything) | 42 | 21.55 |  | 13.55 | 19.25 | 28.52 | 20.50 | 25.94 |
| M4-GT: M3-R + height (RealSense) | 42 | 21.45 |  | 12.99 | 19.84 | 29.46 | 20.55 | 24.43 |
| M1 with SAM masks | 42,43,44 | 55.87 | 0.36 | 53.64 | 53.97 | 60.65 | 54.26 | 56.83 |
| M3 with SAM masks | 42,43,44 | 57.61 | 0.56 | 57.81 | 55.31 | 61.74 | 56.39 | 56.82 |
| M3-R with SAM masks and known ingredient classes | 42,43,44 | 51.64 | 0.43 | 54.81 | 47.12 | 46.73 | 53.12 | 56.40 |

## Paired bootstrap (difference A - B in percentage points, negative = A better)

| A | B | Tests | Seeds | Diff | 95 % CI | Seed wins A | Significant |
|---|---|---|---|---|---|---|---|
| m1 | b2 | mask pooling vs. cutouts | 42 | -0.33 | [-3.20; +2.57] | 1/1 | no |
| m1 | m1ng | global vector | 42 | -0.81 | [-3.06; +1.36] | 1/1 | no |
| m1 | b1 | M1 vs. whole-image baseline | 42,43,44 | +5.37 | [+2.58; +8.09] | 0/3 | yes |
| m2nodish | m2 | dish loss in M2 | 42 | -3.26 | [-6.35; -0.36] | 1/1 | yes |
| m2nodish | m1 | explicit grams vs. direct nutrients | 42 | +2.85 | [-0.73; +6.78] | 0/1 | no |
| m3 | m2nodish | area feature | 42 | -6.94 | [-9.73; -4.43] | 1/1 | yes |
| m3 | m1 | M3 vs. M1 | 42,43,44 | -3.95 | [-6.27; -1.59] | 3/3 | yes |
| m3r | m3 | residual head | 42,43,44 | -1.61 | [-3.13; -0.04] | 3/3 | yes |
| m4 | m3r | height from Depth Anything | 42 | +0.30 | [-0.99; +1.62] | 0/1 | no |
| m4gt | m3r | height from RealSense | 42 | +0.20 | [-1.18; +1.56] | 0/1 | no |
| m4gt | m4 | estimated vs. real depth | 42 | -0.10 | [-1.45; +1.17] | 1/1 | no |
| m3r | b1 | best model vs. B1 | 42,43,44 | -0.18 | [-3.00; +2.79] | 2/3 | no |
| m3r | b1s | best model vs. B1-s | 42 | -1.73 | [-4.39; +1.00] | 1/1 | no |
| b1s | b1 | crop vs. Hand preprocessing | 42 | +1.52 | [-0.06; +3.11] | 0/1 | no |
| m3r_sam | m3r | SAM vs. human masks, M3-R | 42,43,44 | +29.53 | [+23.54; +35.52] | 0/3 | yes |
| m3r_sam | b1 | M3-R with SAM vs. whole-image baseline | 42,43,44 | +29.35 | [+24.20; +34.25] | 0/3 | yes |
| m3_sam | m3 | SAM vs. human masks, M3 | 42,43,44 | +33.90 | [+27.62; +39.92] | 0/3 | yes |
| m1_sam | m1 | SAM vs. human masks, M1 | 42,43,44 | +28.21 | [+22.58; +33.73] | 0/3 | yes |

## Mean PMAE by number of masks (seed mean)

| Model | 1 (n=28) | 2 (n=16) | 3-4 (n=42) | 5-6 (n=33) | 7+ (n=35) |
|---|---|---|---|---|---|
| b1 | 28.3 | 24.0 | 26.6 | 20.7 | 18.8 |
| b1s | 26.0 | 23.6 | 27.3 | 22.3 | 19.6 |
| b2 | 37.2 | 28.9 | 30.0 | 26.2 | 26.9 |
| m1 | 27.4 | 33.0 | 25.9 | 25.5 | 29.7 |
| m1ng | 28.1 | 34.0 | 24.9 | 28.7 | 30.5 |
| m2 | 25.5 | 37.7 | 27.2 | 31.4 | 41.7 |
| m2nodish | 27.3 | 36.5 | 26.9 | 24.8 | 37.6 |
| m3 | 22.9 | 27.0 | 24.2 | 20.4 | 25.4 |
| m3r | 18.6 | 22.2 | 22.7 | 20.0 | 23.7 |
| m4 | 18.6 | 21.8 | 21.9 | 21.3 | 21.9 |
| m4gt | 15.4 | 24.4 | 21.9 | 20.0 | 22.5 |
| m1_sam | 35.9 | 54.1 | 64.8 | 60.0 | 48.8 |
| m3_sam | 34.5 | 51.5 | 65.6 | 61.5 | 52.8 |
| m3r_sam | 28.8 | 45.3 | 64.3 | 52.2 | 45.4 |

## Sum of predictions / sum of ground truth (seed mean, < 1 = underestimation)

| Model | mass | calories | fat | carb | protein |
|---|---|---|---|---|---|
| b1 | 0.960 | 0.978 | 0.934 | 1.018 | 0.958 |
| b1s | 0.923 | 0.951 | 0.960 | 0.926 | 0.880 |
| b2 | 0.846 | 0.891 | 0.777 | 0.889 | 0.928 |
| m1 | 1.028 | 0.930 | 0.804 | 0.989 | 0.981 |
| m1ng | 1.052 | 0.964 | 0.839 | 1.009 | 1.034 |
| m2 | 1.151 | 1.147 | 1.068 | 1.138 | 1.265 |
| m2nodish | 1.049 | 1.051 | 0.975 | 1.042 | 1.154 |
| m3 | 0.968 | 0.963 | 0.880 | 0.973 | 1.052 |
| m3r | 1.004 | 1.055 | 1.075 | 1.027 | 1.071 |
| m4 | 1.015 | 1.049 | 1.057 | 1.028 | 1.098 |
| m4gt | 1.001 | 1.040 | 1.061 | 1.013 | 1.079 |
| m1_sam | 0.494 | 0.493 | 0.450 | 0.485 | 0.526 |
| m3_sam | 0.434 | 0.465 | 0.423 | 0.456 | 0.517 |
| m3r_sam | 0.468 | 0.559 | 0.628 | 0.502 | 0.538 |
