# Detect-Crop-No-Align Preprocessing Ablation

This is an exploratory, pair-matched 1:1 verification analysis on existing LFW and XQLFW clean pairs. It separates five-point alignment from face cropping as far as the available images permit.

The three pipelines are detect+align, detect+bounding-box-crop without alignment, and whole-frame no-detect resize. Every comparison uses only the identical pair IDs successfully processed by all three pipelines.

AUC, EER, and d-prime describe score separability. TAR at empirical 1% FMR uses the same benchmark impostor scores to choose and measure the operating point; treat it only as a diagnostic ceiling, not a deployable result.

## Pair-matched results

| Dataset | Pipeline | Common pairs | AUC | EER | d-prime | TAR at test-matched 1% FMR |
|---|---|---:|---:|---:|---:|---:|
| LFW | detect + five-point alignment | 6456 | 0.9805 | 3.62% | 5.094 | 96.31% |
| LFW | detect + bbox crop, no alignment | 6456 | 0.9780 | 4.96% | 3.484 | 93.76% |
| LFW | whole-frame resize, no detection | 6456 | 0.9636 | 9.66% | 2.548 | 72.70% |
| XQLFW | detect + five-point alignment | 5897 | 0.9625 | 8.85% | 2.541 | 81.84% |
| XQLFW | detect + bbox crop, no alignment | 5897 | 0.9327 | 13.91% | 2.064 | 58.78% |
| XQLFW | whole-frame resize, no detection | 5897 | 0.7315 | 32.93% | 0.846 | 5.99% |

## Paired preprocessing contrasts

| Dataset | Contrast | ΔAUC (95% CI) | Δd-prime (95% CI) | ΔTAR at test-matched 1% FMR (95% CI) |
|---|---|---:|---:|---:|
| LFW | detect_crop_no_align_minus_detect_align | -0.003 [-0.007, +0.002] | -1.610 [-1.967, -1.322] | -2.549 [-3.756, -1.585] pp |
| LFW | no_detect_minus_detect_crop_no_align | -0.014 [-0.023, -0.005] | -0.935 [-1.139, -0.746] | -21.060 [-28.720, -15.395] pp |
| XQLFW | detect_crop_no_align_minus_detect_align | -0.030 [-0.037, -0.023] | -0.476 [-0.544, -0.410] | -23.061 [-35.186, -16.667] pp |
| XQLFW | no_detect_minus_detect_crop_no_align | -0.201 [-0.222, -0.181] | -1.218 [-1.321, -1.114] | -52.789 [-60.043, -40.095] pp |

## Processing counts

| Dataset | Pair IDs | Detect+align successful / failed | Crop-no-align successful / failed | Whole-frame successful / failed | Common successful pairs |
|---|---:|---:|---:|---:|---:|
| LFW | 6500 | 6456 / 44 | 6456 / 44 | 6500 / 0 | 6456 |
| XQLFW | 6000 | 5897 / 103 | 5897 / 103 | 6000 / 0 | 5897 |

### Limits

- Results are retrospective and descriptive because the benchmark outcomes were previously inspected.
- Whole-frame LFW/XQLFW resizing includes background; detect-crop-no-align is the closest available face-crop comparison, but detector boxes may differ from the original dataset crop.
- These results do not isolate image quality from camera, pose, illumination, compression, or acquisition domain, and do not replace the primary frozen-threshold adapter evaluation.
