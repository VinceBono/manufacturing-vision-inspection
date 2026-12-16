# Camera robustness benchmark

This experiment measures two ways to handle camera changes. Illumination normalization removes an image's mean and fitted horizontal and vertical brightness gradients, then scales the residual contrast. Camera augmentation changes exposure, linear lighting gradients, blur, and noise for a random subset of training views. The four variants use the same CNN, initial seed, training labels, minibatch order, and number of training updates.

## Run

```bash
python evaluate_camera_robustness.py
python evaluate_camera_robustness.py --epochs 4 --kolektor-archive /path/to/KolektorSDD2.zip --output artifacts/kolektor-camera
```

The default synthetic run uses seeds 42, 7, and 99. It writes `report.json` and `camera-robustness.png` to `artifacts/camera-robustness/`. Use the same CPU environment as the original [inspection benchmark](benchmark.md).

## Experimental design

- **Fit** on the original training views. For the augmentation variants, each minibatch resamples a camera transform on 65% of views in expectation. The combined variant augments first and normalizes second. Normalizing each frame uses its pixels and no other images.
- **Calibrate** a separate strict cutoff for each variant using only the clean calibration units. The target is at most 5% flagged in calibration. The primary comparison applies the cutoff fitted on the control camera to all test conditions. A second evaluation fits a cutoff on calibration images for the matching condition.
- **Test** on the same held-out parts under the control camera, the original dark and blurred camera, and an additional glare replay. The latter changes gamma, adds a localized highlight, and darkens corners. The training augmentation uses linear gradients and Gaussian blur. No training sample uses the glare replay. Calibration and test have disjoint lots and independent glare draws.
- **Pool** counts across three seeds. Each seed contributes 120 test parts across six lots, with two views per part. The highest view score determines the part's flag. The JSON reports percentile intervals from 2,000 paired lot bootstrap resamples, keeping fitted models and cutoffs fixed and drawing lots within each seed.
- **Repeat on the public image split** using the same four variants. The original 1,004 test images supply the control. The glare replay applies to those same images. Calibration comes from a held-out portion of the original training archive, and official test images stay held out. Each image is one decision unit. [KolektorSDD2 dataset and terms](https://www2.vicos.si/resources/kolektorsdd2/)

## Synthetic results with the control thresholds

The 360 held-out parts include 266 clean and 94 defective parts in each camera condition.

| Camera | CNN variant | Clean parts flagged | Defects caught |
| --- | --- | ---: | ---: |
| Control | Reference | 41/266 | 84/94 |
| Control | Normalize | 38/266 | 86/94 |
| Control | Augment | 34/266 | 63/94 |
| Control | Both | 46/266 | 87/94 |
| Dark and blurred | Reference | 143/266 | 74/94 |
| Dark and blurred | Normalize | 17/266 | 76/94 |
| Dark and blurred | Augment | 40/266 | 36/94 |
| Dark and blurred | Both | 27/266 | 78/94 |
| Glare | Reference | 33/266 | 72/94 |
| Glare | Normalize | 0/266 | 42/94 |
| Glare | Augment | 14/266 | 48/94 |
| Glare | Both | 8/266 | 46/94 |

For the dark and blurred camera, normalization reduced the clean-part flag rate by 47.4 percentage points (paired lot 95% interval, −53.3 to −42.0 points). The recall difference was +2.1 points (interval, −6.2 to +10.8). With glare, the same normalized model flagged zero clean units and missed 52 of 94 defects. Recalibrating it on the separate glare calibration lots raised detected defects from 42 to 78 and raised clean flags from 0 to 38. The calibration target is an in-sample budget, and the observed clean flag rate on new lots can exceed it.

## KolektorSDD2 reference run

The official test contains 894 clean and 110 defective images. This run uses seed 42 and four CNN training epochs. The original test and the glare replay contain the same images and labels.

| CNN variant | Original clean flags | Original defects caught | Glare clean flags | Glare defects caught |
| --- | ---: | ---: | ---: | ---: |
| Reference | 50 | 83 | 872 | 110 |
| Normalize | 61 | 95 | 867 | 109 |
| Augment | 53 | 80 | 63 | 81 |
| Both | 58 | 90 | 21 | 57 |

The table uses the control calibration cutoff for both conditions. With glare-specific calibration, the reference flagged 61 clean images and caught 60 defects. The augmentation variant flagged 56 and caught 79. The public split supports image-level comparison because it provides image IDs. Both experiments add glare in software. Field performance requires measurements from the intended camera, lighting, and material setup.
