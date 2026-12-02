# Recorded experiment index

| Experiment | Protocol | Evidence |
|---|---|---|
| Matched ImageNet–ADM step comparison | Aligned 5/5, 10/10 and 20/20, 400 train / 100 validation / 100 test, seeds 0–2, 10 epochs | [5/5 versus 20/20](final_matched_comparison.json), [10/10 results](matched_10_10_full/comparison.json) |
| External tests | Frozen matched detectors on 100 images per external set, threshold 0.5 | [5/5 versus 20/20](unseen_matched_comparison.json), [10/10](matched_10_10_full/comparison.json) |
| Extraction timing | One fixed image, batch size 1, two warmups, ten timed repeats | [timing data](timing_repeated/benchmark.csv) |
| Allocation screening | 20-image fixed-detector pilot, no retraining. Weak runs retained | [extended sweep](extended_sweep20/comparison.csv), [4/6, 5/5, 6/4](ten_step_comparison/comparison.json) |
| Training composition and scale | ADM versus ADM + SDv1, 400 or 800 training images, seeds 0–2 | [400-image mixed 5/5](mixed_adm_sdv1_5_5/comparison.json), [800-image mixed 5/5](mixed_adm_sdv1_5_5_full/comparison.json), [800-image mixed 10/10](mixed_adm_sdv1_10_10_full/comparison.json), [800-image ADM 10/10](adm_scale_allocation/aligned_10_10/comparison.json) |
| LSUN paper replication and robustness | Official LSUN model, archive evaluation and paired residual-encoding control. Original-format and normalized results are different protocols | [archive evaluation](paper_lsun_expanded_reproduction/comparison.json), [fresh extraction encoding control](paper_lsun_steps/ddim20/official_encoding_control/comparison.json) |
| LSUN controlled detector training | Fresh 20/20 PNG residuals, 400 training and 100 validation images, three seeds | [test metrics](paper_lsun_steps/comparison.json), [validation-only thresholds](paper_lsun_steps/ddim20/shared_threshold_comparison.json) |
| RGB versus DIRE pilot | Common source JPEG preprocessing, 40 training and 20 validation images, 24 per test pairing, one seed | [matched crop comparison](paper_lsun_steps/rgb_vs_dire_pilot/matched_crop_comparison.json) |

The root README's commands reproduce the main matched ImageNet–ADM experiment and its external tests. Supplementary rows provide recorded evidence from separate experiments. Their numbers should be cited with the associated protocol and sample size.
