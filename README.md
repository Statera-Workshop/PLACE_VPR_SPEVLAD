# PLACE_VPR_SPEVLAD

**PAI-SG Phase 11 `SPE-VLAD` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

> Trained and tested on KITTI Object (CC BY-NC-SA 3.0): **the released weights are for non-commercial use only**; the data are not included.

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| SPE-VLAD | `representation.feature_embedding` | supervised (place identity) | from_scratch, S budget | pass | 0.937 | 5 / 5 |

## Method

NetVLAD on a spatial pyramid (1x1, 1x3, 2x4). Common loss for all models: symmetric InfoNCE. Reference: 32x32 grey-pixel descriptor; minimum = reference + 0.05 (above 0.90: half of the remaining error).

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Yu et al., Spatial pyramid-enhanced NetVLAD with weighted triplet loss for place recognition, IEEE TNNLS 2020

## Results

Data: KITTI Object, training frames 0-2999, SYNTHETIC revisits: database = 600 test frames, queries = the same places after a random homography, gain, blur and noise (96x320 images).

Value: recall@1.

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `pc_spevlad` | 0.937 | 0.798 | 0.848 | 0.115 -> 0.021 | pass |
| 778 | `pc_spevlad_s778` | 0.925 | 0.798 | 0.848 | 0.132 -> 0.019 | pass |
| 779 | `pc_spevlad_s779` | 0.940 | 0.798 | 0.848 | 0.115 -> 0.022 | pass |
| 780 | `pc_spevlad_s780` | 0.932 | 0.798 | 0.848 | 0.117 -> 0.019 | pass |
| 781 | `pc_spevlad_s781` | 0.940 | 0.798 | 0.848 | 0.124 -> 0.020 | pass |

All 5 finished seeds: mean 0.935, range 0.925 - 0.940 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| database | 600 |
| params | 2116656 |
| recall5 | 1.0 |
| simple_reference_recall1 | 0.7983 |
| train_min | 2.4 |
| peak_vram_gb | 0.35 |

</details>

There is no second drive through the same place in these data, so this is not a localisation benchmark. Consecutive frames of one drive can be near duplicates in the database; a recall below 1 does not always mean a wrong place.

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs.

## Weights

Release v1.0: `pc_spevlad_model.pth` (8.5 MB), SHA-256 `483ab05fe797dcf7b7a164315715bc201ad18ddfbe47f6954220ea7644645a8b`.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_place.py --model spevlad --name pc_spevlad
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
