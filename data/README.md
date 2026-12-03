# Data (not included)

This folder holds the raw data, which is not part of the repository. Put it here with this layout;
the paths are set in `configs/default.yaml` (`real_datasets`, `synthetic_pools`) and can be changed
there instead.

```
data/
├── StanfordSkullStripped_1mm/          real data: Stanford brain-metastasis dataset, skull-stripped
│   ├── train/                          105 patients (trained the generators -> set T)
│   │   ├── Mets_xxx/
│   │   │   ├── bravo.nii               BRAVO image (read)
│   │   │   ├── seg.nii                 lesion mask, binary (read)
│   │   │   └── ...                     other sequences (flair, t1_gd, t1_pre) are not used
│   │   └── ...
│   └── test/                           51 held-out patients (split into H-cal and H-eval)
│       └── Mets_xxx/ ...
└── Synthetic_data/
    └── mask_conditioned_synthesis/     synthetic pool: 37,624 files *.nii, each 128 x 128 x 2
                                        (channel 0 = synthetic MRI, channel 1 = synthetic mask)
```

The patient split (`splits/stanford_brainmets_seed2026.csv`) is in the repository, so the same
T / H-cal / H-eval sets are rebuilt from these folders. A synthetic sample's ID is its file stem
(`1033` and `file_1033` are different samples).
