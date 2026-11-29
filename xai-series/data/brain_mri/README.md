# Dataset placement

The images are not stored in this repository. Download the dataset from
<https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet> (commit `3ea9f4eae54c67e5bddbf6f7a73582967a5f5f79`)
and copy its folders here, renaming them to lowercase:

```
xai-series/data/brain_mri/training/{glioma_tumor, meningioma_tumor, no_tumor, pituitary_tumor}/   <- Training/
xai-series/data/brain_mri/testing/{glioma_tumor, meningioma_tumor, no_tumor, pituitary_tumor}/    <- Testing/
```

Expected counts: 2,870 training and 394 testing images (see `../../outputs/data_check_log.txt`).
