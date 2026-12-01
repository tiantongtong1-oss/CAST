# CAST

This is a PyTorch implementation of the paper:

"Unsupervised Cross-Domain Facial Expression Recognition via Class Adaptive self-Training"
## Original paper environment
Ubuntu 16.04 LTS, Python 3.8, PyTorch 1.8.1
## Datasets
[RAFDB](http://www.whdeng.cn/raf/model1.html),
[AFE](https://github.com/HCPLab-SYSU/CD-FER-Benchmark),
[EXPW](http://mmlab.ie.cuhk.edu.hk/projects/socialrelation/index.html),
[SFEW](https://paperswithcode.com/dataset/sfew),
[FER2013](https://paperswithcode.com/dataset/fer2013)


## IR-50 · RAF-DB → FER2013

This experiment defaults to `ir50`. Training and offline auditing use the same
112×112 RGB crops and normalize to [-1, 1]. IR-50 produces 512-dimensional
features for the CAST classifier, source prototypes and KNN.

Run from the repository root with CUDA-enabled PyTorch and a matching
TorchVision installation. Checkpoint loading for IR-50 and the offline audit
uses the `weights_only` option in `torch.load`.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_prototype_radius.sh /path/to/raf-basic /path/to/fer2013
```

The launcher runs 30 source epochs and 30 target epochs. IR-50 starts from
random weights unless you provide a local
[face.evoLVe IR_50](https://github.com/ZhaoJ9014/face.evoLVe/blob/master/backbone/model_irse.py)
112×112 backbone state dict:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_prototype_radius.sh /path/to/raf-basic /path/to/fer2013 \
  --ir50_weights /path/to/ir50_112.pth
```

For target-stage training with an existing CAST IR-50 source checkpoint, pass
`--pre_epochs 0 --checkpoint /path/to/ir50_source_best.pth`. The `--checkpoint`
flag expects a full CAST model, including its expression classifier. Use
`--train_batch_size` (per domain) and `--eval_batch_size` to adjust the default
of 32 for each. The trainer writes logs under `logs/` and checkpoints under
`models/rafdb_fer/`.

### Shared Q90 radius

After each source-memory refresh, compute the distances from L2-normalized
source features to their own normalized class prototypes. Give each ready
class equal total weight, and take the first observed distance at the
weighted 90th percentile. All classes share this scalar radius. A low-confidence
target candidate uses its predicted class's source prototype and must satisfy
a strict distance < R. The quantile uses source training labels only. This is
the shared-radius rule from the balanced common-radius v29 experiment.

### Compare the two radius rescue policies

Run both policies with the same CAST source checkpoint, splits and target-stage
hyperparameters. To keep every checkpoint across repeats, launch the trainer
by absolute path from a fresh output directory for each run. The trainer
creates timestamped logs under `logs/` in the repository.

| Argument | Radius rescue |
| --- | --- |
| `--rescue_policy original` | Shared Q90 with strict source and target kNN |
| `--rescue_policy class_quota` (default) | Shared Q90 with strict dual-domain kNN, two-epoch agreement and per-class caps |

In class-quota mode, each epoch starts with a scan of the EMA teacher's
predictions on the original view and one weakly augmented view of FER train
images. Let `n` be a class's count of double-view, high-confidence predictions
that pass fused kNN, and `m` the median of the positive counts. The cap is
`min(max(0, floor(m - n)), max(5, ceil(0.2 * n)))` and is zero for every class
when all counts are zero. A candidate must agree in both views in the current
and previous epoch-start scans and keep the same class. It must currently be
below the high-confidence threshold and pass the shared Q90 radius and strict
dual-domain kNN. Within a class, the plan ranks candidates by fused support,
then by the lower of the two confidence scores, both descending. Sample ID
breaks ties. Training verifies the listed sample ID and class and reapplies
the low-confidence, radius and kNN checks. The online high-confidence path and
loss weights are shared by both policies.

The per-epoch quota table reports the cap, planned count, actual count and
correct count. Target training labels are used for audit counts only. Both
policies log test accuracy, UAR, macro F1 and per-class recall after selection
by target validation accuracy. Target checkpoints include `sharedq90`, and class-quota target checkpoints
end in `_class_quota_target_best.pth`. Existing source checkpoint names are accepted.

The offline auditor reads the backbone from the training checkpoint and applies
the original radius policy to its snapshot. Use the training log for quota
audits, which depend on the two epoch-start scans and actual training batches.
For a snapshot audit with a recomputed threshold:

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate_pseudo_labels.py \
  --checkpoint models/rafdb_fer/ir50_rafdb_fer_globaltau_fusedknn_l2_classproto_sharedq90_trainaudit_target_best.pth \
  --source_path /path/to/raf-basic --target_path /path/to/fer2013 \
  --output_dir audit_ir50 --batch_size 32 --recompute_threshold
```

## MobileNetV2 dual-view EMA branch

See [implementation changes and training commands](IMPROVEMENTS.md) and the behavioral tests in `tests/test_cast.py`.

[Code-audited architecture and figure downloads](docs/ARCHITECTURE.md)

![MobileNetV2 Dual-View EMA CAST](docs/cast_mobilenetv2_framework.png)
