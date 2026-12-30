# Magnitude Pruning and Sparsity

An independent, exploratory research pilot using public data. Results are specific to the setup below and are not general conclusions.

## Research question

Does global magnitude pruning preserve more accuracy than random pruning?

## Method

Train one width-64 Fashion-MNIST MLP on 4,000 images. Without retraining, zero 0%, 25%, 50%, 75%, 90% or 95% of its weights globally by magnitude or with three random masks. Biases are not pruned; test on 3,000 images.

**Public data:** [Fashion-MNIST](https://huggingface.co/datasets/zalando-datasets/fashion_mnist). Consult the original licenses before reuse.

## Results

Original accuracy is **79.9%**. With 50% of weights zeroed, magnitude pruning achieves **80.1%**; one random mask achieves **47.0%**. The figure shows the mean and min–max range over three random masks.

![Study results](results/13-sparsity/figure.png)

[Full numerical results](results/13-sparsity/summary.json)

## Expanded study

The expanded experiment trains six Fashion-MNIST MLPs: two second-hidden-layer widths (64 and 128), each with three initialization/training seeds. The first hidden layer has 128 units. Each model trains for ten epochs on the same stratified sample of 25,000 training images and is evaluated on all 10,000 test images.

For each model, global magnitude and seeded random masks remove 50%, 80%, 90%, 95% or 98% of weights; biases remain unpruned. Each masked model is evaluated before and after two additional epochs on the same training sample. Fine-tuning masks gradients and reapplies masks after optimizer updates. The experiment records test accuracy, cross-entropy, class accuracy, mask sparsity by layer, and paired test-row bootstrap intervals for accuracy changes due to fine-tuning. Three model seeds also produce three random masks at each width and sparsity; masks are not independently replicated within each model.

### Selected results

The table gives mean test accuracy across three model seeds, before and after mask-preserving fine-tuning. The unpruned models averaged 85.42% accuracy at width 64 and 85.71% at width 128, before the extra training.

| Width | Masked weights | Method | Before | After |
|---:|---:|---|---:|---:|
| 64 | 90% | magnitude | 36.05% | 84.59% |
| 64 | 90% | random | 9.07% | 77.15% |
| 64 | 95% | magnitude | 22.97% | 80.37% |
| 64 | 95% | random | 10.01% | 66.77% |
| 128 | 90% | magnitude | 33.27% | 84.88% |
| 128 | 90% | random | 8.57% | 78.60% |
| 128 | 95% | magnitude | 22.71% | 80.46% |
| 128 | 95% | random | 9.97% | 75.33% |

Magnitude pruning retained higher average accuracy than random pruning in these selected conditions, both before and after fine-tuning. Additional training substantially recovered accuracy, but the absence of a matched unpruned continuation prevents attributing all improvement to recovery from pruning.

![Accuracy before and after fine-tuning](results/expanded/accuracy-and-finetuning.png)
![Fine-tuning gain](results/expanded/finetuning-gain.png)
![Accuracy by class at 95% sparsity](results/expanded/class-accuracy.png)

[Per-model results and run configuration](results/expanded/)

### Limitations

This is one dataset, one MLP family, one training subset and three model seeds, with no independently replicated masks per model. The same test set supports many exploratory comparisons; intervals condition on the trained model, masks and test distribution and do not account for model-training or dataset uncertainty. The fine-tuning comparison does not include an unpruned model trained for the same additional epochs. Dense tensors are retained, so sparsity does not demonstrate memory savings or runtime acceleration. No production efficiency is measured.

### Reproduce the expanded study

After preparing the environment and data as below, run:

```bash
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 \
  python expanded_study.py --output reproduced-expanded --threads 3
```

Each width/seed result is checkpointed atomically. Use `--resume` with the same configuration to continue an interrupted run. The configuration records data hashes, training parameters and software versions.

## Pilot limitations

Only one trained model is studied and no fine-tuning is performed. The tensors remain dense: no real memory savings or runtime acceleration were measured. The mask range is not a confidence interval.

## Reproduce the pilot

Use Python 3.12 and a CPU environment. Data files and model weights are not included. The downloader validates SHA-256 checksums; if an upstream file changes, it fails rather than silently accepting different data.

```bash
python -m pip install -r requirements.txt
python download_data.py
python -m unittest -v
```

Re-run into a new output directory; existing results are never overwritten:

```bash
python study.py --output reproductions
```

Default seed: 2026; 8 training epochs, 3 CPU threads. The JSON file records the measured conditions. Minor numerical differences across hardware or dependency versions are possible.

## Reference

[Han et al., Learning both Weights and Connections for Efficient Neural Networks](https://arxiv.org/abs/1506.02626), 2015.
