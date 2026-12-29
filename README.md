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

## Limitations

Only one trained model is studied and no fine-tuning is performed. The tensors remain dense: no real memory savings or runtime acceleration were measured. The mask range is not a confidence interval.

## Reproduce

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
