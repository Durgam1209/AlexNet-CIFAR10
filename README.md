# AlexNet-inspired CIFAR-10 Classifier

A reproducible PyTorch project that adapts AlexNet's main ideas to 32 x 32
CIFAR-10 images and compares it with a smaller convolutional baseline. It
reports accuracy alongside model size, learning curves, per-class scores, and
misclassified examples.

> This is a CIFAR-10 adaptation, not a reproduction of the original
> ImageNet-scale AlexNet experiment.

## Experiment flow

```mermaid
flowchart TD
    A["CIFAR-10: 50,000 training images"] --> B["Seeded split: 45,000 train / 5,000 validation"]
    B --> C["Train-only random crop and horizontal flip"]
    C --> D["Train AlexNet adaptation"]
    C --> E["Train smaller CNN baseline"]
    D --> F["Select best validation-loss checkpoint"]
    E --> G["Select best validation-loss checkpoint"]
    F --> H["Evaluate each selected model on the 10,000-image test set"]
    G --> H
    H --> I["Metrics, confusion matrices, and error examples"]
```

## Models

**AlexNet adaptation:** five 3 x 3 convolution layers, ReLU activations,
three max-pooling stages, and a dropout classifier. Narrower channel widths
and smaller kernels keep the CIFAR-10 adaptation more resource-efficient while
the network retains AlexNet's multi-stage feature extractor and dropout head.

**Small CNN baseline:** three convolutional blocks with batch normalization,
ReLU, and max pooling, followed by global average pooling. It provides a
lower-parameter reference for considering the larger model's accuracy and
compute cost.

Both models use the same seeded 45,000/5,000 train/validation split, CIFAR-10
normalization, training augmentation policy, batch size, optimizer, and
learning rate. Validation and test images are not augmented. Test-set metrics
are calculated after selecting each model using validation loss.

## Run it

Python 3.10 or later is recommended. From this folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train.py --epochs 3 --seed 42
```

For Google Colab, use a GPU runtime and keep its preinstalled CUDA-enabled
PyTorch; do not reinstall PyTorch from `requirements.txt` over that runtime.
Install only missing non-PyTorch dependencies if needed.

The script downloads CIFAR-10 into `data/` if it is not already present. It
uses CPU when CUDA is unavailable and automatically selects CUDA otherwise.
By default, the command uses deterministic subsets of 5,000 training and 1,000
test examples plus the standard 5,000-image validation split, so it is suitable
for a quick smoke test. To run the full experiment on a CUDA-enabled runtime:

```bash
python train.py --epochs 20 --train-limit 45000 --test-limit 10000 --seed 42 --batch-size 128
```

The batch size defaults to 64 and can be changed with `--batch-size`. Full
dataset training can take substantial time on CPU.

To evaluate a saved checkpoint separately:

```powershell
python evaluate.py --checkpoint outputs/benchmark/checkpoints/alexnet.pth
```

## Outputs

New experiment results go to `outputs/benchmark/`; the earlier one-epoch
artifacts directly under `outputs/` are left untouched.

- `metrics.json`: experiment settings, parameter counts, best validation
  epochs, test accuracy/loss, and per-class precision, recall, and F1.
- `history.csv`: train and validation loss/accuracy for every epoch and model.
- `learning_curves.png`: training and validation curves.
- `confusion_matrices.png`: test-set confusion matrices for both models.
- `misclassified_*.png`: sample test images with actual and predicted labels.
- `checkpoints/`: best-validation model weights, saved on CPU and excluded
  from version control.

The report records the actual number of train, validation, and test examples
and includes the subset limits used, so quick-run results are not confused
with full-dataset benchmark results.

## Full CIFAR-10 CUDA run

The model and training code were developed locally. This full-dataset
experiment was then trained in Google Colab using its CUDA GPU runtime; the
results below came from 20 epochs with seed `42`, batch size `128`, Adam at
learning rate `0.001`, the full 45,000/5,000 train/validation split, and all
10,000 test images. Checkpoints were selected by lowest validation loss.

| Model | Parameters | Best epoch | Test loss | Test accuracy | Macro F1 |
|---|---:|---:|---:|---:|---:|
| AlexNet adaptation | 666,538 | 20 | 0.5846 | 80.05% | 79.89% |
| Small CNN | 24,346 | 16 | 0.9594 | 66.32% | 65.97% |

AlexNet scored **13.73 percentage points higher** in test accuracy, using
about **27.4 times** as many parameters. This is the result for this training
setup, not a claim that the larger model is always better. The class-level
metrics show that performance differs by category; for example, AlexNet's
recall is lower on birds, cats, and dogs than on automobiles, frogs, and ships.

The full per-class report and run configuration are in
[`outputs/benchmark/cuda_full/metrics.json`](outputs/benchmark/cuda_full/metrics.json);
per-epoch values are in
[`outputs/benchmark/cuda_full/history.csv`](outputs/benchmark/cuda_full/history.csv).

### CUDA learning curves

![Full-dataset CUDA training and validation curves](outputs/benchmark/cuda_full/learning_curves.png)

### CUDA test-set confusion matrices

![Full-dataset CUDA confusion matrices](outputs/benchmark/cuda_full/confusion_matrices.png)

### CUDA misclassified examples

![AlexNet example errors](outputs/benchmark/cuda_full/misclassified_alexnet.png)

![Small CNN example errors](outputs/benchmark/cuda_full/misclassified_small_cnn.png)

## Quick CPU run results

Measured with seed `42`, three epochs, batch size `64`, learning rate `0.001`,
5,000 training examples, 5,000 validation examples, and 1,000 test examples.
The best checkpoint is selected by validation loss.

| Model | Parameters | Best epoch | Test accuracy | Macro F1 |
|---|---:|---:|---:|---:|
| AlexNet adaptation | 666,538 | 3 | 40.00% | 35.55% |
| Small CNN | 24,346 | 3 | 41.30% | 39.49% |

This short, subset-based run is a pipeline/CPU check, not a fully trained
CIFAR-10 benchmark. The smaller CNN leads by 1.30 percentage points here; that
does not establish that it will outperform the AlexNet adaptation with more
training data or tuning. Run the full-split command above before presenting
these models as a complete accuracy comparison.

### Learning curves

![Training and validation curves](outputs/benchmark/learning_curves.png)

### Test-set confusion matrices

![Model confusion matrices](outputs/benchmark/confusion_matrices.png)

### Example AlexNet errors

![Example AlexNet misclassifications](outputs/benchmark/misclassified_alexnet.png)

The measured run used Python 3.12.1, PyTorch 2.15.0+cpu,
torchvision 0.29.2+cpu, scikit-learn 1.9.1, matplotlib 3.11.2, and NumPy 2.5.5.

## Tests

The tests use small synthetic datasets and do not download CIFAR-10:

```powershell
python -m unittest discover -s tests -v
```

They verify model output shapes, deterministic data splitting and shuffling,
and creation of experiment artifacts and portable checkpoints.

## Limitations

The original AlexNet was designed for large ImageNet images and a much larger
classification task. This project intentionally changes its channels, kernel
sizes, pooling schedule, and classifier for CIFAR-10. Results should therefore
be described as an AlexNet-inspired CIFAR-10 adaptation, not as canonical
AlexNet results. A short training run is useful for comparing workflow and
resource costs, but should not be presented as a fully tuned benchmark.
