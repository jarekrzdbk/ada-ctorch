# Ada/LibTorch examples in Apptainer

This guide shows what can be run now, where the data comes from, what each
program does, and how to decide whether its result is correct.

## What is an official PyTorch port?

The strongest equivalence example in this repository is `mnist`. It is an Ada
port of the official
[PyTorch C++ frontend MNIST example](https://github.com/pytorch/examples/blob/main/cpp/mnist/mnist.cpp),
not merely a different classifier trained on MNIST.

Both versions use:

| Part | Official C++ example and Ada version |
|---|---|
| Input | grayscale tensors shaped `[batch, 1, 28, 28]` |
| Normalization | mean `0.1307`, standard deviation `0.3081` |
| Network | Conv2d 1→10, Conv2d 10→20, Linear 320→50, Linear 50→10 |
| Operations | ReLU, max pooling, dropout, log-softmax, NLL loss |
| Training batch | 64 images |
| Test batch | 1,000 images |
| Optimizer | SGD, learning rate 0.01, momentum 0.5 |
| Default training | 10 epochs |

The official Python MNIST example has evolved to a somewhat larger network,
but both it and this Ada port use the same `torch` tensor, layer, loss, and
dataset concepts. The reference above is the exact C++ counterpart of the Ada
architecture.

`dcgan_mnist` is a compact 28×28 adaptation of the generator/discriminator
training pattern from the official
[PyTorch DCGAN example](https://github.com/pytorch/examples/tree/main/dcgan).
It trains on actual MNIST images, saves both networks, and writes generated PNG
grids. It is not a layer-for-layer port of the official 64×64 program.
`dcgan_components` remains the very short synthetic binding smoke test.

Fashion-MNIST is an Ada dataset adaptation, not a program copied from
`pytorch/examples`. It uses the official Fashion-MNIST data in the same IDX
format and demonstrates reusing an image architecture for a new classification
problem.

## One-time Apptainer preparation

From the repository root:

```bash
cd /media/jaro/EXTSSD/projects/ada-ctorch
./tools/run_apptainer_examples.sh prepare
```

This clean-builds every C++ binding and Ada program inside
`apptainer/python-ubuntu.sif`. The clean build matters because host and
container versions of libraries such as `libjpeg` can have different ABIs.

If the image itself does not exist, build it first:

```bash
APPT="$PWD/externals/install/apptainer/1.5.3/apptainer"
"$APPT" build --ignore-subuid --force \
  apptainer/python-ubuntu.sif apptainer/python-ubuntu.def
```

Use the automated runner after preparation:

```bash
./tools/run_apptainer_examples.sh basics
./tools/run_apptainer_examples.sh mnist 1
./tools/run_apptainer_examples.sh fashion 1
```

Or run all three groups:

```bash
./tools/run_apptainer_examples.sh all 1
```

Every automated check prints `VERIFIED:` or exits with a nonzero status. Models,
exported images, and logs are placed in `artifacts/apptainer-demo/`.

## Official MNIST data and real PNG examples

Download and checksum the same IDX data consumed by PyTorch's MNIST dataset:

```bash
./tools/download_mnist.sh data
```

PyTorch documents MNIST as returning an `(image, target)` pair, where `target`
is the correct digit label. See the official
[Torchvision MNIST documentation](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html).

The dataset itself does not contain PNG files. It contains pixels in IDX files.
Export the first ten official test samples as real PNGs without Pillow or any
other Python package:

```bash
APPT="$PWD/externals/install/apptainer/1.5.3/apptainer"
IMAGE="$PWD/apptainer/python-ubuntu.sif"

"$APPT" exec "$IMAGE" python3 tools/export_mnist_samples.py \
  data data/examples/mnist --count 10
```

The resulting manifest begins with:

```text
index   label   file
0       7       mnist-test-00000-label-7.png
1       2       mnist-test-00001-label-2.png
2       1       mnist-test-00002-label-1.png
```

These are not invented drawings. Their pixels and labels are read directly
from `t10k-images-idx3-ubyte` and `t10k-labels-idx1-ubyte`.

## MNIST: train, evaluate, then predict a PNG

The complete automated demonstration is:

```bash
./tools/run_apptainer_examples.sh mnist 1
```

It performs four separate checks:

1. Exports ten official test images to PNG.
2. Trains the official-style Ada network and saves `mnist-model.pt`.
3. Reloads it and evaluates all 10,000 official test images.
4. Reloads it in the separate predictor and recognizes sample zero, whose
   official label is 7.

The verified one-epoch result on this machine was:

```text
Test set: Average loss: 0.2111 | Accuracy: 9346 / 10000  0.9346
Accuracy: 93.46%
Predicted digit: 7
Confidence: 99.64%
```

The exact loss can vary only if code, settings, or random initialization are
changed. The important checks are that loss decreases, accuracy is much higher
than random guessing (10%), the model file is created, and the known image is
reported as 7. Ten epochs normally raises test accuracy to roughly 98%:

```bash
./tools/run_apptainer_examples.sh mnist 10
```

To run each stage manually inside Apptainer:

```bash
APPT="$PWD/externals/install/apptainer/1.5.3/apptainer"
IMAGE="$PWD/apptainer/python-ubuntu.sif"
TORCH_LIB="$PWD/externals/install/pytorch/pytorch-main-commit-393c8054edc/lib"

"$APPT" exec --env "LD_LIBRARY_PATH=$TORCH_LIB" "$IMAGE" \
  ./bin/mnist data artifacts/my-mnist.pt 1

"$APPT" exec --env "LD_LIBRARY_PATH=$TORCH_LIB" "$IMAGE" \
  ./bin/mnist_evaluate artifacts/my-mnist.pt data 10

"$APPT" exec --env "LD_LIBRARY_PATH=$TORCH_LIB" "$IMAGE" \
  ./bin/mnist_predict artifacts/my-mnist.pt \
  data/examples/mnist/mnist-test-00000-label-7.png
```

`mnist_evaluate` prints `expected -> predicted` pairs and a confusion matrix.
Rows are correct labels, columns are predictions, and values outside the
diagonal are mistakes.

## Fashion-MNIST: clothing classification

Run:

```bash
./tools/run_apptainer_examples.sh fashion 1
```

The program classifies T-shirt/top, trouser, pullover, dress, coat, sandal,
shirt, sneaker, bag, and ankle boot. A verified one-epoch result was:

```text
Test set: Average loss: 0.6548 | Accuracy: 7413 / 10000  0.7413
Saved trained model to ".../fashion-model.pt".
```

Random guessing would be about 10%. Approximately 74% after one epoch confirms
that the model is learning; more epochs should improve it.

Export actual Fashion-MNIST test records and use the saved model in a separate
predictor:

```bash
"$APPT" exec "$IMAGE" python3 tools/export_mnist_samples.py \
  data/fashion artifacts/fashion-images --dataset-name fashion --count 10

"$APPT" exec --env "LD_LIBRARY_PATH=$TORCH_LIB" "$IMAGE" \
  ./bin/fashion_predict artifacts/apptainer-demo/fashion-model.pt \
  artifacts/fashion-images/fashion-test-00000-label-9.png
```

Verified result:

```text
Predicted class: 9 (Ankle boot)
```

The predictor expects the simple centered, grayscale appearance of
Fashion-MNIST. A normal color photograph with a complex background is outside
this small model's training distribution and may be classified incorrectly.

## DCGAN: create new digit-like images

DCGAN means **Deep Convolutional Generative Adversarial Network**. It is a
generative model: a program that creates images. The generator acts like an
image-making student; the discriminator acts like a critic that studies real
MNIST images and tells the generator when its output looks fake. They improve
by competing. This is used to generate new samples, not to classify an input
image.

The repository already contains a trained generator. Use it immediately with:

```bash
"$APPT" exec --env "LD_LIBRARY_PATH=$TORCH_LIB" "$IMAGE" \
  ./bin/dcgan_generate artifacts/apptainer-demo/dcgan/generator.pt \
  artifacts/apptainer-demo/dcgan/my-generated.png 16 123
```

This creates `my-generated.png`, containing 16 newly generated digit-like
images. The generator model is the useful output after training. The saved
discriminator is the training critic; normal image generation does not need it.

To train your own copy on all MNIST batches for one epoch and save reusable
models:

```bash
mkdir -p artifacts/dcgan

"$APPT" exec --env "LD_LIBRARY_PATH=$TORCH_LIB" "$IMAGE" \
  ./bin/dcgan_mnist data \
  artifacts/dcgan/generator.pt \
  artifacts/dcgan/discriminator.pt \
  artifacts/dcgan/training-preview.png \
  1
```

The arguments are data directory, generator archive, discriminator archive,
preview PNG, and epoch count. An optional final argument limits batches for a
quick plumbing test; for example, `1 5` uses only five batches and will produce
noise rather than recognizable digits.

Load the saved generator in a different process and create 16 new images:

```bash
"$APPT" exec --env "LD_LIBRARY_PATH=$TORCH_LIB" "$IMAGE" \
  ./bin/dcgan_generate artifacts/dcgan/generator.pt \
  artifacts/dcgan/generated.png 16 42
```

Here `16` is the number of images and `42` is the random seed. Changing the seed
creates different samples. Expected output:

```text
Generated 16 images.
Saved PNG grid: artifacts/dcgan/generated.png
Tensor shape: [16, 1, 28, 28]
```

GAN quality is judged visually and needs substantially more training than a
five-batch functionality test. This model is unconditional, so it generates a
mixture of digit-like images and cannot be told to generate a particular digit.

## Examples requiring no downloaded data

Run all examples in this section with:

```bash
./tools/run_apptainer_examples.sh basics
```

| Program | What it does | Verified result / meaning |
|---|---|---|
| `try_scalars` | Creates zero-dimensional tensors holding 3.14 and 42 | Prints both values; exit 0 is success |
| `try_tensors` | Creates a random `[2,3,4]` tensor | Prints its shape, strides, and 24 values |
| `try_loss` | Applies log-softmax and NLL loss to three four-class predictions | Prints a scalar loss around `0.347`; lower means better predictions |
| `try_datasets` | Opens the official MNIST IDX files with Ada | Prints 60,000 training and 10,000 test samples |
| `try_layers` | Constructs Linear and Conv1d objects | No output; exit 0 means construction succeeded |
| `try_conv2d` | Constructs Conv2d objects | No output; exit 0 means construction succeeded |
| `try_model_io` | Saves a model, loads it into a new model, and compares outputs | All ten output values must match |
| `try_conv1d_forward` | Slides learned 1D filters over eight sensor values | Shape changes from `[1,1,8]` to `[1,2,6]` |
| `linear_regression` | Learns `y = 3x + 2` | For x=4 it predicts about `13.9997`; exact value is 14 |
| `table_classifier` | Learns normal/fault labels from temperature, vibration, pressure | Verified `200 / 200` rows correct |
| `sensor_conv1d` | Learns smooth versus rapidly vibrating sequences | Verified `200 / 200` sequences correct |
| `custom_image_classifier` | Trains configurable Conv2d on generated 8×8 line images | Verified `40 / 40` test images correct |
| `dcgan_components` | Performs five generator/discriminator updates | Prints `[4,1,8,8]` generated batch and completion message |

The longer real-data `dcgan_mnist`/`dcgan_generate` workflow is described in
the preceding section and is intentionally not part of `basics`.

Individual programs can also be run manually. For example:

```bash
"$APPT" exec --env "LD_LIBRARY_PATH=$TORCH_LIB" "$IMAGE" \
  ./bin/linear_regression artifacts/regression.pt

"$APPT" exec --env "LD_LIBRARY_PATH=$TORCH_LIB" "$IMAGE" \
  ./bin/sensor_conv1d artifacts/sensor.pt

"$APPT" exec --env "LD_LIBRARY_PATH=$TORCH_LIB" "$IMAGE" \
  ./bin/dcgan_components
```

## What this demonstrates

The examples show that Ada can use the same LibTorch engine and the same
tensor/layer concepts as Python or C++ PyTorch:

- official image data can be loaded and normalized in Ada;
- official network designs can be expressed as registered Ada module types;
- forward passes, automatic differentiation, losses, SGD, and Adam work;
- learned parameters can be saved and loaded by another Ada process;
- real PNG/JPEG files can be converted into input tensors for inference;
- the same binding supports images, table rows, sensor sequences, regression,
  and generator/discriminator networks.

This does not yet mean every program in `pytorch/examples` can be translated
unchanged. Examples requiring LSTM/GRU, Transformer, distributed training,
audio, or torchvision image-folder transforms need additional bindings first.
The examples above are the capabilities that are implemented and verified now.
