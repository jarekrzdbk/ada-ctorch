#!/usr/bin/env bash
set -euo pipefail

project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
apptainer="$project_root/externals/install/apptainer/1.5.3/apptainer"
image="$project_root/apptainer/python-ubuntu.sif"
torch_lib="$project_root/externals/install/pytorch/pytorch-main-commit-393c8054edc/lib"
artifact_dir="$project_root/artifacts/apptainer-demo"

cd "$project_root"

usage() {
    cat <<'EOF'
Usage: tools/run_apptainer_examples.sh COMMAND [EPOCHS]

Commands:
  prepare          Clean-build all Ada programs inside Apptainer
  basics           Run tensors, model I/O, Conv1d, regression, table,
                   sensor, custom-image, and DCGAN demonstrations
  mnist [EPOCHS]   Train, evaluate, and predict an official MNIST PNG
                   (default: 1 epoch)
  fashion [EPOCHS] Train and test Fashion-MNIST (default: 1 epoch)
  dcgan [EPOCHS] [MAX_BATCHES]
                   Train a real MNIST DCGAN, save both models, then load the
                   generator and write a PNG (default: 1 epoch, all batches)
  all [EPOCHS]     Run basics, MNIST, and Fashion-MNIST; DCGAN is separate

Run "prepare" once before the other commands. Generated models and logs are
written under artifacts/apptainer-demo/.
EOF
}

if [[ ! -x "$apptainer" ]]; then
    echo "Apptainer is missing: $apptainer" >&2
    exit 1
fi
if [[ ! -f "$image" ]]; then
    echo "Apptainer image is missing: $image" >&2
    echo "See README.md for the image build command." >&2
    exit 1
fi

run_container() {
    "$apptainer" exec \
        --env "LD_LIBRARY_PATH=$torch_lib" \
        "$image" "$@"
}

section() {
    printf '\n===== %s =====\n' "$1"
}

require_text() {
    output=$1
    expected=$2
    description=$3
    if [[ "$output" != *"$expected"* ]]; then
        echo "FAILED: $description" >&2
        echo "Expected output containing: $expected" >&2
        exit 1
    fi
    echo "VERIFIED: $description"
}

require_container_build() {
    if [[ ! -x "$project_root/bin/mnist_predict" ]]; then
        echo "Programs are not built. Run '$0 prepare' first." >&2
        exit 1
    fi
    linkage=$(run_container ldd "$project_root/bin/mnist_predict" 2>&1 || true)
    if [[ "$linkage" != *"libjpeg.so.8"* ]]; then
        echo "The current bin/ programs were not built for this Ubuntu image." >&2
        echo "Run '$0 prepare' before running container examples." >&2
        exit 1
    fi
}

prepare() {
    section "Clean build inside Apptainer"
    "$apptainer" exec "$image" sh -c \
        'cp -n Makeconfig.example Makeconfig; make clean; make cpp -j"$(nproc)"; make'
    require_container_build
    echo "VERIFIED: all Ada examples built against the container libraries"
}

basics() {
    require_container_build
    mkdir -p "$artifact_dir"

    section "Tensor values"
    run_container "$project_root/bin/try_scalars"
    run_container "$project_root/bin/try_tensors"

    section "Classification loss"
    output=$(run_container "$project_root/bin/try_loss")
    printf '%s\n' "$output"
    require_text "$output" "NLL loss (lower is better)" \
        "NLL loss accepted three samples and their correct class labels"

    section "Official MNIST dataset reader"
    output=$(run_container "$project_root/bin/try_datasets")
    printf '%s\n' "$output"
    require_text "$output" "Test MNIST dataset size        =  10000" \
        "the Ada loader found 60,000 training and 10,000 test samples"

    section "Layer construction"
    run_container "$project_root/bin/try_layers"
    run_container "$project_root/bin/try_conv2d"
    echo "VERIFIED: Linear/Conv1d and Conv2d layers constructed successfully"

    section "Reusable model save/load"
    output=$(run_container "$project_root/bin/try_model_io" \
        "$artifact_dir/model-io.pt")
    printf '%s\n' "$output"
    require_text "$output" "round trip succeeded" \
        "saved and loaded parameters produce identical outputs"

    section "Conv1d sensor operation"
    output=$(run_container "$project_root/bin/try_conv1d_forward")
    printf '%s\n' "$output"
    require_text "$output" "Output shape:" "Conv1d produced an output tensor"

    section "Numeric regression"
    output=$(run_container "$project_root/bin/linear_regression" \
        "$artifact_dir/regression.pt")
    printf '%s\n' "$output"
    require_text "$output" "the exact answer is 14" \
        "the learned y=3x+2 relationship predicts approximately 14"

    section "Table classifier"
    output=$(run_container "$project_root/bin/table_classifier" \
        "$artifact_dir/table.pt")
    printf '%s\n' "$output"
    require_text "$output" "Correct rows: 200 / 200" \
        "all synthetic sensor-table rows were classified correctly"

    section "Conv1d sensor classifier"
    output=$(run_container "$project_root/bin/sensor_conv1d" \
        "$artifact_dir/sensor.pt")
    printf '%s\n' "$output"
    require_text "$output" "Correct sequences: 200 / 200" \
        "all smooth/vibration sequences were classified correctly"

    section "Generic custom-image dataset"
    output=$(run_container "$project_root/bin/custom_image_classifier" \
        "$artifact_dir/custom-image.pt")
    printf '%s\n' "$output"
    require_text "$output" "Accuracy: 40 / 40" \
        "the final custom 8x8 image test set was classified correctly"

    section "DCGAN building blocks"
    output=$(run_container "$project_root/bin/dcgan_components")
    printf '%s\n' "$output"
    require_text "$output" "DCGAN component training smoke test completed" \
        "generator and discriminator both completed training updates"
}

mnist() {
    epochs=${1:-1}
    require_container_build
    mkdir -p "$artifact_dir"
    if [[ ! -f "$project_root/data/t10k-images-idx3-ubyte" ]]; then
        "$project_root/tools/download_mnist.sh" "$project_root/data"
    fi

    section "Export real official MNIST images"
    run_container python3 "$project_root/tools/export_mnist_samples.py" \
        "$project_root/data" "$artifact_dir/mnist-images" --count 10

    section "Train the Ada port of the official LibTorch MNIST example"
    run_container "$project_root/bin/mnist" "$project_root/data" \
        "$artifact_dir/mnist-model.pt" "$epochs" | tee "$artifact_dir/mnist-train.log"
    [[ -s "$artifact_dir/mnist-model.pt" ]]
    echo "VERIFIED: trained parameters were saved to mnist-model.pt"

    section "Evaluate all 10,000 official test images"
    output=$(run_container "$project_root/bin/mnist_evaluate" \
        "$artifact_dir/mnist-model.pt" "$project_root/data" 10)
    printf '%s\n' "$output" | tee "$artifact_dir/mnist-evaluate.log"
    require_text "$output" "Correct:" \
        "evaluation printed predictions, a confusion matrix, and accuracy"

    section "Load the model and recognize an exported official test PNG"
    sample="$artifact_dir/mnist-images/mnist-test-00000-label-7.png"
    output=$(run_container "$project_root/bin/mnist_predict" \
        "$artifact_dir/mnist-model.pt" "$sample")
    printf '%s\n' "$output" | tee "$artifact_dir/mnist-predict.log"
    require_text "$output" "Predicted digit: 7" \
        "official MNIST test sample 0 has label 7 and Ada predicted 7"
}

fashion() {
    epochs=${1:-1}
    require_container_build
    mkdir -p "$artifact_dir"
    if [[ ! -f "$project_root/data/fashion/t10k-images-idx3-ubyte" ]]; then
        "$project_root/tools/download_fashion_mnist.sh" \
            "$project_root/data/fashion"
    fi

    section "Fashion-MNIST clothing classifier"
    output=$(run_container "$project_root/bin/fashion_mnist" \
        "$project_root/data/fashion" "$artifact_dir/fashion-model.pt" "$epochs")
    printf '%s\n' "$output" | tee "$artifact_dir/fashion-train.log"
    require_text "$output" "Saved trained model" \
        "Fashion-MNIST completed testing and saved its learned parameters"

    section "Export and classify an official Fashion-MNIST image"
    run_container python3 "$project_root/tools/export_mnist_samples.py" \
        "$project_root/data/fashion" "$artifact_dir/fashion-images" \
        --dataset-name fashion --count 10
    output=$(run_container "$project_root/bin/fashion_predict" \
        "$artifact_dir/fashion-model.pt" \
        "$artifact_dir/fashion-images/fashion-test-00000-label-9.png")
    printf '%s\n' "$output" | tee "$artifact_dir/fashion-predict.log"
    require_text "$output" "Predicted class: 9 (Ankle boot)" \
        "the saved Fashion model classified official test sample 0"
}

dcgan() {
    epochs=${1:-1}
    max_batches=${2:-0}
    require_container_build
    mkdir -p "$artifact_dir/dcgan"
    if [[ ! -f "$project_root/data/train-images-idx3-ubyte" ]]; then
        "$project_root/tools/download_mnist.sh" "$project_root/data"
    fi

    section "Train DCGAN on actual MNIST images"
    run_container "$project_root/bin/dcgan_mnist" \
        "$project_root/data" \
        "$artifact_dir/dcgan/generator.pt" \
        "$artifact_dir/dcgan/discriminator.pt" \
        "$artifact_dir/dcgan/training-preview.png" \
        "$epochs" "$max_batches"

    section "Load saved generator and create new images"
    output=$(run_container "$project_root/bin/dcgan_generate" \
        "$artifact_dir/dcgan/generator.pt" \
        "$artifact_dir/dcgan/generated-seed-42.png" 16 42)
    printf '%s\n' "$output"
    require_text "$output" "Tensor shape: [ 16, 1, 28, 28]" \
        "the reloaded generator wrote 16 new images to a PNG grid"
    [[ -s "$artifact_dir/dcgan/training-preview.png" ]]
    [[ -s "$artifact_dir/dcgan/generated-seed-42.png" ]]
    echo "VERIFIED: DCGAN models and PNG files were saved"
}

command=${1:-}
case "$command" in
    prepare)
        prepare
        ;;
    basics)
        basics
        ;;
    mnist)
        mnist "${2:-1}"
        ;;
    fashion)
        fashion "${2:-1}"
        ;;
    dcgan)
        dcgan "${2:-1}" "${3:-0}"
        ;;
    all)
        basics
        mnist "${2:-1}"
        fashion "${2:-1}"
        ;;
    -h|--help|help|"")
        usage
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac
