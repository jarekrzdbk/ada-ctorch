#!/usr/bin/env bash
set -euo pipefail

project_root=$(cd "$(dirname "$0")/.." && pwd)
commit=$(tr -d '[:space:]' < "$project_root/PYTORCH_COMMIT")
short_commit=${commit:0:11}
source_dir="$project_root/externals/pytorch"
build_dir="$source_dir/build"
venv_dir="$source_dir/.build-venv"
install_dir="$project_root/externals/install/pytorch/pytorch-main-commit-$short_commit"
jobs=${JOBS:-$(nproc)}

if [[ ! -d "$source_dir/.git" ]]; then
    git clone --recursive https://github.com/pytorch/pytorch.git "$source_dir"
fi

git -C "$source_dir" fetch origin "$commit"
git -C "$source_dir" checkout --detach "$commit"
git -C "$source_dir" submodule sync --recursive
git -C "$source_dir" submodule update --init --recursive

python3 -m venv "$venv_dir"
"$venv_dir/bin/pip" install --upgrade pip
"$venv_dir/bin/pip" install -r "$source_dir/requirements.txt"

cmake -S "$source_dir" -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$install_dir" \
    -DBUILD_PYTHON=OFF \
    -DBUILD_TEST=OFF \
    -DUSE_CUDA=OFF \
    -DUSE_DISTRIBUTED=OFF \
    -DPython_EXECUTABLE="$venv_dir/bin/python"

cmake --build "$build_dir" --parallel "$jobs"
cmake --install "$build_dir"

echo "Exact LibTorch commit $commit installed in $install_dir"
