#!/usr/bin/env bash
set -euo pipefail

destination=${1:-data}
base_url=https://ossci-datasets.s3.amazonaws.com/mnist

mkdir -p "$destination"

download() {
    file=$1
    expected_md5=$2
    archive="$destination/$file.gz"
    output="$destination/$file"

    if [[ ! -f "$archive" ]]; then
        curl -fL --retry 3 -o "$archive" "$base_url/$file.gz"
    fi

    actual_md5=$(md5sum "$archive" | awk '{print $1}')
    if [[ "$actual_md5" != "$expected_md5" ]]; then
        echo "Checksum mismatch for $archive" >&2
        echo "expected: $expected_md5" >&2
        echo "actual:   $actual_md5" >&2
        exit 1
    fi

    gzip -dc "$archive" > "$output.tmp"
    mv "$output.tmp" "$output"
}

download train-images-idx3-ubyte f68b3c2dcbeaaa9fbdd348bbdeb94873
download train-labels-idx1-ubyte d53e105ee54ea40749a09fcbcd1e9432
download t10k-images-idx3-ubyte 9fb629c4189551a2d022fa330f9573f3
download t10k-labels-idx1-ubyte ec29112dd5afa0611ce80d1b7f02629c

echo "MNIST is ready in $destination"
