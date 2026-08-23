#!/usr/bin/env bash
set -euo pipefail

destination=${1:-data/fashion}
base_url=https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion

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

download train-images-idx3-ubyte 8d4fb7e6c68d591d4c3dfef9ec88bf0d
download train-labels-idx1-ubyte 25c81989df183df01b3e8a0aad5dffbe
download t10k-images-idx3-ubyte bef4ecab320f06d8554ea6380940ec79
download t10k-labels-idx1-ubyte bb300cfdad3c16e7a12a480ee83cd310

echo "Fashion-MNIST is ready in $destination"
