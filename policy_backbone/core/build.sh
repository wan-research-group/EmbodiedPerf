#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
CUDA_ROOT=${POLICY_BACKBONE_CUDA_ROOT:-/usr/local/cuda}
g++ -std=c++17 -O3 -DNDEBUG -fPIC -shared -Wall -Wextra -Werror \
  -I"$CUDA_ROOT/include" backbone.cpp -L"$CUDA_ROOT/lib64" \
  -Wl,-rpath,"$CUDA_ROOT/lib64" -lcudart -lcuda -pthread -o libpolicy_backbone.so
