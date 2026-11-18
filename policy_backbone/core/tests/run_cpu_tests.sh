#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
g++ -std=c++17 -O1 -g -Wall -Wextra -Werror -DPB_FAKE_CUDA \
  backbone.cpp tests/test_core.cpp -pthread -o tests/test_core
./tests/test_core
g++ -std=c++17 -O1 -g -Wall -Wextra -Werror -DPB_FAKE_CUDA -fPIC -shared \
  backbone.cpp -pthread -o tests/libpolicy_backbone_fake.so
python3 tests/test_runtime.py
