#!/usr/bin/env bash
# Download the ELPV dataset at the exact commit used in this project.
set -euo pipefail
COMMIT=93e82ae507c36b3f2c8227eade8b792fcbefcca6
if [ ! -d elpv-dataset ]; then
  git clone https://github.com/zae-bayern/elpv-dataset.git
fi
git -C elpv-dataset checkout -q "$COMMIT"
echo "ELPV dataset ready at commit $COMMIT"
