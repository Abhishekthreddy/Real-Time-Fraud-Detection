#!/usr/bin/env bash
# Push the project images to Docker Hub, retrying on transient upload failures.
#
# Large layers occasionally die mid-upload ("use of closed network connection").
# docker push resumes by layer, so a retry re-uses everything already stored.
#
# Usage:  docker login && ./scripts/push_images.sh [version]
set -u

NAMESPACE="${DOCKER_NAMESPACE:-abhishekth741}"
VERSION="${1:-2.0.1}"
ATTEMPTS="${ATTEMPTS:-5}"

IMAGES=(
  "${NAMESPACE}/fraud-api:${VERSION}"
  "${NAMESPACE}/fraud-api:latest"
  "${NAMESPACE}/fraud-flink-consumer:${VERSION}"
  "${NAMESPACE}/fraud-flink-consumer:latest"
)

failed=0
for img in "${IMAGES[@]}"; do
  echo "==> ${img}"
  for attempt in $(seq 1 "${ATTEMPTS}"); do
    if docker push "${img}"; then
      echo "    pushed (attempt ${attempt})"
      break
    fi
    if [ "${attempt}" -eq "${ATTEMPTS}" ]; then
      echo "    FAILED after ${ATTEMPTS} attempts"
      failed=1
    else
      echo "    attempt ${attempt} failed, retrying in $((attempt * 10))s..."
      sleep $((attempt * 10))
    fi
  done
done

exit "${failed}"
