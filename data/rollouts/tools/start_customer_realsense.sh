#!/usr/bin/env bash
# Launch the external Intel RealSense D435i in a dedicated RGB-only Docker
# container on ROS_DOMAIN_ID=6 for high-quality "Customer Clip" recording.
#
# Automatically selects:
#   - 1920x1080 @ 30 Hz when connected over USB 3.x
#   - 1280x720  @ 15 Hz when connected over USB 2.0 (480M)
#
# Zero interference with ZED 2i / Orbbec Gemini 305:
#   - Separate ROS namespace (/customer_cam/customer_cam/color/image_raw)
#   - Depth, IR1, IR2, IMU disabled (RGB-only)
set -euo pipefail

CONTAINER_NAME="${CUSTOMER_CAM_CONTAINER:-customer_realsense}"
IMAGE_NAME="${CUSTOMER_CAM_IMAGE:-docker-realsense_435i_multi}"
ROS_DOMAIN="${ROS_DOMAIN_ID:-6}"
PROFILE_OVERRIDE="${CUSTOMER_CAM_PROFILE:-}"

# Remove any stopped/stale container with the same name
if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  if docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
    echo "[customer_cam] Container '${CONTAINER_NAME}' already running."
    exit 0
  fi
  docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
fi

# Auto-detect best smooth RGB profile (USB 3 -> 1920x1080@30, USB 2 -> 1280x720@15)
if [[ -n "${PROFILE_OVERRIDE}" ]]; then
  PROFILE="${PROFILE_OVERRIDE}"
else
  ENUM_OUT="$(docker run --rm --privileged "${IMAGE_NAME}" bash -c 'rs-enumerate-devices 2>/dev/null' || true)"
  if echo "${ENUM_OUT}" | grep -qE "Color[[:space:]]+1920x1080.*(30|20|15) Hz"; then
    if echo "${ENUM_OUT}" | grep -qE "Color[[:space:]]+1920x1080.*30 Hz"; then
      PROFILE="1920,1080,30"
    else
      PROFILE="1920,1080,15"
    fi
  elif echo "${ENUM_OUT}" | grep -qE "Color[[:space:]]+1280x720.*30 Hz"; then
    PROFILE="1280,720,30"
  elif echo "${ENUM_OUT}" | grep -qE "Color[[:space:]]+1280x720.*15"; then
    PROFILE="1280,720,15"
  else
    PROFILE="640,480,30"
  fi
fi

echo "[customer_cam] Starting '${CONTAINER_NAME}' (domain=${ROS_DOMAIN}, profile=${PROFILE}, RGB-only)..."
docker run -d --rm \
  --name "${CONTAINER_NAME}" \
  --privileged \
  --network host \
  -e ROS_DOMAIN_ID="${ROS_DOMAIN}" \
  -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  -e CYCLONEDDS_URI=file:///tmp/cyclonedds.xml \
  "${IMAGE_NAME}" \
  bash -c "cat <<'EOF' > /tmp/cyclonedds.xml
<?xml version=\"1.0\" encoding=\"UTF-8\" ?>
<CycloneDDS xmlns=\"https://cdds.io/config\">
  <Domain id=\"any\">
    <General>
      <Interfaces><NetworkInterface name=\"lo\"/></Interfaces>
      <AllowMulticast>false</AllowMulticast>
      <MaxMessageSize>65500B</MaxMessageSize>
    </General>
    <Discovery><MaxAutoParticipantIndex>60</MaxAutoParticipantIndex></Discovery>
    <Internal><Watermarks><WhcHigh>500kB</WhcHigh></Watermarks></Internal>
  </Domain>
</CycloneDDS>
EOF
source /opt/ros/jazzy/setup.bash && ros2 launch realsense2_camera rs_launch.py \
    camera_namespace:=customer_cam \
    camera_name:=customer_cam \
    rgb_camera.color_profile:=${PROFILE} \
    enable_color:=true \
    enable_depth:=false \
    enable_infra1:=false \
    enable_infra2:=false \
    enable_gyro:=false \
    enable_accel:=false \
    enable_rgbd:=false \
    align_depth.enable:=false \
    enable_sync:=false \
    initial_reset:=false"

echo "[customer_cam] Started '${CONTAINER_NAME}' -> /customer_cam/customer_cam/color/image_raw (${PROFILE})"
