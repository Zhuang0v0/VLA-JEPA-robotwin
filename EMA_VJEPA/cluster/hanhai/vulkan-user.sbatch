#!/usr/bin/env bash
#SBATCH --job-name=vrw-vulkan-user
#SBATCH --account=zhuangxy
#SBATCH --partition=test
#SBATCH --qos=qos_test
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/vulkan-%j.out
#SBATCH --error=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/vulkan-%j.err
set -Eeuo pipefail
ROOT=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training
mkdir -p "$ROOT/system-debs" "$ROOT/sysroot"
cd "$ROOT/system-debs"
apt-get download libvulkan1
for package in libvulkan1_*.deb; do dpkg-deb -x "$package" "$ROOT/sysroot"; done
test -f "$ROOT/sysroot/usr/lib/x86_64-linux-gnu/libvulkan.so.1"
sha256sum libvulkan1_*.deb > "$ROOT/sysroot/vulkan-package.sha256"
