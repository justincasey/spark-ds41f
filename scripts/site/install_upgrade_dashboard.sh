#!/usr/bin/env bash
# Install the read-only upgrade dashboard on the head as a systemd service.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
DEST=$HOME/.local/share/spark-ds41f
UNIT=/etc/systemd/system/spark-upgrade-dashboard.service

install -d "$DEST"
install -m 0755 "$ROOT/scripts/site/upgrade_dashboard.py" "$DEST/upgrade_dashboard.py"
sudo install -m 0644 "$ROOT/scripts/site/spark-upgrade-dashboard.service" "$UNIT"
sudo systemctl daemon-reload
sudo systemctl enable spark-upgrade-dashboard.service
sudo systemctl restart spark-upgrade-dashboard.service
sudo systemctl --no-pager --lines=8 --full status spark-upgrade-dashboard.service
echo "Dashboard: http://$(hostname -I | awk '{print $1}'):8090/"
