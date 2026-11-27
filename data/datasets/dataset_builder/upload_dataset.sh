#!/usr/bin/env bash
# Usage: upload_dataset.sh <dataset_name> [--replace]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$HERE/../configs/dataset_server.env"

# Load defaults from dataset_server.env if present
if [[ -f "$ENV_FILE" ]]; then
  # shellcheck source=/dev/null
  set -a
  source "$ENV_FILE"
  set +a
fi

NAME="${1:?usage: upload_dataset.sh <dataset_name> [--replace]}"
REPLACE="${2:-${DATASET_SERVER_REPLACE:-true}}"
SERVER="${SERVER:-${DATASET_SERVER:-local}}"
SERVER_USER="${SERVER_USER:-${DATASET_SERVER_USER:-dataset_server}}"
KEY="${SSH_KEY:-${DATASET_SERVER_KEY:-$HOME/.ssh/prehensio_upload}}"
ROOT="${REMOTE_ROOT:-${DATASET_SERVER_ROOT:-/mnt/nas/execution/$(hostname)}}"
PORT="${VIEWER_PORT:-${DATASET_SERVER_VIEWER_PORT:-8080}}"

# Expand ~ if key starts with it
KEY="${KEY/#\~/$HOME}"

[[ "$NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$ ]] || { echo "Ungültiger Name: $NAME" >&2; exit 2; }

# Locate local dataset
SRC=""
for cand in "$HERE/../lerobot_datasets/$NAME" "/ros2_ws/data/lerobot_datasets/$NAME" "$NAME"; do
  if [[ -f "$cand/meta/info.json" ]]; then
    SRC="$(cd "$cand" && pwd)"
    break
  fi
done

[[ -n "$SRC" ]] || { echo "Kein LeRobot-Dataset gefunden für: $NAME" >&2; exit 2; }

if [[ -z "$SERVER" || "$SERVER" == "local" ]]; then
  echo "==> Syncing LeRobot dataset '$NAME' to local/NAS path $ROOT..."
  PARENT="$(dirname "$ROOT")"
  [[ -d "$PARENT" ]] || { echo "Fehler: Mount-Verzeichnis $PARENT existiert nicht." >&2; exit 1; }
  if [[ "$ROOT" == /mnt/* && "${DATASET_SERVER_REQUIRE_MOUNT:-true}" != "false" ]]; then
    ls "$PARENT" >/dev/null 2>&1 || true
    if ! findmnt -n -o FSTYPE --target "$PARENT" 2>/dev/null | grep -qiE '^(cifs|smb3)$'; then
      echo "Fehler: $PARENT ist kein aktiver CIFS/SMB-Mount — Abbruch, um nicht auf lokale Platte zu schreiben." >&2
      exit 1
    fi
  fi
  mkdir -p "$ROOT"

  if [[ -e "$ROOT/datasets/$NAME" ]]; then
    if [[ "$REPLACE" != "--replace" && "$REPLACE" != "true" ]]; then
      echo "datasets/$NAME existiert schon unter $ROOT. Verwende --replace zum Überschreiben (Backup)." >&2
      exit 1
    fi
  fi

  PARTIAL="$ROOT/incoming_builds/.partial/$NAME"
  rm -rf "$PARTIAL"
  mkdir -p "$PARTIAL"

  rsync -rtv --partial --delete --no-perms --no-owner --no-group --omit-dir-times "$SRC/" "$PARTIAL/"

  DIFF="$(rsync -rnc --itemize-changes --no-perms --no-owner --no-group --no-times --omit-dir-times "$SRC/" "$PARTIAL/")"
  [[ -z "$DIFF" ]] || { echo "Prüfsumme weicht ab:" >&2; echo "$DIFF" >&2; exit 3; }

  if [[ -e "$ROOT/datasets/$NAME" ]]; then
    STAMP="$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$ROOT/datasets_replaced"
    mv "$ROOT/datasets/$NAME" "$ROOT/datasets_replaced/$NAME.$STAMP"
    echo "Altes Dataset gesichert nach: datasets_replaced/$NAME.$STAMP"
  fi

  mkdir -p "$ROOT/datasets"
  mv "$PARTIAL" "$ROOT/datasets/$NAME"
  echo "OK: $NAME liegt unter $ROOT/datasets/$NAME"
  exit 0
fi

# Leserechte für rsync und Viewer sicherstellen (SSH-Modus)
chmod -R a+rX "$SRC" 2>/dev/null || true

SSH_OPTS=(-i "$KEY" -o BatchMode=yes -o ConnectTimeout=10)
SSH=(ssh "${SSH_OPTS[@]}")
REMOTE="$SERVER_USER@$SERVER"

echo "==> Pushing dataset '$NAME' to $SERVER..."

if ! "${SSH[@]}" "$REMOTE" "test -d '$ROOT'"; then
  echo "Fehler: Kann $REMOTE nicht erreichen oder $ROOT existiert nicht." >&2
  exit 1
fi

if "${SSH[@]}" "$REMOTE" "test -e '$ROOT/datasets/$NAME'"; then
  if [[ "$REPLACE" != "--replace" && "$REPLACE" != "true" ]]; then
    echo "datasets/$NAME existiert schon auf dem Server. Verwende --replace zum Überschreiben (Backup)." >&2
    exit 1
  fi
  STAMP="$(date +%Y%m%d_%H%M%S)"
  "${SSH[@]}" "$REMOTE" "mkdir -p '$ROOT/datasets_replaced' && mv '$ROOT/datasets/$NAME' '$ROOT/datasets_replaced/$NAME.$STAMP'"
  echo "Altes Dataset gesichert nach: datasets_replaced/$NAME.$STAMP"
fi

"${SSH[@]}" "$REMOTE" "rm -rf '$ROOT/incoming_builds/$NAME'"
rsync -avz --partial --mkpath -e "ssh -i $KEY -o BatchMode=yes" \
  "$SRC/" "$REMOTE:$ROOT/incoming_builds/$NAME/"

# Prüfsummen-Vergleich: jede Zeile ist ein Unterschied
DIFF="$(rsync -anc --itemize-changes -e "ssh -i $KEY -o BatchMode=yes" \
  "$SRC/" "$REMOTE:$ROOT/incoming_builds/$NAME/")"
[[ -z "$DIFF" ]] || { echo "Prüfsumme weicht ab:" >&2; echo "$DIFF" >&2; exit 3; }

"${SSH[@]}" "$REMOTE" "mkdir -p '$ROOT/datasets' && mv '$ROOT/incoming_builds/$NAME' '$ROOT/datasets/$NAME'"
echo "OK: $NAME liegt auf $SERVER unter $ROOT/datasets/$NAME"
echo "Viewer URL: http://$SERVER:$PORT/prehensio/$NAME/episode_0"
