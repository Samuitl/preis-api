#!/bin/bash
# Legt die Secret-Dateien der Preis-API an (nur fehlende, vorhandene bleiben unverändert).
#   secrets/db_preis_password.txt   Passwort der Rolle preis_app (Datenbank preis)
#   secrets/api_token.txt           Bearer-Token: denselben Wert im Kopf als Secret hinterlegen
#   secrets/callback_secret.txt     HMAC-Secret für X-Signature: denselben Wert im Kopf hinterlegen
#   secrets/llm_headers.txt         optional: Header für einen Reverse-Proxy vor dem LLM (Pangolin), sonst leer
# Das Passwort der Rolle willhaben_api wird direkt aus dem willhaben-Projekt gelesen (WILLHABEN_DIR).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p secrets
chmod 700 secrets
for name in db_preis_password api_token callback_secret; do
  f="secrets/$name.txt"
  if [ -s "$f" ]; then
    echo "vorhanden: $f"
  else
    (umask 077; head -c 32 /dev/urandom | base64 | tr -d '/+=\n' | head -c 40 > "$f")
    echo "angelegt:  $f"
  fi
done
# optionale Header für einen Reverse-Proxy vor dem LLM (z. B. Pangolin); leer = keine Header
if [ ! -e secrets/llm_headers.txt ]; then
  printf '# Eine Zeile je Header: Name: Wert   (leer lassen, wenn der LLM-Server direkt erreichbar ist)\n' > secrets/llm_headers.txt
  echo "angelegt:  secrets/llm_headers.txt (leer, optional)"
fi
WILLHABEN_DIR="${WILLHABEN_DIR:-../willhaben}"
[ -s "$WILLHABEN_DIR/secrets/db_api_password.txt" ] \
  && echo "gefunden:  $WILLHABEN_DIR/secrets/db_api_password.txt (Rolle willhaben_api)" \
  || echo "WARNUNG: $WILLHABEN_DIR/secrets/db_api_password.txt fehlt – WILLHABEN_DIR setzen"
# Container laufen als uid 10001 und müssen die Dateien lesen können
chmod 644 secrets/*.txt
