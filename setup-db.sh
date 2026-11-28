#!/bin/bash
# Einmalige Einrichtung der Preis-API im vorhandenen willhaben-Postgres (Variante 1).
#
#   bash setup-db.sh              Rolle preis_app + Datenbank preis anlegen (mehrfach ausführbar)
#   bash setup-db.sh --indexes    zusätzlich die Suchindizes in der willhaben-DB anlegen (dauert, läuft im Hintergrund weiter)
#
# Voraussetzungen: make-secrets.sh wurde ausgeführt; WILLHABEN_DIR zeigt auf den willhaben-Projektordner
# (Standard ../willhaben). Der willhaben-Stack läuft (docker compose -p willhaben ps -> db healthy).
set -euo pipefail
cd "$(dirname "$0")"
WILLHABEN_DIR="${WILLHABEN_DIR:-../willhaben}"
PW_FILE="secrets/db_preis_password.txt"

[ -s "$PW_FILE" ] || { echo "Fehlt: $PW_FILE – zuerst: bash make-secrets.sh"; exit 1; }
[ -f "$WILLHABEN_DIR/docker-compose.yml" ] || { echo "willhaben-Projekt nicht gefunden: $WILLHABEN_DIR (WILLHABEN_DIR setzen)"; exit 1; }

psql_wh() { docker compose -f "$WILLHABEN_DIR/docker-compose.yml" -p willhaben exec -T db psql -v ON_ERROR_STOP=1 -U postgres "$@"; }

echo "== Rolle preis_app und Datenbank preis =="
psql_wh -d postgres -v preis_pw="$(< "$PW_FILE")" -f - < sql/create_preis_db.sql
echo "OK"

if [ "${1:-}" = "--indexes" ]; then
  echo "== Platz auf dem Server =="
  df -h "$WILLHABEN_DIR" | tail -1
  psql_wh -d willhaben -c "SELECT pg_size_pretty(pg_total_relation_size('ads')) AS groesse_ads;"
  read -r -p "Indizes jetzt anlegen? Dauert je nach Größe 20–120 Minuten. [j/N] " a
  [ "$a" = "j" ] || { echo "abgebrochen"; exit 0; }
  echo "== Indizes (CONCURRENTLY, der Scraper läuft weiter) – Ausgabe in indexes.log =="
  nohup bash -c "docker compose -f '$WILLHABEN_DIR/docker-compose.yml' -p willhaben exec -T db \
      psql -v ON_ERROR_STOP=1 -U postgres -d willhaben -f - < sql/willhaben_indexes.sql" > indexes.log 2>&1 &
  echo "Läuft im Hintergrund (PID $!). Fortschritt: tail -f indexes.log"
  echo "Stand in Postgres: docker compose -p willhaben exec db psql -U postgres -d willhaben -c \"SELECT phase, blocks_done, blocks_total FROM pg_stat_progress_create_index;\""
fi
