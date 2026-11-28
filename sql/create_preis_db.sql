-- Legt Rolle preis_app und Datenbank preis im vorhandenen willhaben-Postgres an (Variante 1).
-- Wird von setup-db.sh mit  psql -v preis_pw=… -f -  ausgeführt (als Benutzer postgres).
-- Mehrfach ausführbar: vorhandene Rolle/Datenbank bleiben, das Passwort wird neu gesetzt.

SELECT 'CREATE ROLE preis_app LOGIN' WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'preis_app') \gexec
ALTER ROLE preis_app WITH LOGIN PASSWORD :'preis_pw';

SELECT 'CREATE DATABASE preis OWNER preis_app' WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = 'preis') \gexec
REVOKE ALL ON DATABASE preis FROM PUBLIC;
GRANT CONNECT, TEMPORARY ON DATABASE preis TO preis_app;

-- preis_app darf die willhaben-Datenbank NICHT sehen (dort arbeitet die Preis-API mit willhaben_api).
-- Das ist bereits so, weil willhaben "REVOKE ALL ... FROM PUBLIC" gesetzt hat; zur Sicherheit:
REVOKE ALL ON DATABASE willhaben FROM preis_app;

\connect preis
ALTER SCHEMA public OWNER TO preis_app;
