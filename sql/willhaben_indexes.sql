-- Indizes für die Titelsuche der Preis-API in der willhaben-Datenbank.
-- Ausführen mit:  bash setup-db.sh --indexes   (oder siehe README)
--
-- * CONCURRENTLY: der Scraper läuft weiter, die Tabelle wird nicht gesperrt. Dauert bei ~15 Mio. Anzeigen
--   je Index grob 10–60 Minuten. Nicht in einer Transaktion ausführen (psql -f, nicht psql -1).
-- * Vorher freien Platz prüfen (df -h): beide Indizes zusammen grob 30–60 % der Größe von ads.
-- * Bricht der Aufbau ab, bleibt ein ungültiger Index zurück (\d ads zeigt INVALID):
--     DROP INDEX CONCURRENTLY ads_title_trgm;   danach diese Datei erneut ausführen.
-- * Die Preis-API benutzt genau diese Ausdrücke:  lower(title) ~ '…'  und
--   to_tsvector('german', coalesce(title, '')) @@ websearch_to_tsquery('german', …)

CREATE EXTENSION IF NOT EXISTS pg_trgm;
SET maintenance_work_mem = '1GB';

-- Modellnummern und Teilwörter (dhr243, "dhr 243", "dhr-243")
CREATE INDEX CONCURRENTLY IF NOT EXISTS ads_title_trgm ON ads USING gin (lower(title) gin_trgm_ops);

-- Wortsuche mit deutscher Stammform
CREATE INDEX CONCURRENTLY IF NOT EXISTS ads_title_fts ON ads USING gin (to_tsvector('german', coalesce(title, '')));

-- Prüfen: beide müssen "valid" sein
SELECT c.relname AS index, i.indisvalid AS valid, pg_size_pretty(pg_relation_size(c.oid)) AS groesse
FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
WHERE c.relname IN ('ads_title_trgm', 'ads_title_fts');
