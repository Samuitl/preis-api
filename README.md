# Preis-API des Aurena-Bots

Bekommt vom Kopf ein Aurena-Los, sucht Vergleichsangebote in der willhaben-Datenbank, lässt ein LLM Produkt und
Vergleiche prüfen und liefert **Wiederverkaufspreis (Spanne)**, **Nachfrage** und **Sicherheit** zurück.
Über Kauf und Marge entscheidet der Kopf. Bauplan: `PREIS-API-PLAN.md` im Projekt.

Stand 0.1: willhaben-Quelle, `quick` und `full`, Zusatzrunde, Bündel, Callbacks, CLI.
Noch nicht drin: eBay (Plan Schritt 5), Nachfrage-Cache je Marktplatz, LLM-Vorschläge für die Kategorie-Zuordnung.
Solange kein LLM-Server läuft, steht `llm_api` auf `"fake"`: ein regelbasierter Ersatz, der dieselben
Antworten liefert. Damit kann der Kopf schon jetzt gegen die echte API entwickelt werden.

## Einrichtung (Server A)

Ordner neben dem willhaben-Projekt ablegen, z. B. `~/aurena/willhaben` und `~/aurena/preis-api`.
Liegt das willhaben-Projekt woanders: `export WILLHABEN_DIR=/pfad/zu/willhaben`.

```bash
cd ~/aurena/preis-api
bash make-secrets.sh                      # secrets/db_preis_password.txt, api_token.txt, callback_secret.txt
bash setup-db.sh                          # Rolle preis_app + Datenbank preis im willhaben-Postgres
docker network create --internal aurena   # gemeinsames Netz mit dem Kopf (einmalig)
docker compose up -d --build
docker compose ps                         # api und worker: healthy
docker compose exec api python -m pytest -q tests     # Tests im Container
```

**Suchindizes in der willhaben-DB** (einmalig, ohne sie ist die Suche über Millionen Anzeigen zu langsam):

```bash
bash setup-db.sh --indexes                # fragt nach, zeigt freien Platz, läuft im Hintergrund (indexes.log)
```

`api_token.txt` und `callback_secret.txt` braucht der Kopf mit denselben Werten.
Er erreicht die API im Netz `aurena` unter `http://preis-api:8000`.

## Befehle

Alle im Ordner `preis-api`, z. B. `docker compose exec worker python preis.py status`.

| Befehl | Zweck |
|---|---|
| `preis.py evaluate --title "…" [--mode quick\|full] [--condition "…"] [--category "A > B"] [--json]` | Bewertung direkt, ohne Kopf |
| `preis.py explain <id oder external_id>` | Vergleiche (genutzt `*` / verworfen mit Grund), Rechenweg, LLM-Aufrufe |
| `preis.py status` | Warteschlange, Callbacks, LLM-Zustand, LLM-Aufrufe je Schritt |
| `preis.py llm-test` | LLM erreichbar? Modell vorhanden? Dauer einer Testanfrage |
| `preis.py llm-bench lose.jsonl` | Schritt A mit echten Losen (Zeilen: `{"title", "description", "category_path", "expect": {"brand", "model"}}`) |
| `preis.py probe-condition` | Feldnamen für den Zustand in `ad_details` finden (siehe unten) |
| `preis.py category-map list` / `set "Werkzeug > Elektrowerkzeug" 2771,2772` / `delete "…"` | Aurena-Kategorie → willhaben-Marktplätze |

## Zustand aus den willhaben-Details (offen)

Der Feldname ist noch unbekannt. So findest du ihn:

```bash
# im willhaben-Ordner: ein paar Detail-Abrufe bestellen (Marktplatz-ID z. B. aus "willhaben_scraper.py list")
docker compose run --rm head python head.py enqueue --kind detail --marketplace <ID> --limit 30 --priority 1
# einige Minuten warten, dann im preis-api-Ordner:
docker compose exec worker python preis.py probe-condition
```

Den angezeigten Namen und die Werte in `config.json` eintragen, dann `docker compose restart api worker`:

```json
"wh_condition_fields": ["CONDITION"],
"wh_condition_values": {"Neu": "neu", "Gebraucht": "gebraucht", "Defekt": "defekt"}
```

Bis dahin nimmt die API den Zustand aus dem Titel der Anzeige (LLM bzw. Regeln).

## LLM anschließen

`config.json`: `"llm_api": "ollama"`, `"llm_base_url": "http://10.8.0.2:11434"` (ohne `/v1`), `"llm_model": "<name>"`;
für andere OpenAI-kompatible Server (llama.cpp, vLLM, LM Studio …) `"llm_api": "openai"` und die Adresse **mit** `/v1`.
Danach `docker compose restart api worker` und `docker compose exec worker python preis.py llm-test`.
Auf CPU rechnen: ein 7–8B-Modell braucht je Aufruf etwa 20–90 s; eine `full`-Bewertung hat 3–6 Aufrufe.
Bei 20–80 Bewertungen am Tag reicht das, wenn der Kopf `quick` als Vorfilter nutzt. `llm_timeout_s` steht deshalb auf 300.

### Hinter einem Reverse-Proxy mit Anmeldung (z. B. Pangolin) – optional

Die Anmeldung läuft nur über Header. Ohne Einträge werden keine Header gesendet, dann funktioniert jeder Server, der direkt
erreichbar ist (WireGuard, LAN, anderer Anbieter).

1. `config.json`: `"llm_base_url": "https://llm.deine-domain.at"` (Ollama) bzw. `"https://…/v1"` (OpenAI-kompatibel).
2. Header in `secrets/llm_headers.txt` eintragen, eine Zeile je Header (`Name: Wert`). Die Datei ist ein Docker-Secret,
   die Werte erscheinen nie im Log; `llm-test` zeigt nur die Namen. Je nach Pangolin-Einstellung der Ressource:
   - **Header-Authentifizierung** (Benutzer/Passwort):
     ```
     Authorization: Basic <Ausgabe von: printf 'BENUTZER:PASSWORT' | base64>
     ```
   - **Zugriffstoken** aus einem geteilten Link (Pangolin zeigt unter „Access Token Usage“ die Header-Namen und Werte):
     ```
     P-Access-Token-Id: <id>
     P-Access-Token: <token>
     ```
   - Jeder andere Proxy oder Server: beliebige Header, z. B. `Authorization: Bearer <key>` oder `X-API-Key: <key>`.
3. `docker compose up -d` (Secrets werden beim Neuerstellen eingelesen; `restart` allein reicht dafür nicht), dann `preis.py llm-test`.

Verhalten bei falscher Anmeldung: Leitet der Proxy auf seine Login-Seite um, antwortet er mit 401/403 oder mit einer
HTML-Seite, meldet `llm-test` „Anmeldung … abgelehnt: Header/Token prüfen“, `/health` zeigt `llm: down`, und
`full`-Aufträge warten in der Warteschlange (kein Fehlschlag). Weiterleitungen werden nie verfolgt.
Weitere Schalter: `llm_extra_headers` (feste Header in der config.json, Werte mit `"file:/pfad"` aus einer Datei),
`llm_verify_tls` (`false` nur zum Testen, oder Pfad zu einer eigenen CA-Datei).
Hinweis: Auf CPU kann eine Antwort mehrere Minuten dauern. Bricht der Proxy lange Anfragen mit HTTP 504 ab, im Proxy
(Traefik) das Zeitlimit für diese Ressource erhöhen.

## Fehlersuche

| Beobachtung | Prüfen |
|---|---|
| `/health` zeigt `llm: down` | `preis.py llm-test`; WireGuard `wg show`; bei Pangolin: `secrets/llm_headers.txt` und `docker compose up -d`; full-Aufträge warten, quick läuft weiter |
| `willhaben: down` | Stack willhaben läuft? Netz `willhaben_backend` vorhanden (`docker network ls`)? |
| Suche langsam / `statement timeout` im Log | Indizes vorhanden und gültig? `\d ads` im willhaben-Postgres |
| Kopf bekommt keinen Callback | `preis.py explain <id>` → Zeile „Callback“; Kopf im Netz `aurena`? gleiches `callback_secret`? |
| Preis wirkt falsch | `preis.py explain <id>`: welche Vergleiche genutzt, welche verworfen und warum |
