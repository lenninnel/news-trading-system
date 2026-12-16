# NTS – Arbeitsplan nach dem Audit (Stand 2026-12-16)

Rahmen: NTS läuft als Übungsfeld für Ausführung und Betrieb (Entscheidung nach dem Audit,
Durchsicht abgeschlossen 2026-11-17). Kein Feilen an Signalen/Strategien, keine neue
Messung. Leitlinie: Was nicht verwendet wird oder verwaist ist, wird entfernt; Nebenfunde
in Aufträgen nur listen, gesammelt in C8 umsetzen. Ein Thema pro Deploy, Tests grün vor
Merge, nach Deploy Wirkung prüfen. Deploys außerhalb der US-Sitzung.
Engineering-Log: Notion „Dev Deploy & Engineering Log“ (unter NTS → Betrieb).

## Erledigt
- C8c-1 Code-Reste: PR 18, gemergt 2026-12-12 (cbfd749). Entfernt: Railway-Zweige
  (RAILWAY_*-Variablen, /data-Pfad in storage/database.py und api/main.py, Railway-URL in
  mcp_server/server.py → localhost:8001), scripts/clean_ghost_trades.py samt Aufruf beim
  Daemon-Start und in entrypoint.sh, die PortfolioManager-Berichte ohne Aufrufer,
  RiskAgent.calculate_portfolio_var. IBKRTrader.is_market_open fragt jetzt den
  NYSE-Kalender. Deployt 2026-12-12 07:40 UTC (VPS 156e481 → cbfd749, nts-trading,
  nts-api, nts-mcp neu gestartet, API 200, Watchdog ohne Befund).
- IB Gateway auf 10.50.1 + IBC 3.24.2 (2026-12-14, IBKR stellt 10.37 am 15.12. ein).
  Gateway ab 10.48 braucht IBC ab 3.24.2; das erste Update nur des Gateways lief deshalb
  ~17 Minuten in einer Neustart-Schleife (keine Positionen offen). Behoben mit
  ~trading/ib-update-1050/update.sh (Rücksprung: rollback.sh daneben), Port 4002 offen.
  Nächtliches Abmelden ~23:45 UTC und Rückkehr mit ibc-restart.timer 06:00 UTC ist normal.
- A2 Master-Client bestätigt: RECON_MASTER_CLIENT_CONFIRMED=true in der VPS-.env seit
  2026-12-14 (Freigabe Lenni), aktiv seit Neustart nts-trading 21:05 UTC. Abgleich
  14.12. und 15.12.: 0 Abweichungen, executions_confirmed=1.
- C8b alte Earnings-Sammler: PR 16, gemergt 2026-12-12 (156e481). Schlussverdikt der
  Q2-Quellen-Eval in docs/Q2_EARNINGS_SOURCE_VERDICT_2026-12-12.md (Termine: yfinance trifft am besten, ist
  aber zu 14,5 % veraltet; EPS: Finnhub am schnellsten, yfinance weicht am häufigsten ab;
  D9 sammelt Finnhub + Yahoo bereits). Entfernt: earnings_source_eval.py,
  _yf_eval_fetch.py, capture_preann_estimates.py (Q-013, Timer seit 25.11. aus, letzte
  Zeile 28.07.), deren Tests und Units. Deployt 2026-12-12 07:20 UTC
  (VPS 3284b50 → 156e481, bringt C8a mit; kein Neustart): Timer nts-earnings-eval-cal/-eps
  gestoppt und deaktiviert, 8 Unit-Dateien (eval, preann, probe) nach
  ~/unit-archive-20261212/ verschoben; übrige Timer und Dienste aktiv, Watchdog-Probelauf
  ohne Befund. Datenbanken bleiben als Archiv.
- C8a Doku und tote Dateien: PR 15, gemergt 2026-12-11 (92062a6). Kein Neustart nötig.
- B5 Stop und Take-Profit als Orders bei IBKR: PR 14, gemergt 2026-12-11. Deployt
  2026-12-11 12:40 UTC (VPS auf 3284b50, Rücksprung e201a76, BROKER_EXIT_ORDERS=true,
  nts-trading neu gestartet, Log „exit orders rest at IBKR“, Tabelle exit_order_fills da).
  Geprüft 2026-12-11: 14:30:59 UTC Stop 340,61 + Take-Profit 378,14 für AAPL 74 Stück als
  OCA-Paar gesetzt (orderId 677/678, clientId 10), Telegram „🛡 Exit orders at IBKR“.
  14:31:27 löste der Stop aus (Eröffnung 341,46, Stop = ursprünglicher Stop-Loss des
  Kaufs vom 25.11., trade_history id 403, 74 @ 353,35; Position stand schon bei −3,4 %):
  74 @ 340,57, IBKR strich den Take-Profit selbst, trade_history id 406, Telegram „🔴 Stop-loss hit“, danach keine
  offenen Exit-Orders. Realisiert −948,24 USD (Paper).
  Entscheidungen Lenni 2026-12-10: normaler Stop (STP, GTC), dessen Preis NTS beim
  Nachziehen anhebt (Regel „ab +2 %, mindestens +1 %“ bleibt); Take-Profit als LMT im
  selben OCA-Paar; nur reguläre Handelszeit; 60-s-Überwachung bleibt als Sicherheitsnetz
  (setzt fehlende Orders, bucht deren Ausführungen, räumt Orders ohne Position weg,
  verkauft nur noch selbst, wenn IBKR die Orders ablehnt). Alle Exit-Orders gehören der
  PositionManager-Verbindung (clientId 10); Sitzungs-Verkäufe lassen sie vorher
  streichen. position_metadata wird beim Buchen der Broker-Ausführung gelöscht (Lücke
  aus A4a). Schalter BROKER_EXIT_ORDERS (Standard aus), Werkzeug scripts/exit_orders.py,
  Doku docs/EXIT_ORDERS_2026-12-10.md. Abgleich 11.12. (22:48 UTC): 0 Abweichungen, die
  Stop-Ausführung (order 677, clientId 10) ist in broker_executions und trade_history
  gleich verbucht.
- B7 Zeitzonen: gemergt in main als PR 10 (2026-12-09). Sitzungen in Börsenzeit,
  Sommerwerte beibehalten (Entscheidung 2026-12-09): XETRA_PRE 08:45 / XETRA_OPEN 09:00
  Berlin; PREMARKET_SCAN 09:00, US_PRE 09:15, PEAD_OPEN 09:45, US_OPEN 10:30, MIDDAY
  14:00 New York. EOD bleibt 22:45 UTC. Im Winter feuern die US-Sitzungen eine Stunde
  später in UTC. Deployt 2026-12-09 (VPS auf e201a76, Rücksprung 2076bec; nts-trading
  14:26 UTC neu gestartet, nts-mcp/nts-api 2026-12-10 06:10 UTC). Geprüft in
  session_runs am 09.12.: US_OPEN 15:30, MIDDAY 19:00, EOD 22:45 UTC; Status zeigt
  XETRA_PRE 07:45 UTC. Roadmap-Nachtrag: PR 13 (2026-12-10).
- D9 Datensammlung: gemergt als PR 12 (2026-12-09), deployt 2026-12-09 14:20 UTC
  (nts-lab-news, nts-lab-earnings, nts-backup-lab aktiv). Erster Lauf: run_log alle
  Quellen ok, Finnhub 2.815 / Yahoo-RSS 1.761 / Polygon 30 News, 78 Earnings-Termine.
  scripts/finance_lab_collect.py, eigene DB trading-data/finance_lab.db, nichts im
  Trading-Pfad liest sie; Universum eingefroren in config/finance_lab_universe.csv
  (S&P 100 + NTS-Namen, 117 Titel). Noch offen: nach einigen Tagen Zeilenzahlen und
  run_log auf Fehler ansehen.
- A2 täglicher Broker-Abgleich: PR 6 (über dev, mit PR 11 in main gemergt); Flex-Import aus
  snapshots/2026-12-03_ibkr-flex/ erledigt 2026-12-09 (532 Ausführungen in
  broker_executions, zweiter Lauf nur Duplikate, Serverkopie gelöscht). Erster echter
  Abgleich nach EOD am 09.12. gelaufen: Watchdog 10.12. „reconciliation: last run
  2026-12-09, 0 mismatch(es)“. Master-Client-ID 30 belegt: der Abgleich vom 11.12. lief
  als clientId 30 und hat die Ausführung von clientId 10 importiert (das Kriterium von
  scripts/check_recon_master_client.py). RECON_MASTER_CLIENT_CONFIRMED=true
  seit 2026-12-14 gesetzt (siehe oben).
- A3 Broker-Auszug (2026-12-03): IBKR-Flex-CSV in nts-research-bank
  snapshots/2026-12-03_ibkr-flex/ (NAV ab 03.06., Ausführungen 04.06.–25.11.). Abgleich:
  nur die 7 bekannten fehlenden Kaufzeilen (UFPI×4, CACI×2, TXRH×1), Depotwert ±0,2 %.
- A1 kein erfundener Kontostand (main 936b07a, 2026-12-01)
- A1b keine Standard-Kontostände bei manuellen Läufen (main 71b7099, 2026-12-03)
- A4a Review-Haltedauer + verwaiste position_metadata, 19 Zeilen bereinigt (main 5d639f0)
- A4b Watchdog meldet laufenden Commit (main 4bb1485)
- A4-Rest (main a479f10, 2026-12-05): Watchdog-Mikrosekunden, OnFailure-Drop-ins +
  Neustart-Meldungen für api/mcp/dashboard, XETRA-Tests mit festem Datum;
  Dashboard null-Toleranz (trading-dashboard-react 68dac0f)
- Systemupdates + Reboot 2026-12-05; alte Branches in beiden Repos gelöscht

## In Arbeit
- C8c-2a main.py auf die Daemon-Pipeline: PR 19 (2026-12-16). Entscheidung Lenni
  2026-12-16: main.py bleibt nutzbar, läuft aber über analyse_ticker_async (dieselbe
  Pipeline wie die Daemon-Sitzungen) mit session_type „manual“: volle Analyse, kein
  Forward-Signal für die nächste Sitzung. Entfernt: die synchrone Kopie
  Coordinator.run_combined (~330 Zeilen), run_batch_sync und daily_runner --benchmark.
  Tests für Cluster-Gate und Signal-Zuordnung laufen jetzt über die Async-Pipeline.
  Deploy: nts-trading neu starten (außerhalb der US-Sitzung).

## Offen, in dieser Reihenfolge
1. C8 Aufräumen in drei PRs (Entscheidung Lenni 2026-12-10; ungenutzte Skripte werden
   gelöscht, nicht archiviert). C8a, C8b, C8c-1 erledigt, C8c-2a siehe „In Arbeit“.
   C8c-2b (eigener Deploy): coordinator.py (~2.700 Zeilen) in Signal/Ausführung trennen.
   Kelly-Zweig: offen, braucht Lennis Entscheidung. Er ist kein toter Code, sondern die
   Größenberechnung, wenn ATR fehlt (historisches Half-Kelly aus signal_events, sonst
   Konfidenz-Kelly); ihn zu entfernen hieße, eine andere Rückfall-Regel festzulegen.
   position_metadata.entry_price ungelesen (Spalte bleibt, SQLite-Spalten zu löschen
   lohnt nicht). trade_history.pnl ist
   ohne Provision (AAPL 11.12.: NTS −946,72, IBKR −948,24 USD, Differenz = 1,52 USD
   Verkaufsprovision; sie steht in trade_history.commission, fehlt aber im pnl, und in
   broker_executions ist das Feld commission für diese Ausführung leer).
   Noch offen aus C8a, braucht Lennis Entscheidung: Betriebs-Doku aus der Zeit vor dem
   VPS (RUNBOOK, OPERATIONS, TROUBLESHOOTING, COST_MONITORING, USER_MANUAL, SETUP_GUIDE,
   HOW_TO_USE; lokaler Betrieb, sqlite3-CLI, Railway-Kosten) überarbeiten oder löschen;
   README/ARCHITECTURE an den Code. Repo-Ordner auf dem VPS: leere news_trading.db mit
   -wal/-shm, also öffnet ein Prozess sie noch (Pfad-Default „news_trading.db“ relativ).
   Stand 2026-12-12: kein Prozess hält sie offen, Datei zuletzt geändert 29.03., die -shm
   wurde am 10.12. um 06:07 angefasst, kurz vor dem Neustart von nts-mcp/nts-api; der
   Verdacht liegt also bei einem der beiden beim Start. Prüfen, dann Datei löschen.
   Weitere Nebenfunde (2026-12-12 bis 16): nts-api lauscht auf 0.0.0.0:8001 (von außen
   nicht erreichbar, Firewall-Regel trotzdem prüfen oder auf 127.0.0.1 binden); das
   Watchdog-Wartungsfenster für das Gateway beginnt 00:00 UTC, das Abmelden schon
   ~23:45 UTC (Fenster vorziehen); alte Gateway-1037- und IBC-3.23-Verzeichnisse auf dem
   VPS nach einigen ruhigen Tagen löschen (root, Lenni).
2. B6 zweite Kursquelle: neu zuschneiden. Lenni hat kein IBKR-Marktdaten-Abo
   (2026-12-10), IBKR liefert also nur verzögerte Kurse. Seit B5 löst IBKR Stop und
   Take-Profit selbst aus; yfinance bestimmt nur noch das Nachziehen des Stops und die
   Anzeige. Offen ist, ob dafür eine zweite freie Quelle (z. B. Finnhub-Quote) mit
   Abweichungsprotokoll lohnt oder B6 entfällt. Entscheidung Lenni nach einigen Tagen
   B5-Betrieb.
3. Trading-Universum erweitern (Wunsch Lenni 2026-12-09, getrennt von D9): heute 26
   Titel (11 US-Watchlist + 15 PEAD). Berührt Strategie und liegt damit außerhalb des
   aktuellen Rahmens „kein Feilen an Signalen/Strategien“. Entscheidung Lenni
   2026-12-10: erst angehen, wenn die Arbeit am System vorerst abgeschlossen ist; dann
   beginnt die Phase „Arbeit und Analyse mit dem System vertiefen“, zu der die
   Erweiterung gehört. Kandidaten können aus der D9-Historie (News + Earnings für
   S&P 100 + NTS-Namen) kommen, sobald dort genug Daten liegen. Für dieselbe Phase
   (Befund C8b, 2026-12-12): PEAD liest Termine und EPS über yfinance, und yfinance-EPS
   wich in der Q2-Eval bei 5 von 6 Abweichungen von Finnhub ab (z. B. META 21.10.: 3,83
   statt 7,40). Das trifft die PEAD-Überraschung direkt.

## Nicht Teil von NTS
- Numerai (nts_signals) wird separat betrieben; Ausfall 2026-12-02 (signals/v2.1) dort.
