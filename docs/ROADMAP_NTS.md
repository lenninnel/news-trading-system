# NTS – Arbeitsplan nach dem Audit (Stand 2026-12-11)

Rahmen: NTS läuft als Übungsfeld für Ausführung und Betrieb (Entscheidung nach dem Audit,
Durchsicht abgeschlossen 2026-11-17). Kein Feilen an Signalen/Strategien, keine neue
Messung. Leitlinie: Was nicht verwendet wird oder verwaist ist, wird entfernt; Nebenfunde
in Aufträgen nur listen, gesammelt in C8 umsetzen. Ein Thema pro Deploy, Tests grün vor
Merge, nach Deploy Wirkung prüfen. Deploys außerhalb der US-Sitzung.
Engineering-Log: Notion „Dev Deploy & Engineering Log“ (unter NTS → Betrieb).

## Erledigt
- B5 Stop und Take-Profit als Orders bei IBKR: PR 14, gemergt 2026-12-11. Deployt
  2026-12-11 12:40 UTC (VPS auf 3284b50, Rücksprung e201a76, BROKER_EXIT_ORDERS=true,
  nts-trading neu gestartet, Log „exit orders rest at IBKR“, Tabelle exit_order_fills da).
  Geprüft 2026-12-11: 14:30:59 UTC Stop 340,61 + Take-Profit 378,14 für AAPL 74 Stück als
  OCA-Paar gesetzt (orderId 677/678, clientId 10), Telegram „🛡 Exit orders at IBKR“.
  14:31:27 löste der Stop aus (Eröffnung 341,46, Stop = ursprünglicher Stop-Loss des
  Kaufs vom 09.12., Position stand schon bei −3,4 %): 74 @ 340,57, IBKR strich den
  Take-Profit selbst, trade_history id 406, Telegram „🔴 Stop-loss hit“, danach keine
  offenen Exit-Orders. Realisiert −948,24 USD (Paper).
  Entscheidungen Lenni 2026-12-10: normaler Stop (STP, GTC), dessen Preis NTS beim
  Nachziehen anhebt (Regel „ab +2 %, mindestens +1 %“ bleibt); Take-Profit als LMT im
  selben OCA-Paar; nur reguläre Handelszeit; 60-s-Überwachung bleibt als Sicherheitsnetz
  (setzt fehlende Orders, bucht deren Ausführungen, räumt Orders ohne Position weg,
  verkauft nur noch selbst, wenn IBKR die Orders ablehnt). Alle Exit-Orders gehören der
  PositionManager-Verbindung (clientId 10); Sitzungs-Verkäufe lassen sie vorher
  streichen. position_metadata wird beim Buchen der Broker-Ausführung gelöscht (Lücke
  aus A4a). Schalter BROKER_EXIT_ORDERS (Standard aus), Werkzeug scripts/exit_orders.py,
  Doku docs/EXIT_ORDERS_2026-12-10.md. Noch offen: Abgleich am Abend des 11.12. muss die
  Stop-Ausführung ohne Abweichung zeigen.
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
  2026-12-09, 0 mismatch(es)“. Noch ausstehend: Selbsttest Master-Client-ID 30 nach
  der nächsten Ausführung (scripts/check_recon_master_client.py, dann
  RECON_MASTER_CLIENT_CONFIRMED=true).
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
- C8a Doku und tote Dateien: PR 15 (2026-12-11).

## Offen, in dieser Reihenfolge
1. C8 Aufräumen in drei PRs (Entscheidung Lenni 2026-12-10; ungenutzte Skripte werden
   gelöscht, nicht archiviert). C8a Doku und tote Dateien siehe „In Arbeit“.
   C8b alte Earnings-Sammler neben D9: die Q2-Quellen-Eval (scripts/earnings_source_eval.py
   + _yf_eval_fetch.py, eigene DB earnings_source_eval.db, Verdikt seit 2026-11-20 fällig)
   und der Benzinga-T-1-Abzug Q-013 (capture_preann_estimates.py, Tabelle in
   news_trading.db): prüfen, ob sie noch laufen, Verdikt schreiben, dann abschalten oder
   in D9 aufgehen lassen; deployment/nts-earnings-eval-*.service/.timer liegen außerhalb
   deployment/systemd/ und fehlen in dessen README; VPS-Units
   nts-earnings-probe.service/.timer ohne Repo-Gegenstück; backup_db.py sichert nur eine
   DB pro Lauf, keine Sicherung für earnings_source_eval.db.
   C8c Code (zuletzt, eigener Deploy): coordinator.py in Signal/Ausführung trennen,
   Pipeline-Kopien auf eine, tote Zeilen löschen, Kelly-Zweig/VaR raus;
   PortfolioManager-CLI-Warnungen (Sektor-% relativ zu Positionen statt Konto);
   Berichtsmethoden ohne Aufrufer (get_diversification_metrics, get_correlation_matrix,
   check_risk_limits, rebalance_if_needed, capacity_summary); position_metadata.entry_price
   ungelesen; scripts/clean_ghost_trades.py (läuft noch bei jedem Daemon-Start und in
   entrypoint.sh, daher Code-Änderung); Railway-Reste im Code (RAILWAY_*-Variablen in
   scheduler/daily_runner.py, /data-Pfad in storage/database.py, api/main.py,
   clean_ghost_trades.py, Standard-URL in mcp_server/server.py);
   IBKRTrader.is_market_open prüft die Marktzeit nicht wirklich.
   Noch offen aus C8a, braucht Lennis Entscheidung: Betriebs-Doku aus der Zeit vor dem
   VPS (RUNBOOK, OPERATIONS, TROUBLESHOOTING, COST_MONITORING, USER_MANUAL, SETUP_GUIDE,
   HOW_TO_USE; lokaler Betrieb, sqlite3-CLI, Railway-Kosten) überarbeiten oder löschen;
   README/ARCHITECTURE an den Code. Repo-Ordner auf dem VPS: leere news_trading.db mit
   -wal/-shm, also öffnet ein Prozess sie noch (Pfad-Default „news_trading.db“ relativ);
   herausfinden welcher, dann Datei löschen.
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
   S&P 100 + NTS-Namen) kommen, sobald dort genug Daten liegen.

## Nicht Teil von NTS
- Numerai (nts_signals) wird separat betrieben; Ausfall 2026-12-02 (signals/v2.1) dort.
