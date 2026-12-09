# NTS – Arbeitsplan nach dem Audit (Stand 2026-12-09)

Rahmen: NTS läuft als Übungsfeld für Ausführung und Betrieb (Entscheidung nach dem Audit,
Durchsicht abgeschlossen 2026-11-17). Kein Feilen an Signalen/Strategien, keine neue
Messung. Leitlinie: Was nicht verwendet wird oder verwaist ist, wird entfernt; Nebenfunde
in Aufträgen nur listen, gesammelt in C8 umsetzen. Ein Thema pro Deploy, Tests grün vor
Merge, nach Deploy Wirkung prüfen. Deploys außerhalb der US-Sitzung.
Engineering-Log: Notion „Dev Deploy & Engineering Log“ (unter NTS → Betrieb).

## Erledigt
- B7 Zeitzonen: gemergt in main als PR 10 (2026-12-09). Sitzungen in Börsenzeit,
  Sommerwerte beibehalten (Entscheidung 2026-12-09): XETRA_PRE 08:45 / XETRA_OPEN 09:00
  Berlin; PREMARKET_SCAN 09:00, US_PRE 09:15, PEAD_OPEN 09:45, US_OPEN 10:30, MIDDAY
  14:00 New York. EOD bleibt 22:45 UTC. Im Winter feuern die US-Sitzungen eine Stunde
  später in UTC. **Deploy ausstehend** (Stand 2026-12-09 12:46 UTC meldet das System
  noch PREMARKET_SCAN 13:00 UTC, also den alten Plan); danach Sitzungszeiten in
  session_runs prüfen (US_OPEN 15:30 UTC).
- A2 täglicher Broker-Abgleich: PR 6 (über dev, mit PR 11 in main gemergt); Flex-Import aus
  snapshots/2026-12-03_ibkr-flex/ erledigt 2026-12-09 (532 Ausführungen in
  broker_executions, zweiter Lauf nur Duplikate, Serverkopie gelöscht). Live-Prüfungen
  ausstehend: erster echter Abgleich nach EOD am 09.12. (Telegram + Watchdog-Zeile
  `reconciliation` am 10.12.), Selbsttest Master-Client-ID 30 nach der nächsten
  Ausführung.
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
- D9 Datensammlung (PR folgt, 2026-12-09): scripts/finance_lab_collect.py, eigene DB
  trading-data/finance_lab.db, nichts im Trading-Pfad liest sie. Universum eingefroren
  2026-12-09 in config/finance_lab_universe.csv (S&P 100 + NTS-Namen, 117 Titel;
  Entscheidung 2026-12-09).
  News alle 15 min (Finnhub, Yahoo-RSS, Polygon falls Key) nur anhängend mit
  Veröffentlichungszeit der Quelle, Empfangszeit, Quelle, Text, Roh-JSON; Earnings
  täglich 11:30 UTC aus dem Finnhub-Kalender (Termin, bmo/amc, EPS-/Umsatzkonsens).
  Backup über nts-backup-lab. Offen: mergen, Units auf dem VPS aktivieren, nach dem
  ersten Tag run_log und Zeilenzahlen prüfen.

## Offen, in dieser Reihenfolge
1. B5 Stop-Orders direkt bei IBKR statt 60-s-Überwachung; Zusammenspiel mit Trailing und
   Verkaufslogik vorher entwerfen. position_metadata-Löschung dann in die
   Positions-Synchronisation (Lücke aus A4a: Ausstiege direkt beim Broker).
2. B6 zweite Kursquelle für Ausstiege (IBKR neben yfinance), Abweichungsprotokoll.
3. C8 Aufräumen (mehrere Deploys): coordinator.py in Signal/Ausführung trennen, Pipeline-
   Kopien auf eine, tote Zeilen löschen, Kelly-Zweig/VaR raus, README/Architektur an Code.
   Gesammelt: track.py entfernen; PortfolioManager-CLI-Warnungen (Sektor-% relativ zu
   Positionen statt Konto); Berichtsmethoden ohne Aufrufer (get_diversification_metrics,
   get_correlation_matrix, check_risk_limits, rebalance_if_needed, capacity_summary);
   position_metadata.entry_price ungelesen; scripts/clean_ghost_trades.py; Railway-Reste
   (ACCOUNT_BALANCE in deployment/, docs/, .env.docker); install_cron.sh; Doku zeigt
   --now ohne --execute; deployment/nts-mcp.service außerhalb deployment/systemd/;
   VPS-Units nts-earnings-probe.service/.timer ohne Repo-Gegenstück.
   Aus B7: Docstring monitoring/position_manager.py nennt noch „14:30–21:00 UTC“ (Code
   rechnet bereits in New York); WEEKLY_JOBS (SECTOR_CORRELATION So 06:00) und die
   Watchdog-Stunden (Heartbeat 06, OHLC 23) bleiben bewusst UTC, ältere Doku
   (DATA_PATHS, DATA_INTEGRITY, SHADOW_STRATEGY_BOOK) nennt Sitzungen in UTC.
   Aus D9: zwei ältere Earnings-Sammler überschneiden sich mit D9, die Q2-Quellen-Eval
   (scripts/earnings_source_eval.py + _yf_eval_fetch.py, eigene DB
   earnings_source_eval.db, Verdikt seit 2026-11-20 fällig) und der Benzinga-T-1-Abzug
   Q-013 (capture_preann_estimates.py, Tabelle in news_trading.db): prüfen, ob sie noch
   laufen, Verdikt schreiben, dann abschalten oder in D9 aufgehen lassen;
   deployment/nts-earnings-eval-*.service/.timer liegen außerhalb deployment/systemd/
   und fehlen in dessen README; backup_db.py sichert nur eine DB pro Lauf, und
   im Repo gibt es keine Sicherung für earnings_source_eval.db.
4. Trading-Universum erweitern (Wunsch Lenni 2026-12-09, getrennt von D9): heute 26
   Titel (11 US-Watchlist + 15 PEAD). Berührt Strategie und liegt damit außerhalb des
   aktuellen Rahmens „kein Feilen an Signalen/Strategien“, bis Lenni das freigibt.
   Kandidaten können aus der D9-Historie (News + Earnings für S&P 100 + NTS-Namen)
   kommen, sobald dort genug Daten liegen.

## Nicht Teil von NTS
- Numerai (nts_signals) wird separat betrieben; Ausfall 2026-12-02 (signals/v2.1) dort.
