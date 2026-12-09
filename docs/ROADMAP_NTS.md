# NTS – Arbeitsplan nach dem Audit (Stand 2026-12-09)

Rahmen: NTS läuft als Übungsfeld für Ausführung und Betrieb (Entscheidung nach dem Audit,
Durchsicht abgeschlossen 2026-11-17). Kein Feilen an Signalen/Strategien, keine neue
Messung. Leitlinie: Was nicht verwendet wird oder verwaist ist, wird entfernt; Nebenfunde
in Aufträgen nur listen, gesammelt in C8 umsetzen. Ein Thema pro Deploy, Tests grün vor
Merge, nach Deploy Wirkung prüfen. Deploys außerhalb der US-Sitzung.
Engineering-Log: Notion „Dev Deploy & Engineering Log“ (unter NTS → Betrieb).

## Erledigt
- A2 täglicher Broker-Abgleich: gemergt in dev als PR 6; Flex-Import aus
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
- B7 Zeitzonen (PR folgt, 2026-12-09): belegt mit tests/test_sessions_timezone.py
  (14 von 37 Fällen schlugen auf dem UTC-Plan fehl). Sitzungen jetzt in Börsenzeit,
  Sommerwerte beibehalten (Entscheidung 2026-12-09): XETRA_PRE 08:45 / XETRA_OPEN 09:00
  Berlin; PREMARKET_SCAN 09:00, US_PRE 09:15, PEAD_OPEN 09:45, US_OPEN 10:30, MIDDAY
  14:00 New York. EOD bleibt 22:45 UTC (hinter dem Ingest-Timer 22:30 UTC). Im Winter
  feuern die US-Sitzungen damit eine Stunde später in UTC. Offen: mergen, deployen,
  am ersten Tag danach Sitzungszeiten in session_runs prüfen.

## Offen, in dieser Reihenfolge
1. D9 Datensammlung (Wert wächst mit der Zeit): Nachrichtenarchiv nur anhängend mit
   Veröffentlichungszeit der Quelle, Empfangszeit, Quelle, Rohtext; tägliche Abzüge von
   Earnings-Termin/Konsens/Uhrzeit für ein festes Universum. Daten für das Finance Lab,
   kein NTS-Signal.
2. B5 Stop-Orders direkt bei IBKR statt 60-s-Überwachung; Zusammenspiel mit Trailing und
   Verkaufslogik vorher entwerfen. position_metadata-Löschung dann in die
   Positions-Synchronisation (Lücke aus A4a: Ausstiege direkt beim Broker).
3. B6 zweite Kursquelle für Ausstiege (IBKR neben yfinance), Abweichungsprotokoll.
4. C8 Aufräumen (mehrere Deploys): coordinator.py in Signal/Ausführung trennen, Pipeline-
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

## Nicht Teil von NTS
- Numerai (nts_signals) wird separat betrieben; Ausfall 2026-12-02 (signals/v2.1) dort.
