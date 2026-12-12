# Q2 Earnings-Quellen-Eval: Schlussverdikt (2026-12-12)

Nachtrag zu `docs/Q2_EARNINGS_SOURCE_VERDICT_2026-09-23.md`, das das Verdikt
mangels realisierter Termine auf „nach der Q3-Saison“ vertagt hatte. Die Eval
lief bis 2026-12-11 und wird mit C8b abgeschaltet. Auswertung nur lesend
(`earnings_source_eval.db`, `mode=ro`), Stand 2026-12-12.

## Verdikt

Keine Quelle ist allein gut genug, aber die Frage der Eval ist beantwortet:

- **Termine:** yfinance trifft am besten (24 von 24 realisierten Terminen auf
  ±1 Tag, 20 exakt), liefert aber still veraltete Termine (14,5 % der Zeilen
  zeigen ein Datum, das schon mehr als 2 Tage vorbei ist). Finnhub ist frisch
  (0 veraltete Zeilen), lag aber viermal um rund eine Woche daneben und hatte
  5 Termine gar nicht.
- **EPS-Istwerte:** Finnhub ist am schnellsten (20 von 24 Events noch am
  Berichtstag um 23:00 UTC; yfinance 7, Alpha Vantage 5). Bei den Werten
  weicht yfinance am häufigsten ab: in 5 von 6 Abweichungen stimmen Finnhub
  und Alpha Vantage überein und yfinance nicht (z. B. META 21.10.: 7,40 vs.
  yfinance 3,83). Nur bei JPM wich Finnhub ab.
- **Alpha Vantage** bleibt disqualifiziert (Free-Budget 25/Tag < Universum,
  PFE/TSLA nie abgefragt). **FMP** hat nie geliefert (HTTP 403).

Folgerung: Termine aus yfinance mit Frische-Prüfung (abgelaufene Daten
verwerfen), EPS-Istwerte aus Finnhub, yfinance-EPS nur als Rückfall. Die
D9-Sammlung (`finance_lab.db`, Timer `nts-lab-earnings`) erfasst Finnhub und
Yahoo bereits für 117 Titel, die Eval ist damit überholt.

## Zahlen

24 realisierte Events (Ticker/Datum mit EPS-Istwert in mindestens einer
Quelle, Daten im Abstand ≤1 Tag zusammengefasst), 24.08. bis 08.12.2026.
Kalender: jeweils letzter Abruf vor dem Termin, höchstens 30 Tage vorher.

| Quelle | gelistet | exakt | ±1 Tag | fehlt | veraltete Zeilen | EPS da | EPS am selben Tag |
|---|---|---|---|---|---|---|---|
| yfinance 1.6.0 | 24 | 20 | 24 | 0 | 408/2810 (14,5 %) | 24 | 7 |
| Finnhub | 19 | 13 | 15 | 5 | 0/274 | 20 | 20 |
| Alpha Vantage | 21 | 20 | 21 | 3 | 0/1180 | 19 | 5 |
| FMP | 0 | – | – | 24 | – | 0 | 0 |

Finnhub daneben: CACI 21.10. (gelistet 28.10.), META 21.10. (28.10.),
UFPI 28.10. (03.11.), XOM 30.10. (23.10.).

EPS-Abweichungen > 0,02:

| Ticker | Datum | Finnhub | Alpha Vantage | yfinance |
|---|---|---|---|---|
| JPM | 13.10. | 5,57 | 5,75 | 5,75 |
| BAC | 14.10. | 1,08 | 1,08 | 0,91 |
| META | 21.10. | 7,40 | 7,40 | 3,83 |
| DECK | 22.10. | 2,03 | 2,03 | 2,31 |
| AAPL | 02.11. | 2,05 | 2,05 | 2,10 |
| TRGP | 05.11. | 3,04 | 3,04 | 2,96 |

## Grenzen

- Die „Wahrheit“ stammt aus denselben Quellen, die bewertet werden; 5 der 25
  Ticker/Datum-Paare mit EPS meldet nur eine Quelle.
- 24 yfinance-Zeilen ohne Termin (`date_status=absent`) sind nicht als
  Fehltreffer gezählt, yfinance sieht dadurch leicht besser aus.
- Der Vorlauf ist durch das 30-Tage-Fenster der Auswertung gedeckelt.
- Die Fehlerzähler im `run_log` von yfinance und Alpha Vantage sind
  überwiegend Hinweistexte („forward-only“, Budgetgrenze), keine Ausfälle.

## Bezug zum Live-Pfad (nicht Teil von C8b)

PEAD liest Termine und Überraschung laut Code-Kommentar in Produktion
vollständig über den yfinance-Rückfall (`strategies/pead_strategy.py`,
`yfinance.Ticker.earnings_dates`); `data/events_feed.py` nutzt
`Ticker.calendar`. Die abweichenden yfinance-EPS treffen also direkt die
PEAD-Überraschung. Das ist eine Strategie-Frage und gehört in die
Analysephase nach der Systemarbeit (Roadmap, Punkt „Offen“).

## Abschaltung (C8b)

Aus dem Repo entfernt: `scripts/earnings_source_eval.py`,
`scripts/_yf_eval_fetch.py`, `scripts/capture_preann_estimates.py`, deren
Tests, `deployment/nts-earnings-eval-{cal,eps}.{service,timer}` und
`deployment/systemd/nts-preann-estimates.{service,timer}`. Auf dem VPS werden
die Timer `nts-earnings-eval-cal/-eps` gestoppt und die Unit-Dateien
`nts-earnings-eval-*`, `nts-preann-estimates.*` und `nts-earnings-probe.*`
aus `~/.config/systemd/user/` entfernt. Die Datenbanken
(`earnings_source_eval.db`, `earnings_source_probe.db`, Tabelle
`benzinga_estimate_preann_snapshot`) bleiben als Archiv liegen.
