"""backup_db.py names and prunes backups after the source DB's stem (D9)."""
from __future__ import annotations

import importlib
import sqlite3
import sys
from datetime import date, timedelta


def _load(monkeypatch, src, dst):
    monkeypatch.setenv("NTS_BACKUP_SRC", str(src))
    monkeypatch.setenv("NTS_BACKUP_DST_DIR", str(dst))
    monkeypatch.setenv("NTS_BACKUP_MIN_BYTES", "1")
    monkeypatch.setenv("NTS_BACKUP_R2_ENABLED", "false")
    monkeypatch.setenv("NTS_BACKUP_RETENTION_DAYS", "7")
    sys.modules.pop("scripts.backup_db", None)
    return importlib.import_module("scripts.backup_db")


def test_lab_db_backup_uses_own_prefix(tmp_path, monkeypatch):
    src = tmp_path / "finance_lab.db"
    conn = sqlite3.connect(src)
    conn.execute("CREATE TABLE t (x)")
    conn.commit()
    conn.close()
    dst = tmp_path / "backups"
    dst.mkdir()
    old = (date.today() - timedelta(days=30)).isoformat()
    (dst / f"finance_lab_{old}.db").write_bytes(b"x")
    (dst / f"news_trading_{old}.db").write_bytes(b"x")  # gehört nicht zu diesem Lauf

    mod = _load(monkeypatch, src, dst)
    assert mod.PREFIX == "finance_lab"
    assert mod.main() == 0
    names = sorted(p.name for p in dst.iterdir())
    assert names == [f"finance_lab_{date.today().isoformat()}.db", f"news_trading_{old}.db"]


def test_default_prefix_unchanged(tmp_path, monkeypatch):
    mod = _load(monkeypatch, tmp_path / "news_trading.db", tmp_path)
    assert mod.PREFIX == "news_trading"
