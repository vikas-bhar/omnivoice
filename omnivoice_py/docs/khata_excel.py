"""Shop khata storage: Excel when available, CSV otherwise.

Both backends keep the same row shape so summary and undo logic are
backend-agnostic::

    timestamp, customer, item, amount, status

Every write copies the current file to ``<file>.bak`` first, so
:meth:`KhataManager.undo_last_entry` can restore the exact prior state — or
delete the file when the append that created it is undone.

Only the stdlib is required; ``openpyxl`` upgrades the store to xlsx when it is
installed.
"""

from __future__ import annotations

import csv
import math
import shutil
from datetime import datetime
from pathlib import Path

try:  # pragma: no cover - depends on the environment
    import openpyxl  # noqa: F401
    from openpyxl import Workbook, load_workbook

    HAS_OPENPYXL = True
except ImportError:  # pragma: no cover - exercised on bare installs
    Workbook = None  # type: ignore[assignment]
    load_workbook = None  # type: ignore[assignment]
    HAS_OPENPYXL = False


COLUMNS = ["timestamp", "customer", "item", "amount", "status"]
PAID_STATUSES = {"paid", "cleared", "settled"}
XLSX_NAME = "shop_khata.xlsx"
CSV_NAME = "shop_khata.csv"


def _to_float(value: object) -> float:
    """Coerce a cell/field to a finite float, mapping bad input to 0.0."""
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(number) or math.isinf(number):
        return 0.0
    return number


class KhataManager:
    """Append-only shop ledger with one-level undo.

    Args:
        data_dir: Directory holding ``shop_khata.xlsx`` (or ``.csv`` when
            openpyxl is unavailable). Created if missing.
    """

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.data_dir / (XLSX_NAME if HAS_OPENPYXL else CSV_NAME)
        self.backup_path = Path(f"{self.path}.bak")
        # Set when the last append created the file from nothing; lets undo
        # delete the file rather than restore a non-existent backup.
        self._created_by_last_append = False

    # -- reading ---------------------------------------------------------
    def _read_rows(self) -> list[dict]:
        if not self.path.exists():
            return []

        if self.path.suffix == ".xlsx":
            return self._read_xlsx()

        return self._read_csv()

    def _read_csv(self) -> list[dict]:
        rows: list[dict] = []
        with self.path.open(newline="", encoding="utf-8") as handle:
            for raw in csv.DictReader(handle):
                rows.append(
                    {
                        "timestamp": (raw.get("timestamp") or ""),
                        "customer": (raw.get("customer") or ""),
                        "item": (raw.get("item") or ""),
                        "amount": _to_float(raw.get("amount")),
                        "status": (raw.get("status") or ""),
                    }
                )
        return rows

    def _read_xlsx(self) -> list[dict]:
        assert load_workbook is not None  # guarded by HAS_OPENPYXL
        workbook = load_workbook(self.path, data_only=True, read_only=True)
        try:
            sheet = workbook.active
            rows: list[dict] = []
            for values in sheet.iter_rows(min_row=2, values_only=True):
                if values is None or all(value is None for value in values):
                    continue
                padded = list(values) + [None] * (len(COLUMNS) - len(values))
                rows.append(
                    {
                        "timestamp": "" if padded[0] is None else str(padded[0]),
                        "customer": "" if padded[1] is None else str(padded[1]),
                        "item": "" if padded[2] is None else str(padded[2]),
                        "amount": _to_float(padded[3]),
                        "status": "" if padded[4] is None else str(padded[4]),
                    }
                )
            return rows
        finally:
            workbook.close()

    # -- writing ---------------------------------------------------------
    def _append_csv(self, row: list) -> None:
        is_empty = not self.path.exists() or self.path.stat().st_size == 0
        with self.path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if is_empty:
                writer.writerow(COLUMNS)
            writer.writerow(row)

    def _append_xlsx(self, row: list) -> None:
        assert Workbook is not None and load_workbook is not None

        if self.path.exists():
            workbook = load_workbook(self.path)
            sheet = workbook.active
            if sheet.max_row == 0:
                for index, name in enumerate(COLUMNS, start=1):
                    sheet.cell(row=1, column=index, value=name)
            sheet.append(row)
            workbook.save(self.path)
            return

        workbook = Workbook()
        sheet = workbook.active
        for index, name in enumerate(COLUMNS, start=1):
            sheet.cell(row=1, column=index, value=name)
        sheet.append(row)
        workbook.save(self.path)

    # -- public API -------------------------------------------------------
    def append_entry(
        self,
        customer: str,
        item: str,
        amount_inr: float,
        status: str = "Credit",
    ) -> dict:
        """Append one khata row and return the write result.

        Returns ``{"ok": True, "path": ..., "undo_available": True}`` on
        success, or ``{"ok": False, "error": ...}`` for a bad amount.
        """
        try:
            amount = float(amount_inr)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return {"ok": False, "error": f"invalid amount: {amount_inr!r}"}
        if math.isnan(amount) or math.isinf(amount):
            return {"ok": False, "error": f"invalid amount: {amount_inr!r}"}

        existed_before = self.path.exists()
        if existed_before:
            # Backup before modifying, as required by the contract.
            shutil.copy2(self.path, self.backup_path)

        row = [
            datetime.now().isoformat(timespec="seconds"),
            str(customer),
            str(item),
            amount,
            str(status),
        ]
        try:
            if self.path.suffix == ".xlsx":
                self._append_xlsx(row)
            else:
                self._append_csv(row)
        except OSError as exc:
            return {"ok": False, "error": str(exc)}

        self._created_by_last_append = not existed_before
        return {"ok": True, "path": str(self.path), "undo_available": True}

    def undo_last_entry(self) -> tuple[bool, str]:
        """Undo the most recent append.

        Restores the backup written by that append; when the append created the
        file from scratch (no previous content to back up) the file is removed.
        """
        if self.backup_path.exists():
            try:
                shutil.copy2(self.backup_path, self.path)
            except OSError as exc:
                return (False, f"restore failed: {exc}")
            try:
                self.backup_path.unlink()
            except OSError:
                pass
            self._created_by_last_append = False
            return (True, f"restored {self.path.name} from {self.backup_path.name}")

        if self._created_by_last_append and self.path.exists():
            try:
                self.path.unlink()
            except OSError as exc:
                return (False, f"delete failed: {exc}")
            return (True, f"removed {self.path.name} created by the last entry")

        return (False, "nothing to undo")

    def get_summary(self) -> dict:
        """Return ``total_entries``, ``credit_total`` and ``paid_total``."""
        rows = self._read_rows()
        credit_total = 0.0
        paid_total = 0.0

        for row in rows:
            amount = _to_float(row.get("amount"))
            status = str(row.get("status") or "").strip().lower()
            if status == "credit":
                credit_total += amount
            elif status in PAID_STATUSES:
                paid_total += amount

        return {
            "total_entries": len(rows),
            "credit_total": round(credit_total, 2),
            "paid_total": round(paid_total, 2),
        }

    # -- helpers ----------------------------------------------------------
    @property
    def backend(self) -> str:
        """``"xlsx"`` or ``"csv"`` — useful in logs and tests."""
        return "xlsx" if self.path.suffix == ".xlsx" else "csv"

    @property
    def last_action_created_file(self) -> bool:
        """True when the last append created the data file from scratch."""
        return self._created_by_last_append