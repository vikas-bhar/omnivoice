"""Part 3 acceptance tests: khata ledger, UPI receipts, news cache.

Everything runs on a bare interpreter: the khata store falls back to CSV and
the receipt writer to a minimal PDF when openpyxl/reportlab/qrcode are absent.
Where pypdf happens to be installed the generated PDF is parsed back to prove
it is a real, readable document.
"""

import json
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
from urllib.parse import unquote

from omnivoice_py.docs import pdf_receipt
from omnivoice_py.docs.khata_excel import KhataManager
from omnivoice_py.docs.news_cache import DailyNewsCache
from omnivoice_py.docs.pdf_receipt import (
    HAS_QR,
    HAS_REPORTLAB,
    build_upi_uri,
    fill_pdf_form,
    generate_receipt_pdf,
)

try:
    import pypdf

    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False


class FakeResponse:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class KhataTests(unittest.TestCase):
    def test_empty_store_starts_at_zero(self):
        with TemporaryDirectory() as tmp:
            manager = KhataManager(Path(tmp))
            self.assertEqual(
                manager.get_summary(),
                {"total_entries": 0, "credit_total": 0.0, "paid_total": 0.0},
            )
            self.assertFalse(manager.path.exists())

    def test_append_then_undo_removes_the_file_it_created(self):
        with TemporaryDirectory() as tmp:
            manager = KhataManager(Path(tmp))
            result = manager.append_entry("Kirana Store", "5kg rice", 250.5)

            self.assertTrue(result["ok"])
            self.assertTrue(result["undo_available"])
            self.assertTrue(Path(result["path"]).exists())
            self.assertEqual(Path(result["path"]), manager.path)

            summary = manager.get_summary()
            self.assertEqual(summary["total_entries"], 1)
            self.assertAlmostEqual(summary["credit_total"], 250.5)
            self.assertEqual(summary["paid_total"], 0.0)

            ok, message = manager.undo_last_entry()
            self.assertTrue(ok, message)
            self.assertEqual(
                manager.get_summary(),
                {"total_entries": 0, "credit_total": 0.0, "paid_total": 0.0},
            )
            self.assertFalse(manager.path.exists())
            self.assertFalse(manager.backup_path.exists())

    def test_undo_after_existing_entries_restores_exact_totals(self):
        with TemporaryDirectory() as tmp:
            manager = KhataManager(Path(tmp))
            manager.append_entry("Shop A", "wheat", 100.0, "Paid")
            manager.append_entry("Shop B", "sugar", 50.0)
            before = manager.get_summary()
            self.assertEqual(before["total_entries"], 2)
            self.assertAlmostEqual(before["credit_total"], 50.0)
            self.assertAlmostEqual(before["paid_total"], 100.0)

            manager.append_entry("Shop C", "salt", 25.25)
            self.assertEqual(manager.get_summary()["total_entries"], 3)

            ok, message = manager.undo_last_entry()
            self.assertTrue(ok, message)
            self.assertEqual(manager.get_summary(), before)

    def test_undo_without_entries_fails_cleanly(self):
        with TemporaryDirectory() as tmp:
            manager = KhataManager(Path(tmp))
            ok, _ = manager.undo_last_entry()
            self.assertFalse(ok)
            self.assertEqual(manager.get_summary()["total_entries"], 0)

    def test_invalid_amount_is_rejected(self):
        with TemporaryDirectory() as tmp:
            manager = KhataManager(Path(tmp))
            result = manager.append_entry("Shop", "item", "not-a-number")
            self.assertFalse(result["ok"])
            self.assertIn("error", result)
            self.assertEqual(manager.get_summary()["total_entries"], 0)

    def test_paid_status_counts_separately(self):
        with TemporaryDirectory() as tmp:
            manager = KhataManager(Path(tmp))
            manager.append_entry("Shop", "item", 100, "Paid")
            manager.append_entry("Shop", "item", 50, "credit")
            summary = manager.get_summary()
            self.assertEqual(summary["total_entries"], 2)
            self.assertAlmostEqual(summary["credit_total"], 50.0)
            self.assertAlmostEqual(summary["paid_total"], 100.0)


class ReceiptTests(unittest.TestCase):
    def test_build_upi_uri_round_trips(self):
        uri = build_upi_uri("merchant@okaxis", "Kirana Store", 420, "5kg rice")

        self.assertTrue(uri.startswith("upi://pay?"))
        self.assertIn("cu=INR", uri)

        params = dict(
            part.split("=", 1) for part in uri.split("?", 1)[1].split("&")
        )
        self.assertEqual(unquote(params["pa"]), "merchant@okaxis")
        self.assertEqual(unquote(params["pn"]), "Kirana Store")
        self.assertEqual(unquote(params["tn"]), "5kg rice")
        self.assertEqual(params["am"], "420.00")
        self.assertEqual(params["cu"], "INR")

    def test_generate_receipt_pdf_writes_valid_pdf(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "receipt.pdf"
            result = generate_receipt_pdf(
                output,
                "Ramesh",
                "5kg rice",
                420,
                "merchant@okaxis",
                shop_name="Kirana Store",
                gst_no="29ABCDE1234F1Z5",
            )

            self.assertTrue(result["ok"])
            self.assertEqual(result["path"], str(output))
            self.assertTrue(output.exists())
            self.assertGreater(output.stat().st_size, 0)
            self.assertTrue(result["upi_uri"].startswith("upi://pay?"))
            self.assertEqual(
                result["qr_stamped"], bool(HAS_QR and HAS_REPORTLAB)
            )
            self.assertTrue(output.read_bytes().startswith(b"%PDF"))

            try:
                from pypdf import PdfReader
            except ImportError:
                return

            reader = PdfReader(str(output))
            self.assertEqual(len(reader.pages), 1)
            text = reader.pages[0].extract_text() or ""
            self.assertIn("Kirana Store", text)
            self.assertIn("Ramesh", text)

    def test_fill_pdf_form_reports_missing_template(self):
        ok, message = fill_pdf_form(
            Path("/nonexistent/template.pdf"), Path("/tmp/out.pdf"), {"name": "x"}
        )
        self.assertFalse(ok)
        self.assertIn("not found", message)

    def test_fill_pdf_form_requires_pypdf(self):
        with mock.patch.object(pdf_receipt, "HAS_PYPDF", False):
            ok, message = fill_pdf_form(
                Path("template.pdf"), Path("/tmp/out.pdf"), {}
            )
        self.assertFalse(ok)
        self.assertIn("pypdf", message)

    @unittest.skipUnless(HAS_REPORTLAB and HAS_PYPDF, "needs reportlab + pypdf")
    def test_fill_pdf_form_happy_path(self):
        with TemporaryDirectory() as tmp:
            template = Path(tmp) / "template.pdf"
            output = Path(tmp) / "filled.pdf"

            document = pdf_receipt.canvas.Canvas(str(template))
            document.acroForm.textfield(
                name="customer",
                x=72,
                y=700,
                width=220,
                height=20,
                borderStyle="underlined",
            )
            document.drawString(72, 725, "Customer:")
            document.showPage()
            document.save()

            ok, message = fill_pdf_form(template, output, {"customer": "Ramesh"})
            self.assertTrue(ok, message)

            reader = pypdf.PdfReader(str(output))
            values = reader.get_form_text_fields() or {}
            self.assertEqual(values.get("customer"), "Ramesh")


class NewsCacheTests(unittest.TestCase):
    def test_track_search_topic_ranks_by_frequency(self):
        with TemporaryDirectory() as tmp:
            cache = DailyNewsCache(Path(tmp))
            cache.track_search_topic("cricket")
            cache.track_search_topic("cricket")
            cache.track_search_topic("business")
            cache.track_search_topic("  cricket  ")

            self.assertEqual(cache.get_top_interests(3), ["cricket", "business"])
            self.assertEqual(cache.get_top_interests(1), ["cricket"])
            self.assertEqual(
                cache.get_top_interests(5), ["cricket", "business"]
            )

            saved = json.loads((Path(tmp) / "news_cache.json").read_text("utf-8"))
            self.assertEqual(saved["topics"]["cricket"], 3)
            self.assertEqual(saved["topics"]["business"], 1)

    def test_expired_articles_are_pruned_and_excluded(self):
        now = int(time.time())
        articles = [
            {
                "topic": "cricket",
                "title": "Live match highlights",
                "link": "u1",
                "fetched_at": now - 100,
                "expires_at": now + 600,
            },
            {
                "topic": "business",
                "title": "Expired market news",
                "link": "u2",
                "fetched_at": now - 10000,
                "expires_at": now - 100,
            },
        ]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "news_cache.json"
            path.write_text(
                json.dumps({"topics": {}, "articles": articles}), encoding="utf-8"
            )

            briefing = DailyNewsCache(Path(tmp)).get_offline_briefing(max_items=5)

            self.assertIn("Live match highlights", briefing)
            self.assertNotIn("Expired market news", briefing)

            saved = json.loads(path.read_text("utf-8"))
            self.assertEqual(len(saved["articles"]), 1)
            self.assertNotIn("Expired market news", json.dumps(saved))

    def test_offline_fetch_returns_empty_list(self):
        with TemporaryDirectory() as tmp:
            cache = DailyNewsCache(Path(tmp))
            with mock.patch(
                "omnivoice_py.docs.news_cache.urllib.request.urlopen",
                side_effect=OSError("offline"),
            ):
                fresh = cache.fetch_area_news(
                    "Mumbai", extra_topics=["cricket"], ttl_hours=24
                )

            self.assertEqual(fresh, [])
            self.assertEqual(
                cache.get_offline_briefing(),
                "No cached news right now. Connect to the internet "
                "and ask for a briefing.",
            )

    def test_fetch_area_news_parses_rss_and_sets_ttl(self):
        rss = (
            b"<?xml version=\"1.0\"?><rss><channel>"
            b"<item><title>Big story</title>"
            b"<link>https://example.com/a</link></item>"
            b"</channel></rss>"
        )
        with TemporaryDirectory() as tmp:
            cache = DailyNewsCache(Path(tmp))
            with mock.patch(
                "omnivoice_py.docs.news_cache.urllib.request.urlopen",
                return_value=FakeResponse(rss),
            ):
                fresh = cache.fetch_area_news("Mumbai", ttl_hours=6)

            self.assertEqual(len(fresh), 1)
            self.assertEqual(fresh[0]["topic"], "Mumbai")
            self.assertEqual(fresh[0]["title"], "Big story")
            self.assertEqual(fresh[0]["link"], "https://example.com/a")
            self.assertGreater(fresh[0]["expires_at"], fresh[0]["fetched_at"])

            saved = json.loads((Path(tmp) / "news_cache.json").read_text("utf-8"))
            self.assertEqual(len(saved["articles"]), 1)
            self.assertEqual(
                set(saved["articles"][0]),
                {"topic", "title", "link", "fetched_at", "expires_at"},
            )
            self.assertEqual(
                cache.get_offline_briefing(),
                "Your daily briefing. Mumbai: Big story",
            )

    def test_drive_mirror_syncs_cache(self):
        with TemporaryDirectory() as tmp, TemporaryDirectory() as mirror:
            cache = DailyNewsCache(Path(tmp) / "cache", Path(mirror))
            cache.track_search_topic("tech")

            local = Path(tmp) / "cache" / "news_cache.json"
            remote = Path(mirror) / "news_cache.json"
            self.assertTrue(local.exists())
            self.assertTrue(remote.exists())
            self.assertEqual(
                json.loads(local.read_text("utf-8")),
                json.loads(remote.read_text("utf-8")),
            )


if __name__ == "__main__":
    unittest.main()