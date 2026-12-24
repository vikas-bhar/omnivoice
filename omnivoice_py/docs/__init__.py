"""Documents: khata ledger, UPI receipts, and the daily news cache.

Modules here are optional-feature adapters. Every third-party dependency
(openpyxl, reportlab, qrcode, pypdf) is imported behind a try/except so the
package keeps working on a bare Python install; see each module for the
degraded behaviour.
"""