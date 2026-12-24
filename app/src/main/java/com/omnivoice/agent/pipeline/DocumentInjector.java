package com.omnivoice.agent.pipeline;

import android.graphics.Rect;
import android.util.Log;

import java.io.File;
import java.io.IOException;
import java.util.Map;

/**
 * Layer C2: Document & Data Injector.
 * <p>
 * pdf-lib (PDF form fill) and openpyxl / exceljs (spreadsheet rows).
 * <p>
 * NOTE: openpyxl is a Python library, not Android-native. On Android the
 * production stack uses either: (a) exceljs via a WebView/JS engine,
 * or (b) Apache POI XLSX for .xlsx, or (c) the file-based pdf-lib
 * WebAssembly build. The blueprint's openpyxl is the reference on the
 * Python/GCP Cloud function side. This scaffold uses the Apache POI
 * XLSX library channel (referenced in README) and a pdf-lib WASM channel.
 * </p>
 */
public class DocumentInjector {

    private static final String TAG = "OmniVoice/DocInj";

    /**
     * Append a row to a .xlsx (shop ledger) using Apache POI channel.
     * <p>
     * Production dependency: org.apache.poi:poi-ooxml (XSSF).
     * </p>
     *
     * @param path  absolute path to the xlsx file (isolated sandbox)
     * @param row   1-based row to append at
     * @param cols  column index (0-based) to value
     * @param value string cell value
     */
    public boolean appendXlsxRow(String path, int row, int col, String value) {
        // TODO: Apache POI XSSFWorkbook/Sheet/Row/Cell write.
        // Read the file, append row, write back atomically.
        Log.d(TAG, "appendXlsxRow " + path + " row=" + row + " col=" + col + " value=" + value);
        return false; // placeholder; production will implement with POI
    }

    /**
     * Update a cell in an .xlsx at (row, col).
     */
    public boolean updateXlsxCell(String path, int row, int col, String value) {
        Log.d(TAG, "updateXlsxCell " + path + " row=" + row + " col=" + col + " value=" + value);
        return false; // placeholder
    }

    /**
     * Fill a PDF form field at the given coordinate.
     * <p>
     * Production dependency: pdf-lib WASM (via WebView or JNA file embed).
     * </p>
     *
     * @param pdfPath absolute path to the source PDF (isolated sandbox)
     * @param field   form field name as used by the PDF template
     * @param value   value to inject
     * @param outPath output path for the filled PDF
     */
    public boolean fillPdfForm(String pdfPath, String field, String value, String outPath) {
        // TODO: pdf-lib WASM: PDFDocument, FormTextField, fill, save.
        Log.d(TAG, "fillPdfForm " + pdfPath + " field=" + field + " value=" + value);
        return false; // placeholder
    }

    /**
     * Create a new PDF from a template with injected text at (x, y).
     */
    public boolean createPdfWithText(String templatePath, String text, Rect box, String outPath) {
        Log.d(TAG, "createPdfWithText " + templatePath + " text=" + text);
        return false; // placeholder
    }

    /**
     * Atomic commit: write to a temp file, then rename — prevents partial writes.
     */
    public static void atomicRename(File tmp, File dest) throws IOException {
        if (!tmp.renameTo(dest)) {
            throw new IOException("Atomic rename failed: " + tmp.getAbsolutePath());
        }
    }
}
