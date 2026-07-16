# BookRAG Corpus Acquisition

Automated, **legal**, API-driven acquisition of a multimodal finance/business/wealth
corpus. Fills `./corpus/<source>/` and records every doc in `./manifest.json`
(idempotent + resumable — rerun any time to top up).

## Quick start

```bash
pip install -r requirements-acquire.txt
export CONTACT_EMAIL="you@example.com"   # mandatory: SEC fair-access policy
python3 acquire.py                 # pull toward default quotas (~200 docs)
python3 acquire.py --list          # show current tallies
python3 acquire.py --only sec_edgar
python3 acquire.py --quota arxiv_qfin=60 --quota worldbank=60
```

## Sources (all free / open / official APIs)

| Source           | What                                   | Format | Multimodal value                       |
|------------------|----------------------------------------|--------|----------------------------------------|
| `sec_edgar`      | 10-K / 20-F annual filings             | HTML   | Dense financial statement **tables**   |
| `worldbank`      | World Bank open economic reports       | PDF    | Charts, data tables, infographics      |
| `arxiv_qfin`     | Quant-finance / economics papers       | PDF    | Equations, plots, results tables       |
| `public_domain`  | Internet Archive finance/econ texts    | PDF    | **Scanned** image pages (OCR path)     |
| `annual_reports` | annualreports.com investor reports     | PDF    | Glossy charts, photos, multi-column    |
| `open_books`     | Open-license / rights-cleared books    | PDF    | Long-form prose (seed-file driven)     |

Default quotas sum to 200 (`DEFAULT_QUOTAS` in `acquire.py`). The four API sources
(edgar/worldbank/arxiv/public_domain) are the reliable backbone; `annual_reports`
scrapes and `open_books` is seed-driven.

### Seed files (things you add yourself)
- `downloaders/annual_reports_seed.txt` — direct annual-report PDF URLs.
- `downloaders/open_books_seed.txt` — open-license textbooks or **book PDFs you hold
  rights to**. This is the lawful alternative to scraping copyrighted ebooks, and it
  keeps the corpus redistributable.

Both seed files ship fully commented out — the acquirer is opt-in by design.

## Design notes
- Dedup by URL **and** by SHA-256 content hash (no dup files even across sources).
- Per-source rate limiting; honest `User-Agent` with contact email.
- One bad document never kills a run; one bad source never kills the batch.
- Manifest writes are atomic (temp file + rename).
- `CONTACT_EMAIL` has **no default**. `sec_edgar` refuses to run without it rather
  than sending someone else's address on your behalf.

## How the corpus is consumed

`ingest.py` handles every format this acquirer produces — there is no separate
"phase 2" to wait for:

| Acquired format | Parser | What survives into the index |
|---|---|---|
| HTML (SEC filings) | BeautifulSoup + `pandas.read_html` | Each `<table>` → Markdown, narrative text kept separate |
| Text PDF (World Bank, arXiv) | PyMuPDF + `page.find_tables()` | Page text + native tables → Markdown |
| Scanned PDF (Internet Archive) | OCR fallback (`pytesseract` / `rapidocr`) | Text recovered from image-only pages |

See `utils/parsing.py`. Table chunks repeat their header row on every split so a
financial table never loses its column labels mid-chunk (`utils/chunking.py`).
