# Corpus validation

6 unique PDF hashes; 1240 pages; 4959 child chunks; 2842 parents. All page texts matched independent extraction with PyMuPDF 1.26.7; all spans and parent links passed. Original extraction used 1.26.5.

30 sampled pages visually screened (five per report); no claim of human line-by-line review. Tables, transcript columns and raster graphics are not guaranteed to preserve structure. AAR1003 page 213 has raster-only appendix body; page 2 has no extracted text. Avoid image-dependent evidence.

Corrected AAR1901 adoption date to 2019-02-14 from its title page. Corpus version changed from `sha256:a8229ef5157b9ba49d95cf1ef5aa0cb870ee29dce5990d48e40c5ba2e4f5c319` to `sha256:1bba001e1e78dab59671001766e6201232da99667984165e620dfe5dfeec077e`; page texts and chunk files unchanged. Notify benchmark and retrieval owners before freezing versions.

Original PDFs excluded from Git. Download with `python -m app.corpus.build` using the pinned dependencies; the included JSONL files can be used directly.
