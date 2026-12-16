# Data sources

What each source is, where it comes from, and what to watch out for. All sources were checked on 10 Nov 2026.
Patent corpora are large (tens of GB), so they are not in git: each section says how to download them.
This folder includes the PatentsView documentation (`patentsview/`) and a synthetic sample (`sample/`).

**[Shared data folder](https://alumnisssup-my.sharepoint.com/:f:/g/personal/angelo_cuzzola_santannapisa_it/IgCxO212c1bpSK1V5KkmrVQSAayGI-TAIDr7LcWvNMWPHSI?e=A7oULv).** It holds a ready-made extract of PatentsView in Parquet: every US patent
granted and every application published in 2024–2025, with titles, abstracts, claims, CPC codes and full
descriptions, plus every semiconductor patent and application from 1976 to 2025 with titles, abstracts, claims and
CPC codes, and a copy of the AI Patent Dataset (section 6). Its `MANIFEST.md` lists the files, the row counts and
how the extract was built.

| Source | Text | Coverage | Size | Access | Licence |
|---|---|---|---|---|---|
| [1. PatentsView final release: metadata and abstracts](#1-patentsview-final-release-metadata-and-abstracts) | title, abstract | US grants 1976–2024, US applications 2001–2024 | 33 GB zipped, 72 files | Zenodo, no login | CC BY 4.0 |
| [2. PatentsView final release: claims](#2-patentsview-final-release-claims) | claims | same | 18 GB zipped, 73 files | Zenodo, no login | CC BY 4.0 |
| [3. Harvard USPTO Patent Dataset (HUPD)](#3-harvard-uspto-patent-dataset-hupd) | title, abstract, claims, description | US applications filed 2004–2018 | 62 GB | Hugging Face, no login | CC BY-SA 4.0 |
| [4. EPO full-text data for text analytics](#4-epo-full-text-data-for-text-analytics) | title, abstract, description, claims | EP publications since 1978 | ~210 GB unzipped | Google Cloud bucket, user pays download | CC BY 4.0 |
| [5. Google Patents Public Data (BigQuery)](#5-google-patents-public-data-bigquery) | title, abstract, claims, description | worldwide | ~0.9 TB table | BigQuery, Google account | CC BY 4.0 |
| [6. USPTO AI Patent Dataset (AIPD 2023)](#6-uspto-ai-patent-dataset-aipd-2023) | none (scores) | US grants and applications 1976–2023 | 818 MB zipped CSV | shared data folder, or USPTO account with MFA | US government data |

[7. Patent classifications and the semiconductor sector](#7-patent-classifications-and-the-semiconductor-sector)
explains a recent change in the CPC that affects any semiconductor subset.

---

## 1. PatentsView final release: metadata and abstracts

**What.** Bibliographic data on US patents: titles, abstracts, dates, classifications (CPC, IPC, USPC, WIPO
technology fields), assignees, inventors, locations and citations. Granted patents are in `g_*` files; pre-grant
publications (published applications) are in `pg_*` files.

**Provider.** United States Patent and Trademark Office (USPTO), PatentsView. Final release of 31 Dec 2024,
published on Zenodo on 1 Jul 2025.

**Files.** 72 files, 33.1 GB zipped, one zipped TSV per table. The ones closest to this project:

| File | Zipped | Content |
|---|---|---|
| `g_patent.tsv.zip` | 223 MB | one row per granted patent: `patent_id`, `patent_type`, `patent_date`, `patent_title`, `wipo_kind`, `num_claims`, `withdrawn`, `filename` |
| `g_patent_abstract.tsv.zip` | 1.6 GB | `patent_id`, `patent_abstract` |
| `g_cpc_current.tsv.zip` | 485 MB | current CPC codes per patent (one row per code, `cpc_sequence` 0 = first) |
| `g_cpc_title.tsv.zip` | 6 MB | titles of CPC subclasses and groups (110 MB unzipped) |
| `g_wipo_technology.tsv.zip` | 52 MB | WIPO technology sector and field (35 fields) per patent |
| `pg_published_application.tsv.zip` | 288 MB | one row per published application: `pgpub_id`, `application_id`, dates, title and kind |
| `pg_published_application_abstract.tsv.zip` | 1.5 GB | `pgpub_id`, `application_abstract` |
| `pg_cpc_current.tsv.zip`, `pg_wipo_technology.tsv.zip` | 969 MB, 54 MB | as above, for applications |
| `pg_granted_pgpubs_crosswalk.tsv.zip` | 108 MB | links `pgpub_id` and `application_id` to the granted `patent_id` |

The data dictionaries and the release README are copied unchanged in `patentsview/`:
`Granted Data Dictionary _ PatentsView.pdf`, `Pre-Grant Data Download Dictionary _ PatentsView.pdf`, `_README.pdf`.

**Coverage and granularity.** Granted patents from 1976, published applications from 2001, both through
31 Dec 2024. One row per patent (or application), per classification code, per claim and so on.

**Format.** Zip archives each holding one TSV file, UTF-8, with a header row. Every field is in double quotes.

**Licence and citation.** CC BY 4.0. Cite as:

- United States Patent and Trademark Office (2025). *Final release of PatentsView metadata, pre-grant and granted
  (12/31/2024)*. Zenodo. https://doi.org/10.5281/zenodo.15783125

**How to get it.** https://zenodo.org/records/15783125, no login. A single file can be fetched with
`https://zenodo.org/records/15783125/files/<file name>?download=1` (e.g. with `curl -L` or `wget`). The
record's file list with sizes and checksums is at https://zenodo.org/api/records/15783125.

**Quirks.**
- This is a frozen snapshot: nothing after 2024 will be added. PatentsView's live data moved to the USPTO Open
  Data Portal (data.uspto.gov), which needs a USPTO.gov account with multi-factor authentication and asks for a
  captcha for each file; the release of 10 Apr 2026 there runs to 31 Dec 2025 and is the source of the shared
  data folder. The PatentSearch
  API was down when checked (1 Nov 2026).
- `patent_id` is text, not a number: design, plant and reissue patents have prefixes (`D345393`, `PP25533`,
  `RE…`). Read it as a string. `pgpub_id` is an 11-digit publication number (year + 7 digits).
- Granted patents and applications use different identifiers; the crosswalk file links them. The same invention
  can appear in both sets.
- "Current" CPC means the classification as of the release date (Dec 2024), not at grant. See section 7.

---

## 2. PatentsView final release: claims

**What.** Full text of every claim of US granted patents and published applications, with the claim it depends on.

**Provider.** USPTO, PatentsView, release of 31 Dec 2024, published on Zenodo on 21 Mar 2025.

**Files.** 73 files, 18.4 GB zipped. One file per year:

- `g_claims_YYYY.tsv.zip`, granted patents, 1976–2024, by grant year (65–400 MB zipped per year);
- `pg_claims_YYYY.tsv.zip`, published applications, 2001–2024, by publication year (63–456 MB per year).

Columns: `patent_id` (or `pgpub_id`), `claim_sequence`, `claim_text`, `dependent`, `claim_number`, `exemplary`
(granted only).

**Format.** As in section 1 (zipped, quoted TSV with a header).

**Licence and citation.** CC BY 4.0. Cite as:

- United States Patent and Trademark Office (2025). *PatentsView full-text of claims for 12/31/2024 release,
  granted and pre-grant*. Zenodo. https://doi.org/10.5281/zenodo.15062183

**How to get it.** https://zenodo.org/records/15062183, no login, same download pattern as section 1.

**Quirks.**
- `claim_text` contains line breaks inside the quotes, so reading the file line by line breaks records. Use a
  parser that handles quoted fields (e.g. `pandas.read_csv(..., sep="\t")` or Python's `csv` module).
- `dependent` holds the claim referred to (e.g. `claim 1`) and is empty for independent claims.
- `claim_text` starts with the claim number (`"1. A computer system comprising: …"`).
- `claim_sequence` starts at 0 in the granted files we looked at (2024); the dictionary says 1 for applications.
- Files are split by grant or publication year, not filing year.

---

## 3. Harvard USPTO Patent Dataset (HUPD)

**What.** English-language US patent applications as filed by the applicant (not the final granted text), with
title, abstract, claims, full description, CPC and IPC labels and the examination outcome. 34 fields per
application.

**Provider.** Suzgun, Melas-Kyriazi, Sarkar, Kominers and Shieber (Harvard), on Hugging Face as `HUPD/hupd`.

**Files** (on Hugging Face, last updated Oct 2022):

| File | Size | Content |
|---|---|---|
| `data/YYYY.tar.gz` | 2.6–5.6 GB per year | one JSON file per application, by filing year 2004–2018 |
| `data/all-years.tar` | 61.8 GB | all years |
| `data/sample-jan-2016.tar.gz` | 388 MB | all applications filed in January 2016 |
| `hupd_metadata_2022-02-22.feather` | 988 MB | metadata for all applications (no text) |

**Coverage and granularity.** About 4.5 million US utility applications filed 2004–2018. The 2018 file is much
smaller than the others (513 MB), so the last year is probably incomplete.

**Format.** JSON per application inside tar archives; metadata in Feather (read with `pandas.read_feather`).
Main text fields: `title`, `abstract`, `claims`, `background`, `summary`, `full_description`. Labels:
`main_cpc_label`, `cpc_labels`, `main_ipcr_label`, `ipcr_labels`, `decision`.

**Licence and citation.** CC BY-SA 4.0: anything you share that is derived from HUPD must carry the same licence.
Cite as:

- Suzgun, M., Melas-Kyriazi, L., Sarkar, S. K., Kominers, S. D. and Shieber, S. M. (2023). The Harvard USPTO
  Patent Dataset: A Large-Scale, Well-Structured, and Multi-Purpose Corpus of Patent Applications. *NeurIPS 2023
  Datasets and Benchmarks*. https://arxiv.org/abs/2207.04043

**How to get it.** https://huggingface.co/datasets/HUPD/hupd, no login and no gating. Download single files with
`huggingface_hub` (`hf_hub_download(repo_id="HUPD/hupd", repo_type="dataset", filename="data/2016.tar.gz")`)
or from the "Files" tab.

**Quirks.**
- The dataset card loads the data through a loading script (`hupd.py`). Version 4 of the `datasets` library no
  longer runs loading scripts; downloading the archives directly avoids the problem.
- Texts are the applications as filed, so claims can differ from the granted claims in section 2.
- `claims` is one string per application, with all claims together.
- CPC labels are those at the time the dataset was built (2021–2022).

---

## 4. EPO full-text data for text analytics

**What.** The text of all European patent publications (applications and granted patents): title, abstract,
description, claims, amended claims and search reports. No bibliographic data (no applicants, dates of filing or
classification codes).

**Provider.** European Patent Office (EPO).

**Files.** About 37 tab-separated text files of 5–8 GB each, about 210 GB in total (some sources say 230 GB),
named `EPnn00000.txt`; each holds the publications of 100,000 publication numbers. The bucket has one subfolder per
annual edition (named like `2021week05`).

**Coverage and granularity.** EP-A publications (applications) from 1978, EP-B (granted patents) from 1980,
about 5.8 million publications in the first edition. Updated once a year, at the end of January. One line per
text part of a publication.

**Format.** Each line: publication authority (`EP`), 7-digit publication number, kind code (A1, A2, B1, …),
publication date (`YYYY-MM-DD`), language (`en`, `de`, `fr`), text type (`TITLE`, `ABSTR`, `DESCR`, `CLAIM`,
`AMEND`, `ACSTM`, `SRPRT`, `PDFEP`), a small integer that makes the key unique, and the text, which keeps its XML
tags. Lines end in CR/LF.

**Licence and citation.** CC BY 4.0. Give credit to the European Patent Office, link to the licence and say
whether you changed the data. Cite as: European Patent Office, *EP full-text data for text analytics*, edition
used.

**How to get it.** Google Cloud Storage bucket `gs://ep-fulltext-for-text-analytics`
(https://console.cloud.google.com/storage/browser/ep-fulltext-for-text-analytics/). The data is free but you need a
Google account with a billing project, and Google charges the download to that project. Example:
`gsutil -u <your-project> ls gs://ep-fulltext-for-text-analytics`. User guide:
https://link.epo.org/web/ep_full_text_data_for_text_analytics-user_guide_v1.4_en.pdf. The old product page
(epo.org, `text-analytics`) returned "not found" on 10 Nov 2026.

**Quirks.**
- Text is in the language of the proceedings; titles and the claims of granted patents are in all three
  official languages (English, German, French). Filter on the language field.
- An application and its granted patent share the publication number but have different kind codes (A1 vs B1).
- Applications filed through the PCT route and already published by WIPO are not republished, so they have little
  or no text here.
- Classification codes must be joined from another EPO source (PATSTAT, OPS) or from Google Patents (section 5).

---

## 5. Google Patents Public Data (BigQuery)

**What.** Worldwide patent publications with bibliographic data, CPC codes and, where available, text.

**Provider.** Google, with data from IFI CLAIMS Patent Services.

**Table.** `patents-public-data.patents.publications`. Relevant fields: `publication_number`, `country_code`,
`title_localized`, `abstract_localized`, `claims_localized`, `description_localized`, `cpc` (with `code`,
`inventive`, `first`), `priority_date`, `filing_date`, `publication_date`. The text fields are lists of
(`text`, `language`) pairs.

**Coverage.** All major patent offices. Claims and descriptions are available mainly for US publications
(descriptions cut at about 9 MB). The table is around 0.9 TB.

**Format.** BigQuery table; query with SQL from the console, `bq` or the Python client
(`google-cloud-bigquery`).

**Licence and citation.** CC BY 4.0. Cite as: Google Patents Public Data, provided by IFI CLAIMS Patent Services
and Google, used under CC BY 4.0.

**How to get it.** Google Cloud console, BigQuery, project `patents-public-data`. The free BigQuery sandbox needs a
Google account but no payment card and allows 1 TiB of queries per month.

**Quirks.**
- BigQuery charges by the bytes scanned in the columns you select. One query that touches `claims_localized` or
  `description_localized` over the whole table can use most of the monthly 1 TiB. Selecting only the columns and
  rows you need keeps the cost down.
- Google archived the documentation repository (github.com/google/patents-public-data) on 18 Apr 2026. Whether
  the table is still updated was not checked.

---

## 6. USPTO AI Patent Dataset (AIPD 2023)

**What.** For every US patent and pre-grant publication, a machine-learning score for whether it contains each of
eight AI components (machine learning, evolutionary computation, natural language processing, speech, vision,
knowledge processing, planning and control, AI hardware), with binary predictions at three thresholds.

**Provider.** USPTO, Office of the Chief Economist.

**Files.** `ai_model_predictions.csv.zip` (818 MB zipped, 3.0 GB unzipped, file released 3 Feb 2026), also in
Stata format. Columns: `doc_id`, `flag_patent` (1 = granted patent, 0 = pre-grant publication), `pub_dt`, `appl_id`,
then for each component a score `ai_score_*` and predictions `predict50_*`, `predict86_*`, `predict93_*` (0/1 at
three thresholds), plus `predict*_any_ai`.

**Coverage and granularity.** 15.4 million US patents and pre-grant publications, 1976–2023. One row per document.
The 2023 version was corrected on 8 Jan 2025.

**Licence and citation.** US government data; the USPTO asks users to cite:

- Pairolero, N. A., Giczy, A. V., Torres, G., Islam Erana, T., Finlayson, M. A. and Toole, A. A. (2025). The
  artificial intelligence patent dataset (AIPD) 2023 update. *Journal of Technology Transfer*.
- Giczy, A. V., Pairolero, N. A. and Toole, A. A. (2022). Identifying artificial intelligence (AI) invention: a
  novel AI patent dataset. *Journal of Technology Transfer* 47, 476–505. https://doi.org/10.1007/s10961-021-09900-2

**How to get it.** https://www.uspto.gov/ip-policy/economic-research/research-datasets/artificial-intelligence-patent-dataset,
files at https://data.uspto.gov/bulkdata/datasets/ecopatai. Since June 2026 downloads need a USPTO.gov account
with multi-factor authentication, which can be hard to set up from outside the US. A copy of the file is in the
shared data folder (`aipd/`). The USPTO stopped maintaining the dataset on 1 Nov 2025, so there will be no update
beyond 2023.

**Quirks.**
- The scores say which AI techniques a patent involves, not what role AI plays in the invention.
- The AI-hardware component is the least accurate of the eight, according to its authors.

---

## 7. Patent classifications and the semiconductor sector

The Cooperative Patent Classification (CPC) is revised several times a year, and patent offices reclassify old
patents to the current scheme. On 1 Jan 2026 subclass **H01L** (semiconductor devices) was deleted and its content
moved to the subclasses of **H10** (H10B, H10D, H10F, H10H, H10K, H10N, and the new H10P and H10W).

- The Zenodo release (sections 1–2, Dec 2024) uses the classification before the change: H01L is the main
  semiconductor subclass there.
- In the Open Data Portal release of Apr 2026 (the source of the shared data folder), most semiconductor patents
  carry H10 codes, including H10P and H10W, back to 1976. H01L codes still appear, mainly in groups H01L21, H01L23,
  H01L25 and the indexing codes H01L2224 and H01L2924; 9,087 granted patents have an H01L code but no H10 code.
- A semiconductor subset defined by CPC codes therefore depends on the release. The shared data folder uses any
  current code in H01L or H10.

CPC scheme and concordance tables (free): https://www.cooperativepatentclassification.org.
