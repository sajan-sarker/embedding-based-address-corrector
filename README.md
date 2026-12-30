# Embedding-based Address Corrector

Corrects misspelled **district (জেলা)**, **thana (থানা)** and **post office (ডাকঘর)** names in Bangla addresses and
extracts the **post code (পোস্ট কোড)**. It is built for noisy, OCR-damaged addresses such as those on Bangladeshi NID
cards, and works on one address at a time or on a whole CSV file.

```text
Input:      রহমান মঞ্জিল, বাড়ি নং: ৩৪, ..., ডাকঘর: উতর - ১২৩০, উতরা পশ্চম, ঢাকা
Corrected:  রহমান মঞ্জিল, বাড়ি নং: ৩৪, ..., ডাকঘর: উত্তরা - ১২৩০, উত্তরা পশ্চিম, ঢাকা

district: ঢাকা | thana: উত্তরা পশ্চিম | post office: উত্তরা | post code: ১২৩০ | status: success
```

It combines [BGE-M3](https://huggingface.co/BAAI/bge-m3) embeddings, a ChromaDB store of 10,036 reference records and
Bangla character n-gram re-ranking. Everything runs locally, on a CPU or GPU. You can use it from the command line,
as a REST API or as a Python library.

**Contents:** [Quick start](#quick-start) · [Command line](#command-line) · [CSV format](#csv-format) ·
[REST API](#rest-api) · [Python](#python) · [How it works](#how-it-works) · [Configuration](#configuration) ·
[Reference data](#reference-data) · [Performance](#performance) · [Project structure](#project-structure) ·
[Troubleshooting](#troubleshooting)

## Quick start

You need Python (developed on 3.11), about 2.5 GB of disk space for the model, and an internet connection for the
first setup.

**1. Get the code and install the dependencies**

```bash
git clone https://github.com/sajan-sarker/embedding-based-address-corrector.git
cd embedding-based-address-corrector
python -m venv .venv
```

Activate the environment, then install:

```bash
.venv\Scripts\activate           # Windows
source .venv/bin/activate        # Linux / macOS

python -m pip install -r requirements.txt
```

On Windows with Git Bash, `bash setup_env.sh` creates the environment and installs the dependencies in one step.

**2. Download the model** (once; saved to `models/bge-m3`)

```bash
python scripts/download_embedder_model.py
```

If you skip this, the model is fetched from Hugging Face the first time it is needed. To download with a Hugging Face
token, copy `.env.example` to `.env` and set `HF_TOKEN`.

**3. Build the vector store** (once; takes around 15 minutes on a CPU)

```bash
python -m src ingest
```

This embeds the reference names into `chroma_db/`. If you skip it, the first command or API start does it instead.
Later starts reuse the stored embeddings.

**4. Correct an address**

```bash
python -m src correct "ডাকঘর: ধানমন্ডী, থানা: ধানমন্ডি, জেলা: ঢাকা"
```

Run all commands from the project root.

## Command line

```bash
# One address
python -m src correct "<address>"                     # readable result with every candidate
python -m src correct "<address>" --json              # full result as JSON

# A CSV file
python -m src csv addresses.csv                       # writes addresses_corrected.csv
python -m src csv addresses.csv -o result.csv --details
python -m src csv data.csv --id-column add_id --address-column full_address

# Reference data
python -m src ingest                                  # re-embeds only what changed
python -m src ingest --force                          # re-embeds everything
```

| Option | Commands | Meaning |
|---|---|---|
| `--n-results N` | `correct`, `csv` | candidates per field |
| `--padding N` | `correct`, `csv` | extra characters in the n-gram window |
| `--chunk-size N` | `csv` | addresses processed per chunk |
| `--threads N` | all | CPU threads for the model |
| `--workers N` | all | processes for batch re-ranking (`1` = off) |

`--threads` and `--workers` go **before** the command: `python -m src --threads 8 --workers 4 csv addresses.csv`.
Defaults come from [`config.yaml`](config.yaml).

## CSV format

**Input:** a UTF-8 CSV (Excel: "CSV UTF-8") with an id column and an address column.

```csv
id,address
1,"ঠিকানা: গ্রাম/রাস্তা: ধূমঘাট উত্তর ধুমঘাট, ডাকঘর: ধুমঘাট - ৯৪৫০, শ্যামগর, সাতক্ষরা"
2,"বাড়ি ১৫, গুলশান এভিনিউ, গুলসান, ঢাকা"
3,"ময়মনসিংহ"
```

Columns are detected by name (`id`, `add_id`, `sl`, ... and `address`, `full_address`, `ঠিকানা`, ...). If no name
matches, the first column is the id and the second the address. Quote addresses that contain commas.

**Output:** the same rows in the same order. The file is UTF-8 with a BOM, so Excel shows Bangla correctly.

| id | address | district | thana | post_office | post_code | status |
|---|---|---|---|---|---|---|
| 1 | ... | সাতক্ষীরা | শ্যামনগর | ধুমঘাট শ্রীলতলা | ৯৪৫০ | `success` |
| 2 | ... | ঢাকা | গুলশান | গুলশান | ১২১২ | `partial` |
| 3 | ... | ময়মনসিংহ | | ময়মনসিংহের | ২২০০ | `failed` |

### Status

| Status | Meaning |
|---|---|
| `success` | all four values came from the address |
| `partial` | all four are filled, but the post office and/or post code came from a [fallback](#4-fallbacks) |
| `failed` | at least one value is missing; its cell is empty |

`success` means every value was read from the address and matched to a reference name. It does not guarantee that the
match is right, so check the scores (`--details`) when accuracy matters.

`--details` adds the columns `corrected_address`, `missing`, `fallbacks`, `best_guess`, `district_score`,
`thana_score`, `post_office_score` and `error`. A row that cannot be processed, such as an empty address, is written
as `failed` with its `error` and does not stop the file.

## REST API

```bash
python -m uvicorn app.main:app --port 8001
```

The server starts immediately and loads the model in the background. Until `GET /api/health` reports `ready`,
correction requests return `503`. Interactive documentation is at <http://localhost:8001/docs>.

The API has no authentication. Put it behind your own access control before exposing it beyond your machine.

```bash
curl -X POST http://localhost:8001/api/correct \
  -H "Content-Type: application/json" \
  -d '{"address": "বাড়ি ১৫, গুলশান এভিনিউ, গুলসান, ঢাকা"}'
```

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | status, model, device, collection counts, defaults |
| POST | `/api/correct` | correct one address: `{address, n_results?, padding?}` |
| POST | `/api/correct/stream` | the same, streaming each step as NDJSON (`log` lines, then one `result` or `error`) |
| POST | `/api/correct/batch` | correct up to 5,000 addresses: `{addresses: [...], n_results?, padding?}` |
| POST | `/api/jobs` | start a CSV job; the request body is the CSV file |
| GET | `/api/jobs` | list jobs |
| GET | `/api/jobs/{id}` | job status and progress |
| GET | `/api/jobs/{id}/rows` | processed rows so far (`offset`, `limit`, `status`) |
| GET | `/api/jobs/{id}/download` | the output CSV, once the job is `done` |
| POST | `/api/jobs/{id}/cancel` | cancel a job |
| DELETE | `/api/jobs/{id}` | remove a job |
| POST | `/api/ingest` | reload the reference data. `{}` re-embeds everything; `{"force": false}` only what changed |
| GET | `/api/locations` | reference names per field |
| GET | `/api/logs` | server logs (`after_id`, `limit`) |
| GET | `/api/startup-logs` | model loading and ingestion log |

### CSV jobs

```bash
curl -X POST "http://localhost:8001/api/jobs?filename=addresses.csv&details=true" \
  -H "Content-Type: text/csv" --data-binary @addresses.csv
curl http://localhost:8001/api/jobs/<id>
curl -o result.csv http://localhost:8001/api/jobs/<id>/download
```

`POST /api/jobs` also accepts `id_column`, `address_column`, `n_results` and `padding` as query parameters. Two jobs
run at once by default and the rest wait in a queue. The server remembers about 50 jobs and forgets them when it
restarts; their CSV files stay in `outputs/`.

### Response

Main fields of the `/api/correct` response:

| Field | Content |
|---|---|
| `corrected_address` | the address with the corrected names in place |
| `output` | the accepted district, thana, post office and post code (`null` = missing); same values as the CSV |
| `corrections` | the best match for every field, even if it was not accepted |
| `status`, `missing`, `fallbacks` | see [Status](#status); e.g. `{"post_office": "thana", "post_code": "database"}` |
| `fields` | per field: extracted value, source, filter, scores and all candidates |
| `post_code` | value, source and position in the address |
| `segments` | the corrected address split into plain and replaced text, for highlighting |
| `timings_ms`, `logs` | time per stage and the step-by-step log |

### Web UI

The UI is a separate React app in the parent workspace (`../frontend`) and is not part of this repository. If you have
the full workspace, run `..\start-all.ps1 address` from the project root to start this API and the UI, then open
<http://localhost:5173>.

## Python

```python
from src import AddressCorrector, get_settings

corrector = AddressCorrector.from_settings(get_settings())

result = corrector.correct("বাড়ি ১৫, গুলশান এভিনিউ, গুলসান, ঢাকা")
print(result["output"], result["status"])

# Many addresses: much faster than calling correct() in a loop
rows = corrector.correct_many(["...", "..."], details=False)
```

[`INFERENCE.ipynb`](INFERENCE.ipynb) walks through a correction step by step.

## How it works

```mermaid
flowchart LR
    A[Address] --> B[Extract fields<br/>and post code]
    B --> C[Embed<br/>BGE-M3]
    C --> D[District<br/>search + re-rank]
    D --> E[Thana, post office<br/>search in that district<br/>+ re-rank]
    E --> F[Fallbacks<br/>and status]
    F --> G[Corrected address]
```

### 1. Extract

The address is split into parts at commas, `।` and `;`. Each value is then found as follows:

- **By label:** `থানা: উতরা পশ্চম` gives `উতরা পশ্চম`.
- **By position:** without a label, the district is the last part and the thana is the last part left after it, as in
  NID addresses. City corporation (`সিটি করপোরেশন`) and pourashava (`পৌরসভা`) parts are skipped. If the address ends
  with a city corporation, the city's name is used as the district.
- **By post code:** without a readable `ডাকঘর:` label, the post office is the name in front of the post code
  (`মির্জাপুর-১৭০৩`). This also handles OCR-damaged labels such as `ভাকখর`.
- **Otherwise,** the rest of the address is used as the search text.

The **post code** is a group of exactly 4 **Bangla** digits. English digits and longer or shorter numbers are ignored,
and so are house, road, flat and ward numbers. If there are several groups, one after a post code label wins, then one
in or right after the post office part, then a part that is only a number, then any other.

### 2. Search

Each value is embedded as `label: value`, the same format as the stored names. The district is searched first. Thana
and post office are then searched only among the records of the corrected district, which keeps names that exist in
several districts apart. Searches are exact (cosine similarity, in memory); ChromaDB is the persistent store.

### 3. Re-rank

The top candidates are compared with the extracted text by the Bangla character unigrams and bigrams they share:

```text
score = 0.3 × n-gram score + 0.7 × vector similarity
```

The candidate with the most matches gets an n-gram score of 1.0. In the example at the top, vector search alone picks
`উত্তরা পূর্ব` for `উতরা পশ্চম`; re-ranking corrects that to `উত্তরা পশ্চিম`.

A value read from the address by label, position or post code is always accepted. One found only by searching the rest
of the address must match at least 80% of the candidate's n-grams (`fallback_min_coverage`). Otherwise it is reported
only as a best guess.

### 4. Fallbacks

- **Post office** not found: the corrected thana name is used, because a thana's main post office usually shares its
  name. This holds for 685 of the 880 thanas.
- **Post code** not in the address: it is looked up by district and post office. If a post office has several codes,
  the smallest is used.

A post code written in the address is never overridden. The looked-up code is an estimate: in the sample file
`data/Data 1_corrected.csv` it equals the written code in about 75% of the rows that have both (418 of 561).

## Configuration

Settings live in [`config.yaml`](config.yaml). Environment variables, including those in `.env`, override them.

| Key | Variable | Default | Meaning |
|---|---|---|---|
| `embedding.model` | `EMBEDDING_MODEL` | `BAAI/bge-m3` | model id |
| `embedding.model_path` | `EMBEDDING_MODEL_PATH` | `models/bge-m3` | local copy, used if the folder exists |
| `embedding.device` | `EMBEDDING_DEVICE` | auto | `cpu`, `cuda`, ... |
| `embedding.batch_size` | `EMBED_BATCH_SIZE` | `32` | texts per model call |
| `embedding.cache_size` | `EMBED_CACHE_SIZE` | `50000` | query embeddings kept in memory (~4 KB each) |
| `chroma_path` | `CHROMA_PATH` | `chroma_db` | vector store folder |
| `data_path` | `DATA_PATH` | `data/bangladesh_addresses_data.json` | reference records |
| `correction.n_results` | `N_RESULTS` | `30` | candidates per field |
| `correction.padding` | `NGRAM_PADDING` | `0` | extra characters in the n-gram window |
| `correction.sliding_weight` | `SLIDING_WEIGHT` | `0.3` | weight of the n-gram score |
| `correction.similarity_weight` | `SIMILARITY_WEIGHT` | `0.7` | weight of the vector similarity |
| `correction.fallback_min_coverage` | `FALLBACK_MIN_COVERAGE` | `0.8` | name match needed without a label or position |
| `performance.threads` | `NUM_THREADS` | all cores | CPU threads for the model |
| `performance.rerank_workers` | `RERANK_WORKERS` | all cores | processes for batch re-ranking (`1` = off) |
| `batch.chunk_size` | `BATCH_CHUNK_SIZE` | `128` | addresses per chunk |
| `batch.max_concurrent_jobs` | `BATCH_MAX_JOBS` | `2` | CSV jobs run at once by the API |
| `batch.max_upload_mb` | `BATCH_MAX_UPLOAD_MB` | `100` | largest CSV upload |
| `batch.output_dir` | `BATCH_OUTPUT_DIR` | `outputs` | API job results |
| `cors_origins` | `CORS_ORIGINS` | `localhost:5173`, `127.0.0.1:5173` | allowed browser origins (comma-separated in the variable) |

Relative paths start at the project root.

## Reference data

The app reads [`data/bangladesh_addresses_data.json`](data/bangladesh_addresses_data.json), which is generated from
[`data/bangladesh_addresses_data.csv`](data/bangladesh_addresses_data.csv):

```json
{"add00001": {"add_id": "add00001", "data": {"district": "কক্সবাজার", "thana": "উখিয়া", "post office": "উখিয়া", "post_code": "৪৭৫০"}}}
```

It becomes three ChromaDB collections. Names that exist in several districts are stored once per district.

| Collection | Example document | Records |
|---|---|---|
| `district` | `জেলা: ঢাকা` | 64 |
| `thana` | `থানা: উত্তরা পশ্চিম` | 880 |
| `post_office` | `ডাকঘর: উত্তরা` | 9,736 |

### Updating it

1. Stop the API server.
2. Edit the **CSV**, not the JSON (columns `add_id, district, thana, post office, post_code`).
3. Check it: `python scripts/csv_to_json.py --dry-run`
4. Apply it: `python scripts/csv_to_json.py`

Step 4 backs up the old JSON to `data/backups/`, drops duplicate rows, writes the new JSON and re-embeds the changed
collections (around 15 minutes on a CPU if all of them changed). Then start the API again.

Alternative spellings of four districts (`চাপাই`, `নগাঁও`, `নেত্রকোনা`, `রাঙামাটি`) are merged into the standard names on
load; see `DISTRICT_ALIASES` in [`src/locations.py`](src/locations.py).

## Performance

Nearly all the time goes into the embedding model. Batches are fast because repeated values are embedded only once,
correctly spelled names reuse the stored embeddings, and the next chunk is embedded while the current one is searched
and re-ranked. Single and batch corrections run the same code.

Earlier measurements on a 4-core / 8-thread laptop CPU (i5-1135G7) with 300 synthetic noisy NID-style addresses:

| Mode | Addresses / s |
|---|---|
| One address at a time, before batching and caching | 1.7 |
| CSV, nothing cached | 8.5 |
| CSV, spellings already cached | 450+ |

Accuracy on the same set was 99.3% for districts, 97.0% for thanas and 96.7% for post offices. The addresses are
synthetic, and the benchmark is not included in this repository, so expect different results on real data.

## Project structure

```text
config.yaml                    settings
app/                           FastAPI service
  main.py                      endpoints
  jobs.py                      background CSV jobs
  schemas.py                   request models
src/                           core library
  pipeline.py                  AddressCorrector: the full correction flow
  extraction.py                field and post code extraction
  embedding.py                 BGE-M3 wrapper with cache
  vector_store.py              ChromaDB storage, ingestion and in-memory search
  rerank.py, text_units.py     n-gram re-ranking
  locations.py                 reference data loading
  batch.py                     CSV reading, writing and batch processing
  config.py                    settings loader
  trace.py, log_buffer.py      step logs and server logs
  __main__.py                  command line
scripts/
  download_embedder_model.py   saves the model locally
  csv_to_json.py               rebuilds the reference JSON from the CSV and re-embeds it
  json_to_csv.py               the reverse
  filter_post_offices.py       removes CSV rows with excluded words (edits the CSV in place by default)
  column_distribution.py       value statistics per CSV column
  download_address_data.py     collects public address data into data/bangladesh_addresses.json
data/                          reference data, its sources and backups
notebooks/prepare_data.ipynb   data preparation
INFERENCE.ipynb                library walkthrough
vector_db_ingestion.ipynb      early exploration (own store: chroma_db_notebook/)

models/, chroma_db/, outputs/  generated, not in git
```

## Troubleshooting

| Problem | Solution |
|---|---|
| The first start takes many minutes | It is embedding the reference data. This happens once, and again when the data or model changes. |
| The API returns `503` | The model is still loading or failed to load; see `/api/health` and `/api/startup-logs`. |
| `The CSV is not UTF-8 encoded` | Save the file as "CSV UTF-8" in Excel. |
| The wrong CSV columns are used | Pass `--id-column` and `--address-column`. |
| The post code is not found | It must be exactly 4 Bangla digits (`১২৩০`, not `1230`). |
| Edited reference data has no effect | Run `python scripts/csv_to_json.py`, then restart the API. |
| The vector store seems damaged | Stop the API, delete `chroma_db/` and run `python -m src ingest`. |

## License

[Apache License 2.0](LICENSE)
