"""End-to-end address correction: extract -> embed -> vector search -> sliding re-rank -> compose.

Fields are corrected in order (district, thana, post office). Each value comes from its label
("থানা: ..."); without one, district and thana are taken by position: the district is the last
comma-separated part, and once it is removed the thana is the last remaining part (city corporation /
pourashava parts skipped), as in NID addresses "..., ডাকঘর: X - ১২০৭, <thana>, <city corp>, <district>".
A field with neither falls back to the address left after removing the parts the other fields took.
District is searched over all districts; thana and post office have `filter_by="district"`, so they
only search the records whose district metadata matches the corrected district. For every field the
candidates are ranked by

    sliding_weight * sliding n-gram score + similarity_weight * vector similarity.

Fallbacks, applied after the search:
- post office: when none was found in the address, the corrected thana name is written in its place
  (in Bangladesh the thana's main post office usually has the thana's name);
- post code: taken from the address text (4 Bangla digits standing together, found with a sliding
  window, see `extract_post_code`). Only when the address has none is it looked up in the reference
  data by (corrected district, post office), the smallest code when a post office has several.
A row is "success" when all four values came from the address, "partial" when all four are filled but
at least one came from a fallback, and "failed" when any value is still missing.

`correct()` handles one address with a detailed step trace; `correct_many()` handles a batch through
the same code (a single address is a batch of one, so both give identical results). Batches are
faster per address because every query of the batch is embedded together (de-duplicated and cached),
the vector searches of all addresses that share a filter go to ChromaDB in one call, and large
re-ranking batches are spread over all CPU cores.
"""

import time
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .config import Settings
from .embedding import Embedder
from .extraction import (ExtractedCode, ExtractedField, address_parts, clean_text, extract_field, extract_post_code,
                         last_free_segment, post_office_before_code, split_segments)
from .locations import FieldSpec, display_name, load_fields, load_post_codes
from .rerank import rerank_many
from .text_units import char_units
from .trace import Trace
from .vector_store import LocationStore

OUTPUT_FIELDS = ("district", "thana", "post_office", "post_code")
STATUSES = ("success", "partial", "failed")


@dataclass
class _Plan:
    spec: FieldSpec
    extracted: ExtractedField | None
    source: str  # "label", "position" or "remaining"
    query_text: str = ""
    embedding: np.ndarray | None = None


@dataclass
class _Job:
    address: str
    trace: Trace
    n_results: int
    padding: int
    units: list[str] = field(default_factory=list)
    plans: list[_Plan] = field(default_factory=list)
    post_code: ExtractedCode | None = None
    fields_out: list[dict] = field(default_factory=list)
    by_collection: dict[str, dict] = field(default_factory=dict)
    post_code_out: dict | None = None
    post_office_out: dict | None = None  # the post office written to the output (found, or the thana fallback)


class AddressCorrector:
    def __init__(self, embedder: Embedder, store: LocationStore, settings: Settings):
        self.embedder = embedder
        self.store = store
        self.settings = settings
        self.fields = store.fields
        # (district, post office) -> post code, used only when the address has no post code
        self.post_codes = load_post_codes(settings.data_path)

    @classmethod
    def from_settings(cls, settings: Settings, trace: Trace | None = None) -> "AddressCorrector":
        trace = trace or Trace()
        trace.log("startup", f"Loading embedding model '{settings.model_name}'{f' on {settings.device}' if settings.device else ''}")
        with trace.timed("load_model") as timer:
            embedder = Embedder(settings.model_name, settings.device, settings.model_path, threads=settings.threads,
                                batch_size=settings.embed_batch_size, cache_size=settings.embed_cache_size)
        trace.log("startup", f"Model loaded from {embedder.source} on {embedder.device} in {timer['ms'] / 1000:.1f} s "
                  f"(dimension {embedder.dimension}, {embedder.threads} CPU threads)", level="success")

        fields = load_fields(settings.data_path)
        trace.log("startup", f"Loaded reference locations from {settings.data_path}: "
                  + ", ".join(f"{len(f.unique_records)} {f.title.lower()}" for f in fields),
                  data={f.collection: len(f.unique_records) for f in fields})

        trace.log("startup", f"Opening ChromaDB at {settings.chroma_path}")
        store = LocationStore(settings.chroma_path, embedder, fields)
        store.ensure_ingested(trace)
        corrector = cls(embedder, store, settings)
        corrector.seed_cache(trace)
        return corrector

    def seed_cache(self, trace: Trace) -> None:
        # The stored documents ("জেলা: ঢাকা", ...) are exactly the queries of correctly spelled fields,
        # so their embeddings are reused instead of running the model
        with trace.timed("seed_cache") as timer:
            for spec in self.fields:
                documents, embeddings = self.store.documents_with_embeddings(spec)
                pinned = self.embedder.pin(documents, embeddings)
        trace.log("startup", f"Seeded the query cache with {pinned} stored document embeddings in {timer['ms']} ms "
                  "(correctly spelled fields skip the model)", data=self.embedder.cache_info())

    def reingest(self, trace: Trace | None = None, force: bool = True) -> dict:
        trace = trace or Trace()
        with trace.timed("total"):
            # Reload the reference data so edits to the JSON since startup are what gets ingested
            fields = load_fields(self.settings.data_path)
            trace.log("ingest", f"Reloaded reference locations from {self.settings.data_path}: "
                      + ", ".join(f"{len(f.unique_records)} {f.title.lower()}" for f in fields),
                      data={f.collection: len(f.unique_records) for f in fields})
            self.store.fields = self.fields = fields
            self.post_codes = load_post_codes(self.settings.data_path)
            summary = self.store.ensure_ingested(trace, force=force)
            self.seed_cache(trace)
        trace.log("done", f"Ingestion finished in {trace.timings['total']} ms", level="success")
        return {"collections": summary, "timings_ms": trace.timings, "logs": trace.events}

    # ------------------------------------------------------------------ public API

    def correct(self, address: str, n_results: int | None = None, padding: int | None = None,
                trace: Trace | None = None) -> dict:
        """Correct one address; the result includes every candidate and the step-by-step trace."""
        return self.correct_many([address], n_results, padding, traces=[trace or Trace()])[0]

    def correct_many(self, addresses: list[str], n_results: int | None = None, padding: int | None = None,
                     traces: list[Trace] | None = None, details: bool = True) -> list[dict]:
        """Correct a batch of addresses. Without `traces`, per-address step logs are skipped (faster).
        `details=False` returns compact rows (see `compact`) instead of the full results."""
        jobs = self.prepare(addresses, n_results, padding, traces)
        self.resolve(jobs)
        return [self.finish(job, details) for job in jobs]

    # ------------------------------------------------------------------ stages
    # prepare (extract + embed) and resolve (search + re-rank + post code) are separate so the batch
    # runner can embed the next chunk while the current one is searched and re-ranked.

    def prepare(self, addresses: list[str], n_results: int | None = None, padding: int | None = None,
                traces: list[Trace] | None = None) -> list[_Job]:
        n_results = n_results or self.settings.n_results
        padding = self.settings.padding if padding is None else padding
        traces = traces or [Trace(quiet=True) for _ in addresses]
        jobs = [_Job(unicodedata.normalize("NFC", address or "").strip(), trace, n_results, padding)
                for address, trace in zip(addresses, traces)]
        for job in jobs:
            self._extract(job)

        # Every query of the batch in one cached, de-duplicated model call (the queries don't depend on
        # each other, only the search filters do)
        plans = [plan for job in jobs for plan in job.plans]
        start = time.perf_counter()
        embeddings, info = self.embedder.encode_cached([plan.query_text for plan in plans])
        ms = round((time.perf_counter() - start) * 1000, 2)
        for plan, embedding in zip(plans, embeddings):
            plan.embedding = embedding
        for job in jobs:
            job.trace.add_time("embed", ms)
            job.trace.log(
                "embed",
                f"Encoded {len(job.plans)} queries with {self.embedder.model_name} in {ms} ms"
                + (f" ({info['encoded']} through the model, {info['cached']} from the cache"
                   + (f", batch of {len(jobs)} addresses" if len(jobs) > 1 else "") + ")"),
                data={"queries": [plan.query_text for plan in job.plans], "dimension": self.embedder.dimension,
                      "cache": info},
            )
        return jobs

    def _extract(self, job: _Job) -> None:
        trace, address = job.trace, job.address
        trace.log("input", f"Received address ({len(address)} characters)",
                  data={"address": address, "n_results": job.n_results, "padding": job.padding})

        with trace.timed("tokenize") as timer:
            job.units = char_units(address)
        trace.log("tokenize", f"Split address into {len(job.units)} Bangla character units (non-Bangla characters dropped) in {timer['ms']} ms", data={"preview": job.units[:40]})

        # 1. Pull each value out of the address: "label: value" first, else by position (district = last
        # part, thana = last part once the district is removed); query in the stored documents' format
        with trace.timed("extract"):
            parts = address_parts(address)
            segments = split_segments(address, parts)
            labeled = {spec.collection: extract_field(address, spec.label, parts) for spec in self.fields}
            sources = {collection: "label" for collection in labeled}
            # The post code first: without a readable "ডাকঘর:" label, the post office is the name in front of it
            post_office = next((spec.label for spec in self.fields if spec.collection == "post_office"), "ডাকঘর")
            job.post_code = extract_post_code(address, post_office, parts)
            if "post_office" in labeled and labeled["post_office"] is None and job.post_code:
                labeled["post_office"] = post_office_before_code(address, job.post_code, parts, post_office)
                sources["post_office"] = "post code"
            used = [extracted for extracted in labeled.values() if extracted]
            for spec in self.fields:
                extracted, source = labeled[spec.collection], sources[spec.collection]
                if extracted is None and spec.positional:
                    extracted = last_free_segment(segments, used, address if spec.collection == "district" else None)
                    source = "position"
                    if extracted:
                        used.append(extracted)  # removed from the address for the fields after this one
                if extracted:
                    trace.log("extract", f"[{spec.title}] Found '{extracted.value}' by {source}" + {"label": f" ('{spec.label}:')", "post code": " (the name in front of the post code)"}.get(source, " (last remaining part of the address)"), data={"value": extracted.value, "span": [extracted.start, extracted.end], "source": source})
                job.plans.append(_Plan(spec, extracted, source))

            # Fields with neither a label nor a position search the address minus the parts already taken
            remaining = ", ".join(s.value for s in segments if not any(s.overlaps(u) for u in used)) or clean_text(address)
            for plan in job.plans:
                if plan.extracted:
                    plan.query_text = plan.spec.document(plan.extracted.value)
                else:
                    plan.source, plan.query_text = "remaining", remaining
                    trace.log("extract", f"[{plan.spec.title}] No '{plan.spec.label}:' label in the address; falling back to the remaining address as query", level="warning", data={"remaining": remaining})

        if job.post_code:
            code = job.post_code
            trace.log("extract", f"[Post code] Found '{code.value}' ({code.how}): 4 Bangla digits together", level="success",
                      data={"value": code.value, "span": [code.start, code.end], "how": code.how})
        else:
            trace.log("extract", "[Post code] No 4 Bangla digits together in the address", level="warning")

    def resolve(self, jobs: list[_Job]) -> None:
        # Search + re-rank the fields of every job (the post code was already taken from the text)
        settings = self.settings
        for index, spec in enumerate(self.fields):
            # 2. Vector search, filtered by an already corrected field when the spec asks for it. Jobs that
            # share a filter (e.g. every address in ঢাকা) are searched in one ChromaDB call.
            groups: dict[tuple, list] = defaultdict(list)
            total = self.store.count(spec)
            for job in jobs:
                plan = job.plans[index]
                where, filter_fallback = self._filter_for(spec, job.by_collection, job.trace)
                searched = self.store.count(spec, where) if where else total
                if where and not searched:
                    filter_fallback = f"no records match {where}"
                    job.trace.log("filter", f"[{spec.title}] No records with {where}; searching all {total} records", level="warning")
                    where, searched = None, total
                key = tuple(sorted((where or {}).items()))
                groups[key].append((job, plan, where, filter_fallback, searched))

            items, candidate_lists = [], []
            for key, members in groups.items():
                start = time.perf_counter()
                results = self.store.query_many(spec, np.stack([plan.embedding for _, plan, *_ in members]),
                                                max(job.n_results for job, *_ in members), members[0][2])
                ms = round((time.perf_counter() - start) * 1000, 2)
                for member, candidates in zip(members, results):
                    job = member[0]
                    candidates = candidates[:job.n_results]
                    job.trace.add_time("vector_search", ms)
                    self._log_search(job, spec, member, candidates, total, ms, len(members))
                    items.append(member)
                    candidate_lists.append(candidates)

            # 3. Character n-gram sliding of the candidate names over the extracted value (the remaining
            # address when there is no value), blended with the vector similarity
            tasks = [(char_units(plan.extracted.value if plan.extracted else plan.query_text), candidates,
                      job.padding, settings.sliding_weight, settings.similarity_weight)
                     for (job, plan, *_), candidates in zip(items, candidate_lists)]
            start = time.perf_counter()
            ranked_lists = rerank_many(tasks, settings.rerank_workers if len(jobs) > 1 else 1)
            ms_each = round((time.perf_counter() - start) * 1000 / max(len(tasks), 1), 2)
            for member, candidates, ranked in zip(items, candidate_lists, ranked_lists):
                self._decide(spec, member, candidates, ranked, ms_each)

        for job in jobs:
            self._post_code(job)

    # ------------------------------------------------------------------ steps

    def _log_search(self, job: _Job, spec: FieldSpec, member: tuple, candidates: list[dict], total: int,
                    ms: float, group_size: int) -> None:
        _, _, where, _, searched = member
        nearest = candidates[0] if candidates else None
        job.trace.log(
            "vector_search",
            f"[{spec.title}] Searched {searched} of {total} records"
            + (f" ({', '.join(f'{k}={v}' for k, v in where.items())})" if where else "")
            + f", retrieved {len(candidates)} candidates in {ms} ms"
            + (f" (one call for {group_size} addresses)" if group_size > 1 else "")
            + (f"; nearest '{nearest['name']}' (distance {nearest['distance']:.4f})" if nearest else ""),
            data={"where": where, "searched": searched, "total": total, "embedding": {"dimension": self.embedder.dimension},
                  "top_5": [{"name": c["name"], "distance": round(c["distance"], 4)} for c in candidates[:5]]},
        )

    def _decide(self, spec: FieldSpec, member: tuple, candidates: list[dict], ranked: list[dict], ms: float) -> None:
        job, plan, where, filter_fallback, searched = member
        trace, settings, extracted = job.trace, self.settings, plan.extracted
        trace.add_time("rerank", ms)
        nearest = candidates[0] if candidates else None
        best = ranked[0] if ranked else None
        trace.log(
            "rerank",
            f"[{spec.title}] Re-ranked {len(ranked)} candidates in {ms} ms"
            + (f"; best '{best['name']}' (score {best['score']:.3f} = {settings.sliding_weight:g} x sliding {best['sliding_score']:.3f}"
               f" + {settings.similarity_weight:g} x similarity {best['similarity']:.3f})" if best else ""),
            data={"top_5": [{"name": r["name"], "score": round(r["score"], 3), "sliding_score": round(r["sliding_score"], 3),
                             "similarity": round(r["similarity"], 3), "vector_rank": r["vector_rank"]} for r in ranked[:5]]},
        )

        winner_changed = bool(best and nearest and best["name"] != nearest["name"])
        if winner_changed:
            trace.log("rerank", f"[{spec.title}] Re-ranking overrode the vector search: '{nearest['name']}' (vector #1) -> '{best['name']}' (was vector #{best['vector_rank']})", level="warning")

        # A field counts as extracted when it was read from the address (label / position), or when the
        # remaining-address fallback found the winner's name almost completely
        found = bool(best and (extracted or best["coverage"] >= settings.fallback_min_coverage))
        winner = display_name(best["name"]) if best else None
        changed = bool(best and extracted and extracted.value != winner)
        if not best:
            trace.log("decision", f"[{spec.title}] No candidates, field left unchanged", level="error")
        elif not extracted:
            trace.log("decision", f"[{spec.title}] Best guess '{best['name']}' (not substituted, field not found in the address; "
                      f"name coverage {best['coverage']:.2f} {'>=' if found else '<'} {settings.fallback_min_coverage:g}, "
                      f"{'accepted' if found else 'not accepted'} as extracted)", level="success" if found else "warning")
        elif changed:
            trace.log("decision", f"[{spec.title}] Corrected '{extracted.value}' -> '{winner}'", level="success")
        else:
            trace.log("decision", f"[{spec.title}] '{extracted.value}' is already correct", level="success")

        field_out = {
            "collection": spec.collection,
            "label": spec.label,
            "title": spec.title,
            "extracted": extracted.value if extracted else None,
            "span": [extracted.start, extracted.end] if extracted else None,
            "query_text": plan.query_text,
            "used_fallback": extracted is None,
            "source": plan.source,  # where the value came from: "label", "position", "post code" or "remaining" (fallback)
            "found": found,  # value is trusted for the output (CSV) / status
            "filter": where,  # metadata filter applied to the vector search, e.g. {"district": "ঢাকা"}
            "filter_fallback": filter_fallback,  # why a wanted filter was not applied
            "searched": searched,
            "total": self.store.count(spec),
            "corrected": winner,
            "changed": changed,
            "score": best["score"] if best else None,
            "sliding_score": best["sliding_score"] if best else None,
            "similarity": best["similarity"] if best else None,
            "distance": best["distance"] if best else None,
            "coverage": best["coverage"] if best else None,
            "vector_top": nearest["name"] if nearest else None,
            "rerank_changed_winner": winner_changed,
            "vector_candidates": candidates,
            "reranked": ranked,
        }
        job.fields_out.append(field_out)
        job.by_collection[spec.collection] = field_out

    def _post_code(self, job: _Job) -> None:
        trace, fields = job.trace, job.by_collection

        def found(collection: str) -> str | None:
            field_out = fields.get(collection)
            return field_out["corrected"] if field_out and field_out["found"] else None

        # 4. Post office: the one found in the address, else the corrected thana's name
        district, thana, post_office = found("district"), found("thana"), found("post_office")
        po_source = "address" if post_office else None
        if not post_office and thana:
            post_office, po_source = thana, "thana"
            trace.log("fallback", f"[Post office] Not found in the address; writing the thana '{thana}' instead",
                      level="warning", data={"value": thana})
        job.post_office_out = {"value": post_office, "source": po_source}

        # 5. Post code: exactly what the address says (4 Bangla digits together); only when it has none,
        # the code of (district, post office) from the reference data
        code = job.post_code
        value, source = (code.value, "address") if code else (None, None)
        if code:
            trace.log("postcode", f"[Post code] '{code.value}' taken from the address", level="success",
                      data={"value": code.value})
        elif district and post_office:
            value = self.post_codes.get((district, post_office))
            if value:
                source = "database"
                trace.log("fallback", f"[Post code] Not in the address; '{value}' is the code of post office "
                          f"'{post_office}' in {district}", level="warning",
                          data={"value": value, "district": district, "post_office": post_office})
            else:
                trace.log("postcode", f"[Post code] Not in the address, and no code for post office '{post_office}' "
                          f"in {district}", level="warning")
        else:
            trace.log("postcode", "[Post code] Not in the address, and no district + post office to look it up",
                      level="warning")
        job.post_code_out = {
            "collection": "post_code",
            "title": "Post code",
            "value": value,
            "source": source,  # address | database | None
            "how": code.how if code else None,  # label | post office | after post office | standalone | other
            "span": [code.start, code.end] if code else None,
            "status": {"address": "found", "database": "database"}.get(source, "missing"),
            "found": value is not None,
        }

    def finish(self, job: _Job, details: bool = True) -> dict:
        trace = job.trace
        # 5. Rebuild the address with the corrected values in place
        pc = job.post_code_out
        pieces = job.fields_out + ([{"collection": "post_code", "span": pc["span"], "corrected": pc["value"],
                                     "extracted": pc["value"], "changed": False}] if pc and pc["span"] else [])
        corrected_address, segments = compose_address(job.address, pieces)
        output = {f["collection"]: f["corrected"] if f["found"] else None for f in job.fields_out}
        po = job.post_office_out or {}
        if "post_office" in output:
            output["post_office"] = po.get("value")
        output["post_code"] = pc["value"] if pc else None
        missing = [name for name in OUTPUT_FIELDS if not output.get(name)]
        # Values that came from a fallback instead of the address: {"post_office": "thana", "post_code": "database"}
        fallbacks = {name: src for name, src in (("post_office", po.get("source")), ("post_code", pc and pc["source"]))
                     if src and src != "address"}
        status = "failed" if missing else "partial" if fallbacks else "success"
        trace.log("compose", f"Applied {sum(f['changed'] for f in pieces)} correction(s) to the address",
                  data={"corrected_address": corrected_address})

        trace.timings["total"] = trace.elapsed_ms
        notes = ([f"missing {', '.join(missing)}"] if missing else []) + [
            f"{name.replace('_', ' ')} from {src}" for name, src in fallbacks.items()]
        trace.log("done", f"Finished in {trace.timings['total']} ms: {status}" + (f" ({'; '.join(notes)})" if notes else ""),
                  level="success" if status == "success" else "warning")

        if not details:
            return compact(job.address, corrected_address, output, status, missing, fallbacks, job.fields_out, pc)
        return {
            "input_address": job.address,
            "corrected_address": corrected_address,
            "segments": segments,
            "corrections": {**{f["collection"]: f["corrected"] for f in job.fields_out}, "post_code": output["post_code"]},
            "output": output,  # only the values trusted as extracted (None = not found), as written to CSV
            "status": status,
            "missing": missing,
            "fallbacks": fallbacks,
            "fields": job.fields_out,
            "post_code": pc,
            "address_units": job.units,
            "params": {"n_results": job.n_results, "padding": job.padding, "model": self.embedder.model_name,
                       "sliding_weight": self.settings.sliding_weight, "similarity_weight": self.settings.similarity_weight,
                       "fallback_min_coverage": self.settings.fallback_min_coverage},
            "timings_ms": trace.timings,
            "logs": trace.events,
        }

    @staticmethod
    def _filter_for(spec: FieldSpec, by_collection: dict[str, dict], trace: Trace) -> tuple[dict | None, str | None]:
        # Returns (metadata filter, reason the wanted filter was skipped)
        if not spec.filter_by:
            return None, None
        parent = by_collection.get(spec.filter_by)
        if parent is None or parent["corrected"] is None:
            reason = f"{spec.filter_by} was not corrected"
        else:
            trace.log("filter", f"[{spec.title}] Filtering by {spec.filter_by} = '{parent['corrected']}'",
                      data={"where": {spec.filter_by: parent["corrected"]}})
            return {spec.filter_by: parent["corrected"]}, None
        trace.log("filter", f"[{spec.title}] Not filtering by {spec.filter_by} ({reason}); searching all records",
                  level="warning")
        return None, reason


def compact(address: str, corrected_address: str, output: dict, status: str, missing: list[str],
            fallbacks: dict[str, str], fields: list[dict], post_code: dict | None) -> dict:
    # One batch / CSV row: the trusted values plus enough detail to review failures
    return {
        "input_address": address,
        "corrected_address": corrected_address,
        **output,
        "status": status,
        "missing": missing,
        "fallbacks": fallbacks,
        "best_guess": {f["collection"]: f["corrected"] for f in fields if not f["found"] and f["corrected"]},
        "scores": {f["collection"]: round(f["score"], 4) for f in fields if f["score"] is not None},
        "sources": {f["collection"]: f["source"] for f in fields},
        "post_code_how": post_code["how"] if post_code else None,
    }


def compose_address(address: str, fields: list[dict]) -> tuple[str, list[dict]]:
    # Split the address into plain text and field segments so the UI can highlight substitutions
    spans = sorted((f for f in fields if f["span"] and f["corrected"]), key=lambda f: f["span"][0])
    segments, cursor = [], 0
    for field_out in spans:
        start, end = field_out["span"]
        if start < cursor:  # overlapping spans should not happen, but never duplicate text
            continue
        if start > cursor:
            segments.append({"text": address[cursor:start]})
        segments.append({
            "text": field_out["corrected"],
            "original": field_out["extracted"],
            "collection": field_out["collection"],
            "changed": field_out["changed"],
        })
        cursor = end
    if cursor < len(address):
        segments.append({"text": address[cursor:]})
    return "".join(segment["text"] for segment in segments), segments
