import { createRequire } from "node:module";
import { closeSync, mkdirSync, openSync, readSync, rmSync } from "node:fs";
import { dirname } from "node:path";
import type { DatabaseSync, StatementSync } from "node:sqlite";
import type { CompressedObservation } from "../types.js";
import { matchesSearchLayer, type SearchLayer, type SearchResultLayer } from "./search-layer.js";
import { getSynonyms } from "./synonyms.js";
import { FILE_TERM, fileName, queryKeywords, SearchIndex, searchKeywords, type SearchIndexRevision } from "./search-index.js";

/** What the engine uses of a keyword index; SearchIndex and SqliteSearchIndex both provide it. */
export type KeywordIndex = Pick<
  SearchIndex,
  | "add" | "remove" | "search" | "has" | "sessionOf" | "layerOf" | "watchRevision" | "invalidateRevision"
  | "countMissingDocuments" | "observationCountsBySession" | "documentKindCounts" | "clear" | "size"
  | "scopeFilter" | "canSearchLiteralFallback" | "searchLiteralFallback"
>;

const LAYERS: SearchResultLayer[] = ["observation", "memory", "lesson", "insight"];
const TOP = String.fromCodePoint(0x10ffff); // above every code point: [term, term + TOP) is every longer term with that prefix
const APPLICATION_ID = 0x616d6b77; // "amkw": a file without it is not ours to empty

const words = new SearchIndex(); // always empty: only its term extraction is used, so both indexes split text the same way
const tokenize = (text: string): string[] => words.tokenize(text);

/** The file name under which SearchIndex finds a path ("src/a.ts": "a.ts"), null for any other term. */
function pathName(term: string): string | null {
  const name = fileName(term);
  return name !== term && FILE_TERM.test(name) ? name : null;
}

/** SQLITE_CORRUPT or SQLITE_NOTADB; never a lock (BUSY), which means another process has the file open. */
function corrupt(err: unknown): boolean {
  const code = Number((err as { errcode?: number }).errcode) & 0xff;
  return code === 11 || code === 26;
}

/** Ours by the raw header (magic, and application_id at byte 68), which a crash mid-write leaves readable. */
function headerIsOurs(path: string): boolean {
  const head = Buffer.alloc(72);
  let fd: number | undefined;
  try {
    fd = openSync(path, "r");
    if (readSync(fd, head, 0, 72, 0) < 72) return false;
  } catch {
    return false;
  } finally {
    if (fd !== undefined) closeSync(fd);
  }
  return head.toString("latin1", 0, 16) === "SQLite format 3\0" && head.readUInt32BE(68) === APPLICATION_ID;
}

/**
 * SearchIndex's BM25, with the postings in SQLite instead of the JS heap. Same terms, same scores, same order for equal
 * scores (document numbers only grow, as Set insertion order did). Per document only its id, session, agent, project,
 * layer, length and time stay in memory. The file is a cache, emptied when opened since the engine rebuilds the index at every start; a file
 * that is not one of ours is refused, and the connection holds an exclusive lock so a second process cannot share it.
 */
export class SqliteSearchIndex implements KeywordIndex {
  private db!: DatabaseSync;
  private st!: Record<"term" | "upsertTerm" | "post" | "unpost" | "dropTerm" | "decTerm" | "docTerms" | "setDocTerms" | "delDocTerms" | "rows" | "prefix" | "paths", StatementSync>;
  private docOf = new Map<string, number>();
  private idOf: Array<string | undefined> = [];
  private gen = new Uint32Array(1024);
  private length = new Int32Array(1024);
  private layer = new Uint8Array(1024);
  private session = new Int32Array(1024);
  private time = new Float64Array(1024);
  private agent = new Int32Array(1024); // an index into names; -1: untagged
  private project = new Int32Array(1024); // an index into names; -1: none recorded
  private names: string[] = [];
  private nameIndex = new Map<string, number>();
  private sessions: string[] = [];
  private sessionIndex = new Map<string, number>();
  private nextDoc = 1;
  private totalDocLength = 0;
  private revisionGeneration: object = {};
  private absentRevisions = new Map<string, { token: object; readers: number }>();
  private readonly k1 = 1.2;
  private readonly b = 0.75;

  constructor(path: string, retried = false) {
    if (path !== ":memory:") mkdirSync(dirname(path), { recursive: true });
    const { DatabaseSync: Database } = createRequire(import.meta.url)("node:sqlite") as typeof import("node:sqlite");
    let owned = false;
    try {
      this.db = new Database(path);
    } catch (err) {
      if (retried || path === ":memory:" || !corrupt(err) || !headerIsOurs(path)) throw err;
      for (const suffix of ["", "-journal"]) rmSync(path + suffix, { force: true });
      return new SqliteSearchIndex(path, true);
    }
    try {
      // Exclusive from the first write on, and that write happens here: a second process gets SQLITE_BUSY.
      this.db.exec("PRAGMA locking_mode=EXCLUSIVE; BEGIN EXCLUSIVE; COMMIT;");
      const owner = Number((this.db.prepare("PRAGMA application_id").get() as { application_id: number }).application_id);
      const tables = Number((this.db.prepare("SELECT count(*) AS n FROM sqlite_schema").get() as { n: number }).n);
      owned = owner === APPLICATION_ID;
      if (!owned && tables > 0) throw new Error(`${path} is not an agentmemory keyword index; not touching it`);
      // A crash leaves a stale file, which the next start empties; the journal stays so a failed write can roll back.
      this.db.exec(`PRAGMA journal_mode=MEMORY; PRAGMA synchronous=OFF; PRAGMA temp_store=MEMORY; PRAGMA cache_size=-65536;
        PRAGMA application_id=${APPLICATION_ID};
        DROP TABLE IF EXISTS terms; DROP TABLE IF EXISTS postings; DROP TABLE IF EXISTS doc_terms;
        CREATE TABLE terms (id INTEGER PRIMARY KEY, term TEXT UNIQUE NOT NULL, df INTEGER NOT NULL, name TEXT);
        CREATE INDEX paths ON terms (name) WHERE name IS NOT NULL;
        CREATE TABLE postings (term_id INTEGER NOT NULL, doc INTEGER NOT NULL, tf INTEGER NOT NULL, PRIMARY KEY (term_id, doc)) WITHOUT ROWID;
        CREATE TABLE doc_terms (doc INTEGER PRIMARY KEY, term_ids BLOB NOT NULL);`);
    } catch (err) {
      this.db.close();
      // A crash mid-write can leave our own file unreadable: start it over once. Anything else stays as it was.
      if (retried || path === ":memory:" || !corrupt(err) || !(owned || headerIsOurs(path))) throw err;
      for (const suffix of ["", "-journal"]) rmSync(path + suffix, { force: true });
      return new SqliteSearchIndex(path, true);
    }
    const p = (sql: string) => this.db.prepare(sql);
    this.st = {
      term: p("SELECT id, df FROM terms WHERE term = ?"),
      upsertTerm: p("INSERT INTO terms (term, df, name) VALUES (?, 1, ?) ON CONFLICT(term) DO UPDATE SET df = df + 1 RETURNING id"),
      post: p("INSERT INTO postings (term_id, doc, tf) VALUES (?, ?, ?)"),
      unpost: p("DELETE FROM postings WHERE term_id = ? AND doc = ?"),
      decTerm: p("UPDATE terms SET df = df - 1 WHERE id = ?"),
      dropTerm: p("DELETE FROM terms WHERE id = ? AND df <= 0"),
      docTerms: p("SELECT term_ids FROM doc_terms WHERE doc = ?"),
      setDocTerms: p("INSERT INTO doc_terms (doc, term_ids) VALUES (?, COALESCE(?, X''))"), // node 22 binds an empty Uint8Array as NULL
      delDocTerms: p("DELETE FROM doc_terms WHERE doc = ?"),
      rows: p("SELECT doc, tf FROM postings WHERE term_id = ?"),
      prefix: p("SELECT id, df FROM terms WHERE term > ? AND term < ? ORDER BY term"),
      paths: p("SELECT id, term FROM terms WHERE name = ? ORDER BY id"), // ids grow, so this is the order the paths came in
    };
    this.st.rows.setReturnArrays?.(true); // node 22.16 and later: a third of the time of objects
  }

  private transaction(fn: () => void): void {
    this.db.exec("BEGIN");
    try {
      fn();
      this.db.exec("COMMIT");
    } catch (err) {
      this.db.exec("ROLLBACK");
      throw err;
    }
  }

  private grow(doc: number): void {
    if (doc < this.length.length) return;
    let size = this.length.length;
    while (size <= doc) size *= 2;
    const widen = <T extends Uint32Array | Int32Array | Uint8Array | Float64Array>(a: T, make: (n: number) => T): T => {
      const next = make(size);
      next.set(a);
      return next;
    };
    this.gen = widen(this.gen, (n) => new Uint32Array(n));
    this.length = widen(this.length, (n) => new Int32Array(n));
    this.layer = widen(this.layer, (n) => new Uint8Array(n));
    this.session = widen(this.session, (n) => new Int32Array(n));
    this.time = widen(this.time, (n) => new Float64Array(n));
    this.agent = widen(this.agent, (n) => new Int32Array(n));
    this.project = widen(this.project, (n) => new Int32Array(n));
  }

  private nameNumber(name: string | null | undefined): number {
    if (name === null || name === undefined) return -1;
    let n = this.nameIndex.get(name);
    if (n === undefined) {
      n = this.names.length;
      this.names.push(name);
      this.nameIndex.set(name, n);
    }
    return n;
  }

  private sessionNumber(sessionId: string): number {
    let n = this.sessionIndex.get(sessionId);
    if (n === undefined) {
      n = this.sessions.length;
      this.sessions.push(sessionId);
      this.sessionIndex.set(sessionId, n);
    }
    return n;
  }

  add(obs: CompressedObservation, layer: SearchResultLayer = "observation", project?: string): void {
    this.invalidateAbsentRevision(obs.id);
    const old = this.docOf.get(obs.id);
    const termFreq = new Map<string, number>();
    let termCount = 0;
    for (const term of words.extractTerms(obs)) {
      termFreq.set(term, (termFreq.get(term) || 0) + 1);
      termCount++;
    }
    const doc = this.nextDoc;
    const ids = new Int32Array(termFreq.size);
    this.transaction(() => {
      if (old !== undefined) this.removeRows(old);
      let i = 0;
      for (const [term, tf] of termFreq) {
        const termId = Number((this.st.upsertTerm.get(term, pathName(term)) as { id: number }).id);
        ids[i++] = termId;
        this.st.post.run(termId, doc, tf);
      }
      this.st.setDocTerms.run(doc, ids.length ? new Uint8Array(ids.buffer) : Buffer.alloc(0)); // a view of an empty buffer is bound as NULL
    });
    if (old !== undefined) this.forget(obs.id, old);
    this.nextDoc++;
    this.grow(doc);
    this.docOf.set(obs.id, doc);
    this.idOf[doc] = obs.id;
    this.gen[doc] = 0;
    this.length[doc] = termCount;
    this.layer[doc] = LAYERS.indexOf(layer);
    this.session[doc] = this.sessionNumber(obs.sessionId);
    this.time[doc] = Date.parse(obs.timestamp ?? "");
    this.agent[doc] = this.nameNumber(obs.agentId);
    this.project[doc] = this.nameNumber(project);
    this.totalDocLength += termCount;
  }

  remove(id: string): void {
    this.invalidateAbsentRevision(id);
    const doc = this.docOf.get(id);
    if (doc === undefined) return;
    this.transaction(() => this.removeRows(doc));
    this.forget(id, doc);
  }

  private removeRows(doc: number): void {
    const row = this.st.docTerms.get(doc) as { term_ids: Uint8Array } | undefined;
    if (row) {
      for (const termId of new Int32Array(row.term_ids.slice().buffer)) { // a copy: the BLOB's view need not be 4-byte aligned
        this.st.unpost.run(termId, doc);
        this.st.decTerm.run(termId);
        this.st.dropTerm.run(termId);
      }
    }
    this.st.delDocTerms.run(doc);
  }

  private forget(id: string, doc: number): void {
    this.totalDocLength = Math.max(0, this.totalDocLength - this.length[doc]);
    this.docOf.delete(id);
    this.idOf[doc] = undefined;
  }

  watchRevision(id: string): SearchIndexRevision {
    const generation = this.revisionGeneration;
    const doc = this.docOf.get(id);
    if (doc !== undefined) {
      const g = this.gen[doc];
      return {
        isCurrent: () => this.revisionGeneration === generation && this.docOf.get(id) === doc && this.gen[doc] === g,
        release: () => {},
      };
    }
    let slot = this.absentRevisions.get(id);
    if (!slot) {
      slot = { token: {}, readers: 0 };
      this.absentRevisions.set(id, slot);
    }
    slot.readers++;
    const token = slot.token;
    let released = false;
    return {
      isCurrent: () => !released && this.revisionGeneration === generation &&
        this.docOf.get(id) === undefined && slot.token === token,
      release: () => {
        if (released) return;
        released = true;
        slot.readers--;
        if (slot.readers === 0 && this.absentRevisions.get(id) === slot) this.absentRevisions.delete(id);
      },
    };
  }

  private invalidateAbsentRevision(id: string): void {
    const slot = this.absentRevisions.get(id);
    if (slot) slot.token = {};
  }

  invalidateRevision(id: string): void {
    this.invalidateAbsentRevision(id);
    const doc = this.docOf.get(id);
    if (doc !== undefined) this.gen[doc]++;
  }

  has(id: string): boolean {
    return this.docOf.has(id);
  }

  sessionOf(id: string): string | undefined {
    const doc = this.docOf.get(id);
    return doc === undefined ? undefined : this.sessions[this.session[doc]];
  }

  layerOf(id: string): SearchResultLayer | undefined {
    const doc = this.docOf.get(id);
    return doc === undefined ? undefined : LAYERS[this.layer[doc]];
  }

  scopeFilter(project?: string, agentId?: string): ((id: string) => boolean) | undefined {
    if (!project && !agentId) return undefined;
    return (id) => {
      const doc = this.docOf.get(id);
      // vector-only rows fall through to the authoritative record checks
      if (doc === undefined) return true;
      if (agentId && this.agent[doc] !== this.nameIndex.get(agentId)) return false;
      return !project || this.project[doc] === -1 || this.project[doc] === this.nameIndex.get(project);
    };
  }

  countMissingDocuments(hasDocument: (id: string) => boolean, since?: string | null, activeIds?: ReadonlySet<string>): number {
    const cutoff = typeof since === "string" ? Date.parse(since) : Number.NaN;
    let missing = 0;
    for (const [id, doc] of this.docOf) {
      const layer = LAYERS[this.layer[doc]];
      if (layer !== "observation" && layer !== "memory") continue;
      if (Number.isFinite(cutoff) && !(this.time[doc] > cutoff) && !activeIds?.has(id)) continue;
      if (!hasDocument(id)) missing++;
    }
    return missing;
  }

  observationCountsBySession(): Map<string, number> {
    const counts = new Map<string, number>();
    for (const doc of this.docOf.values()) {
      if (LAYERS[this.layer[doc]] !== "observation") continue;
      const sessionId = this.sessions[this.session[doc]];
      counts.set(sessionId, (counts.get(sessionId) ?? 0) + 1);
    }
    return counts;
  }

  documentKindCounts(): { memories: number; lessons: number } {
    let memories = 0;
    let lessons = 0;
    for (const doc of this.docOf.values()) {
      const layer = LAYERS[this.layer[doc]];
      if (layer === "memory") memories++;
      else if (layer === "lesson") lessons++;
    }
    return { memories, lessons };
  }

  search(
    query: string,
    limit = 20,
    targetLayer: SearchLayer = "all",
    accepts?: (obsId: string) => boolean,
  ): Array<{ obsId: string; sessionId: string; score: number }> {
    const keywords = searchKeywords(query);
    const terms = tokenize(keywords.length ? keywords.join(" ") : query);
    const results = this.searchTerms(terms, limit, targetLayer, accepts);
    return keywords.length === 1 && results.length === 0 && limit > 0
      ? this.searchTerms(tokenize(query), limit, targetLayer, accepts)
      : results;
  }

  canSearchLiteralFallback(query: string): boolean {
    return queryKeywords(query).length === 1;
  }

  searchLiteralFallback(query: string, limit: number, targetLayer: SearchLayer, accepts?: (obsId: string) => boolean) {
    return this.canSearchLiteralFallback(query)
      ? this.searchTerms(tokenize(query), limit, targetLayer, accepts)
      : [];
  }

  private searchTerms(
    rawTerms: string[],
    limit: number,
    targetLayer: SearchLayer,
    accepts?: (obsId: string) => boolean,
  ): Array<{ obsId: string; sessionId: string; score: number }> {
    if (rawTerms.length === 0) return [];
    const N = this.docOf.size;
    if (N === 0) return [];
    const avgDocLen = this.totalDocLength / N;
    const queryTerms: Array<{ term: string; weight: number }> = [];
    const seen = new Set<string>();
    for (const term of rawTerms) {
      if (!seen.has(term)) {
        seen.add(term);
        queryTerms.push({ term, weight: 1.0 });
      }
      for (const syn of getSynonyms(term)) {
        if (!seen.has(syn)) {
          seen.add(syn);
          queryTerms.push({ term: syn, weight: 0.7 });
        }
      }
    }
    const idf = (df: number) => Math.log((N - df + 0.5) / (df + 0.5) + 1);
    // Per document, in arrays of their own: a common word is in hundreds of thousands, and a Map takes most of the time.
    const scores = new Float64Array(this.nextDoc);
    const isScored = new Uint8Array(this.nextDoc);
    const scored: number[] = []; // in the order of their first match, which decides between equal scores
    const scoreMatch = (doc: number, tf: number, termWeight: number, literalFile = false): void => {
      if (targetLayer !== "all" && !matchesSearchLayer(this.idOf[doc]!, this.sessions[this.session[doc]], targetLayer, LAYERS[this.layer[doc]])) return;
      const normalized = (tf * (this.k1 + 1)) / (tf + this.k1 * (1 - this.b + this.b * (this.length[doc] / avgDocLen)));
      const relevance = literalFile ? this.k1 + 1 + normalized : normalized; // as SearchIndex: a literal file name beats any completion
      if (!isScored[doc]) {
        isScored[doc] = 1;
        scored.push(doc);
      }
      scores[doc] += termWeight * relevance;
    };
    const EXACT = 1;
    const BASENAME = 2;
    const PARTIAL = 4;
    const matched = new Uint8Array(this.nextDoc); // how the term at hand matches a document
    const frequency = new Int32Array(this.nextDoc); // of its best completion
    for (const { term, weight } of queryTerms) {
      const isFile = FILE_TERM.test(term);
      const bareFile = queryTerms.length === 1 && isFile && !term.includes("/");
      const exact: number[] = [];
      const partial: number[] = [];
      const complete = (id: number, skip: number, mark: number): void => {
        for (const [doc, tf] of this.postings(id)) {
          if (matched[doc] & skip) continue;
          if (!(matched[doc] & PARTIAL)) partial.push(doc);
          matched[doc] |= PARTIAL | mark;
          if (tf > frequency[doc]) frequency[doc] = tf;
        }
      };
      const hit = this.st.term.get(term) as { id: number; df: number } | undefined;
      if (hit) {
        const termWeight = idf(hit.df) * weight;
        for (const [doc, tf] of this.postings(hit.id)) {
          matched[doc] = EXACT;
          exact.push(doc);
          scoreMatch(doc, tf, termWeight, bareFile);
        }
      }
      if (isFile) {
        const suffix = "/" + term;
        for (const path of this.st.paths.iterate(fileName(term)) as Iterable<{ id: number; term: string }>) {
          if (path.term.endsWith(suffix)) complete(path.id, EXACT, bareFile ? BASENAME : 0);
        }
      }
      if (!isFile || !term.includes("/")) {
        for (const p of this.st.prefix.iterate(term, term + TOP) as Iterable<{ id: number; df: number }>) complete(p.id, EXACT | BASENAME, 0); // streamed: a short prefix spans many terms
      }
      // Count each document once, even if several paths or completions match.
      const partialWeight = idf((hit?.df ?? 0) + partial.length) * 0.5 * weight;
      for (const doc of partial) {
        scoreMatch(doc, frequency[doc], partialWeight, (matched[doc] & BASENAME) !== 0);
        matched[doc] = frequency[doc] = 0;
      }
      for (const doc of exact) matched[doc] = 0;
    }
    const best: number[] = []; // places in `scored`, the best first
    for (let at = 0; at < scored.length && limit > 0; at++) {
      const score = scores[scored[at]];
      if (best.length === limit && score <= scores[scored[best[limit - 1]]]) continue;
      if (accepts && !accepts(this.idOf[scored[at]]!)) continue;
      let low = 0;
      for (let high = best.length; low < high; ) {
        const middle = (low + high) >> 1;
        if (scores[scored[best[middle]]] >= score) low = middle + 1;
        else high = middle;
      }
      best.splice(low, 0, at);
      if (best.length > limit) best.pop();
    }
    return best.map((at) => {
      const doc = scored[at];
      return { obsId: this.idOf[doc]!, sessionId: this.sessions[this.session[doc]], score: scores[doc] };
    });
  }

  private postings(term: number): Array<[doc: number, tf: number]> {
    const rows = this.st.rows.all(term) as unknown[];
    return (Array.isArray(rows[0]) ? rows : (rows as Array<{ doc: number; tf: number }>).map(({ doc, tf }) => [doc, tf])) as Array<[number, number]>;
  }

  get size(): number {
    return this.docOf.size;
  }

  clear(): void {
    this.revisionGeneration = {};
    this.absentRevisions.clear();
    this.db.exec("DELETE FROM postings; DELETE FROM terms; DELETE FROM doc_terms;");
    this.docOf.clear();
    this.idOf = [];
    this.sessions = [];
    this.sessionIndex.clear();
    this.totalDocLength = 0;
    this.nextDoc = 1;
    this.gen = new Uint32Array(1024);
    this.length = new Int32Array(1024);
    this.layer = new Uint8Array(1024);
    this.session = new Int32Array(1024);
    this.time = new Float64Array(1024);
    this.agent = new Int32Array(1024);
    this.project = new Int32Array(1024);
    this.names = [];
    this.nameIndex.clear();
  }

  close(): void {
    this.db.close();
  }
}
