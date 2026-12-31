import { describe, it, expect } from "vitest";
import { createRequire } from "node:module";
import { mkdtempSync, readFileSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { SearchIndex } from "../src/state/search-index.js";
import { SqliteSearchIndex } from "../src/state/sqlite-search-index.js";
import type { SearchLayer, SearchResultLayer } from "../src/state/search-layer.js";
import type { CompressedObservation } from "../src/types.js";

function rng(seed: number) {
  return () => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return seed / 0x7fffffff;
  };
}

// Shared prefixes, synonyms, paths and CJK, so exact, prefix and synonym scoring all take part.
const WORDS = [
  "redis", "redistool", "rediscache", "auth", "authentication", "authorize", "jwt", "token", "tokens", "deploy",
  "deployment", "database", "db", "bug", "error", "fix", "fixed", "config", "configuration", "src/state/kv.ts",
  "test/state/kv.ts", "kv.ts", "kv.tsx", "kv.ts/kv.ts", "docs\\guide\\kv.ts.", "./docker-compose.yml", "deploy/docker-compose.yml",
  "well-known", "メモリ-検索.md", "notes/メモリ.md", "v0.9.40", "node.js",
  "检索", "内存", "堆内存", "上限", "メモリ", "검색", "cache", "caching", "heap", "limit", "node", "splash",
];
const SESSIONS = ["ses_a", "ses_b", "memory", "lesson", "insight"];
const LAYERS: SearchResultLayer[] = ["observation", "memory", "lesson", "insight"];

function obs(r: () => number, id: string): CompressedObservation {
  const pick = (n: number) => Array.from({ length: n }, () => WORDS[Math.floor(r() * WORDS.length)]).join(" ");
  return {
    id,
    sessionId: SESSIONS[Math.floor(r() * SESSIONS.length)],
    timestamp: new Date(Date.UTC(2026, 10, 1) + Math.floor(r() * 30) * 86_400_000).toISOString(),
    type: "conversation",
    title: pick(3),
    subtitle: r() < 0.5 ? pick(2) : undefined,
    facts: [pick(4)],
    narrative: pick(Math.floor(r() * 30) + 1),
    concepts: [pick(1)],
    files: r() < 0.3 ? ["src/state/kv.ts"] : [],
    importance: 5,
    agentId: [undefined, "agent-a", "agent-b"][Math.floor(r() * 3)],
  } as CompressedObservation;
}

const PROJECTS = [undefined, "proj-a", "proj-b"];
const SCOPES: Array<[string | undefined, string | undefined]> = [
  ["proj-a", undefined], [undefined, "agent-a"], ["proj-b", "agent-b"], ["no-such-project", undefined], [undefined, "no-such-agent"],
];

function same(a: SearchIndex, b: SqliteSearchIndex, queries: string[]) {
  const layers: SearchLayer[] = ["all", "observation", "memory"];
  for (const q of queries) {
    for (const layer of layers) {
      expect(b.search(q, 20, layer)).toEqual(a.search(q, 20, layer));
    }
    const odd = (id: string) => id.charCodeAt(id.length - 1) % 2 === 1;
    expect(b.search(q, 7, "all", odd)).toEqual(a.search(q, 7, "all", odd));
  }
  expect(b.size).toBe(a.size);
  expect(b.observationCountsBySession()).toEqual(a.observationCountsBySession());
  expect(b.documentKindCounts()).toEqual(a.documentKindCounts());
  for (const [project, agentId] of SCOPES) {
    const inA = a.scopeFilter(project, agentId)!;
    const inB = b.scopeFilter(project, agentId)!;
    for (let i = 0; i < 400; i++) expect([i, inB(`obs_${i}`)]).toEqual([i, inA(`obs_${i}`)]);
    expect(b.search("redis deploy fix", 20, "all", inB)).toEqual(a.search("redis deploy fix", 20, "all", inA));
  }
  expect(b.scopeFilter()).toBeUndefined();
  for (const q of queries) {
    expect([q, b.canSearchLiteralFallback(q)]).toEqual([q, a.canSearchLiteralFallback(q)]);
    expect(b.searchLiteralFallback(q, 20, "all")).toEqual(a.searchLiteralFallback(q, 20, "all"));
  }
  const hasVector = (id: string) => id.endsWith("3");
  expect(b.countMissingDocuments(hasVector)).toBe(a.countMissingDocuments(hasVector));
  expect(b.countMissingDocuments(hasVector, "2026-11-15T00:00:00Z", new Set(["obs_7"])))
    .toBe(a.countMissingDocuments(hasVector, "2026-11-15T00:00:00Z", new Set(["obs_7"])));
}

const hasSqlite = (() => {
  try {
    createRequire(import.meta.url)("node:sqlite");
    return true;
  } catch {
    return false; // node before 22.13
  }
})();

describe.skipIf(!hasSqlite)("SqliteSearchIndex", () => {
  const queries = ["redis", "red", "auth", "authentication token", "db error", "检索 内存", "堆", "メモリ", "검색", "src/state", "deploy fix", "zzz", "c",
    "kv.ts", "./kv.ts", "state/kv.ts", "src\\state\\kv.ts", "kv.ts redis", "docker-compose.yml", "compose", "docker", "well-known", "メモリ-検索.md", "メモリ.md", "node.js", "v0.9.40",
    "what did he say about the redis cache limit?", "how many tokens does the config have there?",
    // more than three words: the keywords are picked out, and a single one falls back to the literal words
    "how to fix the redis deploy", "what is the heap limit of node", "what is it in the redis", "where are they from the zzz"];

  it("scores and orders exactly like SearchIndex through adds, replacements and removes", () => {
    const r = rng(20261206);
    const a = new SearchIndex();
    const b = new SqliteSearchIndex(":memory:");
    for (let step = 0; step < 1500; step++) {
      const id = `obs_${Math.floor(r() * 400)}`;
      const roll = r();
      if (roll < 0.15) {
        a.remove(id);
        b.remove(id);
      } else {
        const o = obs(r, id);
        const layer = LAYERS[Math.floor(r() * LAYERS.length)];
        const project = PROJECTS[Math.floor(r() * PROJECTS.length)];
        a.add(o, layer, project);
        b.add(o, layer, project);
      }
      if (step % 250 === 249) same(a, b, queries);
    }
    same(a, b, queries);
    for (let i = 0; i < 400; i++) {
      const id = `obs_${i}`;
      expect([b.has(id), b.sessionOf(id), b.layerOf(id)]).toEqual([a.has(id), a.sessionOf(id), a.layerOf(id)]);
    }
  });

  it("keeps SearchIndex's order between equal scores, whatever the limit and the form of the rows", () => {
    const r = rng(3);
    const twins = Array.from({ length: 6 }, () => obs(r, ""));
    const a = new SearchIndex();
    const b = new SqliteSearchIndex(":memory:");
    for (let i = 0; i < 90; i++) {
      const o = { ...twins[i % twins.length], id: `obs_${(i * 37) % 90}` };
      a.add(o);
      b.add(o);
    }
    const check = () => {
      for (const q of queries) for (const limit of [NaN, 0, 1, 1.5, 7, 16, 44, 200]) expect(b.search(q, limit)).toEqual(a.search(q, limit));
    };
    check();
    const { rows } = (b as unknown as { st: { rows: { setReturnArrays?: (on: boolean) => void } } }).st;
    rows.setReturnArrays?.(false); // as before node 22.16
    check();
  });

  it("takes a document with no terms like SearchIndex does", () => {
    const a = new SearchIndex();
    const b = new SqliteSearchIndex(":memory:");
    const empty = { id: "obs_e", sessionId: "ses_a", timestamp: "2026-11-02T00:00:00Z", type: "", title: "", narrative: "", facts: [], concepts: [], files: [], importance: 1 } as unknown as CompressedObservation;
    a.add(empty);
    b.add(empty);
    expect([b.has("obs_e"), b.size, b.observationCountsBySession()]).toEqual([a.has("obs_e"), a.size, a.observationCountsBySession()]);
    b.remove("obs_e");
    expect(b.has("obs_e")).toBe(false);
  });

  it("is empty after clear and takes new documents again", () => {
    const r = rng(7);
    const a = new SearchIndex();
    const b = new SqliteSearchIndex(":memory:");
    for (let i = 0; i < 50; i++) {
      const o = obs(r, `obs_${i}`);
      a.add(o);
      b.add(o);
    }
    a.clear();
    b.clear();
    expect(b.search("redis")).toEqual([]);
    for (let i = 0; i < 30; i++) {
      const o = obs(r, `obs_${i}`);
      a.add(o);
      b.add(o);
    }
    same(a, b, queries);
  });

  it("revisions change on replace, invalidate, remove and clear", () => {
    const b = new SqliteSearchIndex(":memory:");
    const o = obs(rng(1), "obs_1");
    b.add(o);
    const r1 = b.watchRevision("obs_1");
    expect(r1.isCurrent()).toBe(true);
    b.invalidateRevision("obs_1");
    expect(r1.isCurrent()).toBe(false);
    const r2 = b.watchRevision("obs_1");
    b.add(o);
    expect(r2.isCurrent()).toBe(false);
    const r3 = b.watchRevision("obs_1");
    b.clear();
    expect(r3.isCurrent()).toBe(false);
    const absent = b.watchRevision("obs_2");
    expect(absent.isCurrent()).toBe(true);
    b.add(obs(rng(2), "obs_2"));
    expect(absent.isCurrent()).toBe(false);
    absent.release();
  });

  it("empties its own file when opened, refuses anything else and leaves it as it was", async () => {
    const dir = mkdtempSync(join(tmpdir(), "kw-"));
    try {
      const own = join(dir, "nested/keyword-index.sqlite"); // the directory is made
      const b = new SqliteSearchIndex(own);
      b.add(obs(rng(3), "obs_1"));
      expect(() => new SqliteSearchIndex(own)).toThrow(); // locked while open
      b.close();
      const again = new SqliteSearchIndex(own);
      expect(again.size).toBe(0);
      expect(again.search("redis")).toEqual([]);
      again.close();

      const text = join(dir, "notes.txt");
      writeFileSync(text, "not a database");
      expect(() => new SqliteSearchIndex(text)).toThrow();
      expect(readFileSync(text, "utf8")).toBe("not a database");

      const foreign = join(dir, "other.sqlite");
      const { DatabaseSync } = await import("node:sqlite");
      const db = new DatabaseSync(foreign);
      db.exec("CREATE TABLE keep (x); INSERT INTO keep VALUES (42);");
      db.close();
      expect(() => new SqliteSearchIndex(foreign)).toThrow(/not an agentmemory keyword index/);
      const check = new DatabaseSync(foreign);
      expect(check.prepare("SELECT x FROM keep").get()).toEqual({ x: 42 });
      check.close();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("starts its own file over when a crash left it corrupt, but not a locked or foreign one", async () => {
    const dir = mkdtempSync(join(tmpdir(), "kw-"));
    try {
      const own = join(dir, "keyword-index.sqlite");
      const b = new SqliteSearchIndex(own);
      for (let i = 0; i < 200; i++) b.add(obs(rng(i), `obs_${i}`));
      expect(() => new SqliteSearchIndex(own)).toThrow(); // busy, and the file is ours: still not touched
      expect(b.search("redis").length).toBeGreaterThan(0);
      b.close();
      const bytes = readFileSync(own);
      bytes.fill(0xa5, 100); // keep the 100-byte header, wreck every page
      writeFileSync(own, bytes);
      const again = new SqliteSearchIndex(own);
      expect(again.size).toBe(0);
      again.add(obs(rng(9), "obs_x"));
      expect(again.has("obs_x")).toBe(true);
      again.close();

      const foreign = join(dir, "other.sqlite");
      const { DatabaseSync } = await import("node:sqlite");
      const db = new DatabaseSync(foreign);
      db.exec("CREATE TABLE keep (x); INSERT INTO keep VALUES (42);");
      db.close();
      const wrecked = readFileSync(foreign);
      wrecked.fill(0xa5, 100);
      writeFileSync(foreign, wrecked);
      expect(() => new SqliteSearchIndex(foreign)).toThrow();
      expect(readFileSync(foreign).equals(wrecked)).toBe(true);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("keeps the old document when its replacement fails to write", () => {
    const b = new SqliteSearchIndex(":memory:");
    const first = obs(rng(4), "obs_1");
    b.add(first);
    const before = b.search(first.title);
    const st = (b as unknown as { st: Record<string, { run: (...a: unknown[]) => unknown }> }).st;
    const post = st.post;
    st.post = { run: () => { throw new Error("disk full"); } };
    expect(() => b.add(obs(rng(5), "obs_1"))).toThrow("disk full");
    st.post = post;
    expect(b.has("obs_1")).toBe(true);
    expect(b.search(first.title)).toEqual(before);
  });
});
