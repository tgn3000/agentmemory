import { describe, it, expect } from "vitest";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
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
  } as CompressedObservation;
}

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
  const hasVector = (id: string) => id.endsWith("3");
  expect(b.countMissingDocuments(hasVector)).toBe(a.countMissingDocuments(hasVector));
  expect(b.countMissingDocuments(hasVector, "2026-11-15T00:00:00Z", new Set(["obs_7"])))
    .toBe(a.countMissingDocuments(hasVector, "2026-11-15T00:00:00Z", new Set(["obs_7"])));
}

describe("SqliteSearchIndex", () => {
  const queries = ["redis", "red", "auth", "authentication token", "db error", "检索 内存", "堆", "メモリ", "검색", "src/state", "deploy fix", "zzz", "c"];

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
        a.add(o, layer);
        b.add(o, layer);
      }
      if (step % 250 === 249) same(a, b, queries);
    }
    same(a, b, queries);
    for (let i = 0; i < 400; i++) {
      const id = `obs_${i}`;
      expect([b.has(id), b.sessionOf(id), b.layerOf(id)]).toEqual([a.has(id), a.sessionOf(id), a.layerOf(id)]);
    }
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

  it("starts from an empty file whatever was at the path", () => {
    const dir = mkdtempSync(join(tmpdir(), "kw-"));
    try {
      const path = join(dir, "keyword-index.sqlite");
      writeFileSync(path, "not a database");
      const b = new SqliteSearchIndex(path);
      expect(b.size).toBe(0);
      b.add(obs(rng(3), "obs_1"));
      b.close();
      const again = new SqliteSearchIndex(path);
      expect(again.size).toBe(0);
      expect(again.search("redis")).toEqual([]);
      again.close();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
