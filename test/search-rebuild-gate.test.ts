import { describe, it, expect, afterEach, vi } from "vitest";

vi.mock("../src/logger.js", () => ({
  logger: { info: vi.fn(), warn: vi.fn(), error: vi.fn() },
}));
vi.mock("../src/state/keyed-mutex.js", () => ({
  withKeyedLock: <T>(_key: string, fn: () => Promise<T>) => fn(),
}));
vi.mock("../src/functions/audit.js", () => ({ recordAudit: vi.fn() }));
vi.mock("../src/functions/access-tracker.js", () => ({ recordAccessBatch: vi.fn(), deleteAccessLog: vi.fn() }));
vi.mock("../src/config.js", () => ({ getAgentId: () => undefined, isAgentScopeIsolated: () => false }));

import {
  registerSearchFunction,
  rebuildKeywordIndex,
  markKeywordRebuildPending,
  keywordIndexSearchable,
  isKeywordRebuildInProgress,
  KEYWORD_INDEX_REBUILDING_MESSAGE,
} from "../src/functions/search.js";

function makeKV() {
  const listed: string[] = [];
  return {
    listed,
    get: async () => null,
    set: async (_s: string, _k: string, d: unknown) => d,
    delete: async () => {},
    list: async (scope: string) => {
      listed.push(scope);
      return [];
    },
  };
}

function makeSdk() {
  const functions = new Map<string, Function>();
  return {
    registerFunction: (id: string, handler: Function) => functions.set(id, handler),
    registerTrigger: () => {},
    trigger: async (input: string | { function_id: string; payload: unknown }, data?: unknown) => {
      const id = typeof input === "string" ? input : input.function_id;
      const payload = typeof input === "string" ? data : input.payload;
      const fn = functions.get(id);
      if (!fn) throw new Error(`No function registered: ${id}`);
      return fn(payload);
    },
  };
}

import { setHybridRanker } from "../src/functions/search.js";

describe("search while the keyword index is rebuilt", () => {
  afterEach(async () => {
    delete process.env["AGENTMEMORY_SEARCH_DURING_REBUILD"];
    await rebuildKeywordIndex(makeKV() as never); // clears the pending mark
  });

  it("is searchable until a rebuild is marked pending, and again once it ends", async () => {
    expect(keywordIndexSearchable()).toBe(true);
    markKeywordRebuildPending();
    expect(isKeywordRebuildInProgress()).toBe(true);
    expect(keywordIndexSearchable()).toBe(false);
    await rebuildKeywordIndex(makeKV() as never);
    expect(keywordIndexSearchable()).toBe(true);
  });

  it("is searchable while rebuilding when asked to answer from the partial index", () => {
    markKeywordRebuildPending();
    process.env["AGENTMEMORY_SEARCH_DURING_REBUILD"] = "allow";
    expect(keywordIndexSearchable()).toBe(true);
  });

  it("lets concurrent cold-start queries share the rebuild the first of them began", async () => {
    let release!: () => void;
    const hold = new Promise<void>((r) => (release = r));
    const kv = { ...makeKV(), list: async (scope: string) => { kv.listed.push(scope); await hold; return []; } };
    const sdk = makeSdk();
    registerSearchFunction(sdk as never, kv as never);
    const first = sdk.trigger("mem::search", { query: "alpha" });
    const second = sdk.trigger("mem::search", { query: "beta" });
    await new Promise((r) => setTimeout(r, 20));
    release();
    await expect(Promise.all([first, second])).resolves.toHaveLength(2);
  });

  it("with the old behaviour asked for, answers from the partial index and still starts no second rebuild beside the boot one", async () => {
    const kv = makeKV();
    const sdk = makeSdk();
    registerSearchFunction(sdk as never, kv as never);
    markKeywordRebuildPending();
    process.env["AGENTMEMORY_SEARCH_DURING_REBUILD"] = "allow";
    await expect(sdk.trigger("mem::search", { query: "anything" })).resolves.toBeDefined();
    expect(kv.listed).toEqual([]);
  });

  it("does not fall back to the partial index when the rebuild begins while a search is running", async () => {
    const sdk = makeSdk();
    registerSearchFunction(sdk as never, makeKV() as never);
    setHybridRanker(async () => {
      markKeywordRebuildPending(); // a rebuild starts after the first check
      throw new Error(`search: ${KEYWORD_INDEX_REBUILDING_MESSAGE}`);
    });
    try {
      await expect(sdk.trigger("mem::search", { query: "anything" })).rejects.toThrow(KEYWORD_INDEX_REBUILDING_MESSAGE);
    } finally {
      setHybridRanker(null);
    }
  });

  it("makes mem::search say so instead of answering from a partial index, and does not start a second rebuild", async () => {
    const kv = makeKV();
    const sdk = makeSdk();
    registerSearchFunction(sdk as never, kv as never);
    markKeywordRebuildPending();
    await expect(sdk.trigger("mem::search", { query: "anything" })).rejects.toThrow(KEYWORD_INDEX_REBUILDING_MESSAGE);
    expect(kv.listed).toEqual([]); // the cold-start rebuild, which would clear the index being built, was not started
    await rebuildKeywordIndex(makeKV() as never);
    await expect(sdk.trigger("mem::search", { query: "anything" })).resolves.toBeDefined();
  });
});
