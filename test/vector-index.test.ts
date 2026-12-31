import { describe, it, expect, beforeEach } from "vitest";
import { VectorIndex } from "../src/state/vector-index.js";

describe("VectorIndex", () => {
  let index: VectorIndex;

  beforeEach(() => {
    index = new VectorIndex();
  });

  it("starts empty", () => {
    expect(index.size).toBe(0);
  });

  it("adds and retrieves vectors", () => {
    index.add("obs_1", "ses_1", new Float32Array([0.1, 0.2, 0.3]));
    expect(index.size).toBe(1);
  });

  it("removes a vector", () => {
    index.add("obs_1", "ses_1", new Float32Array([0.1, 0.2, 0.3]));
    index.remove("obs_1");
    expect(index.size).toBe(0);
  });

  it("returns empty array when searching empty index", () => {
    const results = index.search(new Float32Array([0.1, 0.2, 0.3]));
    expect(results).toEqual([]);
  });

  it("returns results sorted by cosine similarity", () => {
    index.add("obs_close", "ses_1", new Float32Array([1, 0, 0]));
    index.add("obs_far", "ses_1", new Float32Array([0, 1, 0]));
    index.add("obs_medium", "ses_1", new Float32Array([0.7, 0.7, 0]));

    const results = index.search(new Float32Array([1, 0, 0]));
    expect(results[0].obsId).toBe("obs_close");
    expect(results[0].score).toBeCloseTo(1.0, 5);
    expect(results[1].obsId).toBe("obs_medium");
    expect(results[2].obsId).toBe("obs_far");
    expect(results[2].score).toBeCloseTo(0.0, 5);
  });

  it("scores as the plain cosine does, whatever the length, magnitude or way in", () => {
    const cosine = (a: Float32Array, b: Float32Array) => {
      let [dot, aa, bb] = [0, 0, 0];
      for (let i = 0; i < a.length; i++) {
        dot += a[i] * b[i];
        aa += a[i] * a[i];
        bb += b[i] * b[i];
      }
      return dot / (Math.sqrt(aa) * Math.sqrt(bb));
    };
    for (const dimensions of [1, 3, 4, 7, 1024]) {
      const vector = (n: number) => Float32Array.from({ length: dimensions }, (_, i) => Math.sin(n * 7.3 + i * 1.7) * (n + 1));
      const query = vector(50);
      const added = new VectorIndex();
      const loaded = new VectorIndex();
      for (let n = 0; n < 20; n++) {
        added.add(`obs_${n}`, "ses_1", vector(n));
        loaded.loadPersisted(`obs_${n}`, "ses_1", vector(n));
      }
      added.add("obs_0", "ses_1", vector(33)); // a vector that is replaced
      loaded.loadPersisted("obs_0", "ses_1", vector(33));
      const restored = new VectorIndex();
      restored.restoreFrom(added);
      const expected = Array.from({ length: 20 }, (_, n) => ({ obsId: `obs_${n}`, score: cosine(query, vector(n || 33)) }))
        .sort((a, b) => b.score - a.score);
      for (const each of [added, loaded, restored, VectorIndex.deserialize(added.serialize())]) {
        const results = each.search(query, 20);
        if (dimensions > 1) expect(results.map((r) => r.obsId)).toEqual(expected.map((e) => e.obsId));
        results.forEach((r, i) => expect(r.score).toBeCloseTo(expected[i].score, 12));
      }
    }
  });

  it("scores 0 for a vector of zeros or of another length", () => {
    index.add("obs_zero", "ses_1", new Float32Array(3));
    index.add("obs_long", "ses_1", new Float32Array([1, 0, 0, 0]));
    expect(index.search(new Float32Array([1, 0, 0])).map((r) => r.score)).toEqual([0, 0]);
    expect(index.search(new Float32Array(3)).map((r) => r.score)).toEqual([0, 0]);
  });

  it("asks for a layer only when one is wanted", () => {
    index.add("obs_1", "ses_1", new Float32Array([1, 0]));
    let asked = 0;
    const layerOf = () => (asked++, "memory" as const);
    expect(index.search(new Float32Array([1, 0]), 5, "all", layerOf)).toHaveLength(1);
    expect(asked).toBe(0);
    expect(index.search(new Float32Array([1, 0]), 5, "memory", layerOf)).toHaveLength(1);
    expect(index.search(new Float32Array([1, 0]), 5, "observation", layerOf)).toHaveLength(0);
  });

  it("respects the limit parameter", () => {
    for (let i = 0; i < 10; i++) {
      index.add(`obs_${i}`, "ses_1", new Float32Array([i * 0.1, 0.5, 0.5]));
    }
    const results = index.search(new Float32Array([0.9, 0.5, 0.5]), 3);
    expect(results.length).toBe(3);
  });

  it("clears all vectors", () => {
    index.add("obs_1", "ses_1", new Float32Array([0.1, 0.2, 0.3]));
    index.add("obs_2", "ses_1", new Float32Array([0.4, 0.5, 0.6]));
    index.clear();
    expect(index.size).toBe(0);
    expect(index.search(new Float32Array([0.1, 0.2, 0.3]))).toEqual([]);
  });

  it("serialize and deserialize round-trip preserves data", () => {
    index.add("obs_1", "ses_1", new Float32Array([0.1, 0.2, 0.3]));
    index.add("obs_2", "ses_2", new Float32Array([0.4, 0.5, 0.6]));

    const json = index.serialize();
    const restored = VectorIndex.deserialize(json);

    expect(restored.size).toBe(2);
    const results = restored.search(new Float32Array([0.1, 0.2, 0.3]), 2);
    expect(results.length).toBe(2);
    expect(results[0].obsId).toBe("obs_1");
    expect(results[0].sessionId).toBe("ses_1");
  });

  it("handles zero vectors without error", () => {
    index.add("obs_zero", "ses_1", new Float32Array([0, 0, 0]));
    const results = index.search(new Float32Array([1, 0, 0]));
    expect(results[0].score).toBe(0);
  });

  it("round-trip preserves dim + identity for pooled-Buffer sizes", () => {
    // 384-dim floats = 1536 bytes, comfortably inside Node's 8KB Buffer
    // pool. Without explicit byteOffset/byteLength in the base64 round-trip,
    // deserialise reads pool offset 0 and reports the entire pool as a
    // 2048-element view, which the live index then rejects with
    // "dimensions seen on disk: 2048".
    const DIM = 384;
    const vecs = Array.from({ length: 5 }, (_, n) => {
      const v = new Float32Array(DIM);
      for (let i = 0; i < DIM; i++) v[i] = n * 1000 + i;
      return v;
    });
    vecs.forEach((v, n) => index.add(`obs_${n}`, "ses_1", v));

    const restored = VectorIndex.deserialize(index.serialize());
    expect(restored.size).toBe(5);
    const { mismatches } = restored.validateDimensions(DIM);
    expect(mismatches).toEqual([]);
    for (let n = 0; n < 5; n++) {
      const results = restored.search(vecs[n], 1);
      expect(results[0].obsId).toBe(`obs_${n}`);
      expect(results[0].score).toBeCloseTo(1.0, 4);
    }
  });

  it("preserves bytes when source Float32Array is itself a sliced view", () => {
    // The encode side has the same risk: passing arr.buffer drops the
    // slice metadata if arr is a sub-view (subarray / typedArray.set).
    const backing = new Float32Array(8);
    for (let i = 0; i < 8; i++) backing[i] = i;
    const slice = backing.subarray(2, 6); // values 2, 3, 4, 5

    index.add("obs_slice", "ses_1", slice);
    const restored = VectorIndex.deserialize(index.serialize());
    const results = restored.search(new Float32Array([2, 3, 4, 5]), 1);
    expect(results[0].obsId).toBe("obs_slice");
    expect(results[0].score).toBeCloseTo(1.0, 4);
  });
});
