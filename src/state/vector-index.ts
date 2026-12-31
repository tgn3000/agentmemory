import type { CaptureVectors } from "../capture/vector-receipts.js";
import { matchesSearchLayer, type SearchLayer, type SearchLayerResolver } from "./search-layer.js";

export function float32ToBase64(arr: Float32Array): string {
  return Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength).toString(
    "base64",
  );
}

export function base64ToFloat32(b64: string): Float32Array {
  const buf = Buffer.from(b64, "base64");
  return new Float32Array(
    buf.buffer,
    buf.byteOffset,
    buf.byteLength / Float32Array.BYTES_PER_ELEMENT,
  );
}

function dotProduct(a: Float32Array, b: Float32Array): number {
  // Four sums let the CPU overlap the additions: half the time of one.
  let s0 = 0;
  let s1 = 0;
  let s2 = 0;
  let s3 = 0;
  const whole = a.length & ~3;
  for (let i = 0; i < whole; i += 4) {
    s0 += a[i] * b[i];
    s1 += a[i + 1] * b[i + 1];
    s2 += a[i + 2] * b[i + 2];
    s3 += a[i + 3] * b[i + 3];
  }
  for (let i = whole; i < a.length; i++) s0 += a[i] * b[i];
  return s0 + s1 + s2 + s3;
}

function magnitude(a: Float32Array): number {
  return Math.sqrt(dotProduct(a, a));
}

// An embedding does not change once it is stored: search uses the magnitude it had then. To change one, add it again.
export type VectorEntry = { embedding: Float32Array; sessionId: string };

export type VectorChangeListener = (obsId: string | null, entry: VectorEntry | null) => void;

export class VectorIndex {
  captureVectors?: CaptureVectors;
  private vectors: Map<string, VectorEntry & { magnitude: number }> = new Map();
  private changes: Map<string, boolean> = new Map();
  private listener: VectorChangeListener | null = null;

  setChangeListener(listener: VectorChangeListener | null): void {
    this.listener = listener;
  }

  add(obsId: string, sessionId: string, embedding: Float32Array): void {
    if (this.captureVectors && this.vectors.has(obsId)) this.captureVectors.remove(obsId);
    const entry = { embedding, sessionId };
    this.vectors.set(obsId, { ...entry, magnitude: magnitude(embedding) });
    this.changes.set(obsId, true);
    this.listener?.(obsId, entry);
  }

  remove(obsId: string): void {
    this.captureVectors?.remove(obsId);
    if (this.vectors.delete(obsId)) {
      this.changes.set(obsId, false);
      this.listener?.(obsId, null);
    }
  }

  has(obsId: string): boolean {
    return this.vectors.has(obsId);
  }

  get(obsId: string): VectorEntry | undefined {
    return this.vectors.get(obsId);
  }

  entries(): IterableIterator<[string, VectorEntry]> {
    return this.vectors.entries();
  }

  loadPersisted(obsId: string, sessionId: string, embedding: Float32Array): void {
    this.vectors.set(obsId, { embedding, sessionId, magnitude: magnitude(embedding) });
  }

  get pendingChanges(): number {
    return this.changes.size;
  }

  takeChanges(): Map<string, boolean> {
    const taken = this.changes;
    this.changes = new Map();
    return taken;
  }

  returnChanges(changes: Map<string, boolean>): void {
    for (const [obsId, present] of changes) {
      if (!this.changes.has(obsId)) this.changes.set(obsId, present);
    }
  }

  markRemoved(obsId: string): void {
    if (!this.vectors.has(obsId)) this.changes.set(obsId, false);
  }

  markAllChanged(): void {
    for (const obsId of this.vectors.keys()) this.changes.set(obsId, true);
  }

  search(
    query: Float32Array,
    limit = 20,
    targetLayer: SearchLayer = "all",
    resolveLayer?: SearchLayerResolver,
    accepts?: (obsId: string) => boolean,
  ): Array<{ obsId: string; sessionId: string; score: number }> {
    const results: Array<{
      obsId: string;
      sessionId: string;
      score: number;
    }> = [];
    let minScore = -Infinity;
    const queryMagnitude = magnitude(query);

    for (const [obsId, entry] of this.vectors) {
      if (accepts && !accepts(obsId)) continue;
      if (targetLayer !== "all" && !matchesSearchLayer(obsId, entry.sessionId, targetLayer, resolveLayer?.(obsId, entry.sessionId))) continue;
      const magnitudes = queryMagnitude * entry.magnitude;
      const score =
        magnitudes === 0 || query.length !== entry.embedding.length ? 0 : dotProduct(query, entry.embedding) / magnitudes;
      if (results.length < limit) {
        results.push({ obsId, sessionId: entry.sessionId, score });
        if (results.length === limit) {
          results.sort((a, b) => a.score - b.score);
          minScore = results[0].score;
        }
      } else if (score > minScore) {
        results[0] = { obsId, sessionId: entry.sessionId, score };
        results.sort((a, b) => a.score - b.score);
        minScore = results[0].score;
      }
    }

    results.sort((a, b) => b.score - a.score);
    return results;
  }

  get size(): number {
    return this.vectors.size;
  }

  // Walks every stored vector and returns the obsIds whose dimension
  // doesn't match `expected`, plus the set of distinct dimensions seen.
  // Used by the persistence-restore guard in src/index.ts to refuse
  // loading any index containing wrong-dimension vectors — including
  // legacy on-disk indexes written before the live-API dimension guard
  // existed (where a mid-session provider swap could mix dimensions
  // inside a single index). Empty `mismatches` plus a single-entry
  // `seenDimensions` matching `expected` is the only clean state.
  validateDimensions(
    expected: number,
  ): { mismatches: Array<{ obsId: string; dim: number }>; seenDimensions: Set<number> } {
    const mismatches: Array<{ obsId: string; dim: number }> = [];
    const seenDimensions = new Set<number>();
    for (const [obsId, entry] of this.vectors) {
      const dim = entry.embedding.length;
      seenDimensions.add(dim);
      if (dim !== expected) {
        mismatches.push({ obsId, dim });
      }
    }
    return { mismatches, seenDimensions };
  }

  clear(): void {
    this.captureVectors?.clear();
    const hadVectors = this.vectors.size > 0;
    for (const obsId of this.vectors.keys()) this.changes.set(obsId, false);
    this.vectors.clear();
    if (hadVectors) this.listener?.(null, null);
  }

  restoreFrom(other: VectorIndex): void {
    const src = (other as any).vectors as Map<
      string,
      { embedding: Float32Array; sessionId: string }
    >;
    this.vectors = new Map();
    for (const [obsId, entry] of src) {
      this.loadPersisted(obsId, entry.sessionId, new Float32Array(entry.embedding));
    }
    this.changes = new Map(other.changes);
  }

  serialize(): string {
    const data: Array<[string, { embedding: string; sessionId: string }]> = [];
    for (const [obsId, entry] of this.vectors) {
      data.push([
        obsId,
        {
          embedding: float32ToBase64(entry.embedding),
          sessionId: entry.sessionId,
        },
      ]);
    }
    return JSON.stringify(data);
  }

  static deserialize(json: string): VectorIndex {
    const idx = new VectorIndex();
    let data: unknown;
    try {
      data = JSON.parse(json);
    } catch {
      return idx;
    }
    if (!Array.isArray(data)) return idx;
    for (const row of data) {
      try {
        if (!Array.isArray(row) || row.length < 2) continue;
        const [obsId, entry] = row;
        if (
          typeof obsId !== "string" ||
          typeof entry?.embedding !== "string" ||
          typeof entry?.sessionId !== "string"
        )
          continue;
        idx.loadPersisted(obsId, entry.sessionId, base64ToFloat32(entry.embedding));
      } catch {
        continue;
      }
    }
    return idx;
  }
}
