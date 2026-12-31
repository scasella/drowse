import { sha256 } from "@noble/hashes/sha2.js";
import { bytesToHex } from "@noble/hashes/utils.js";
import { unzipSync } from "fflate";
import type { RuntimeWitnessService } from "../runtime/contracts";
import type { WitnessVerificationJSON } from "../types";
import { ensure, finite, recompute, same, type Receipt } from "./metrics";

export const MAX_WITNESS_BYTES = 128 * 1024 * 1024;
export type OfflineReport = WitnessVerificationJSON & { bundle_sha256?: string };
type Seal = Parameters<RuntimeWitnessService["seal"]>[0];
type Files = Record<string, string>;
const required = ["manifest.json", "program.json", "receipts.jsonl", "split_lockbox.json", "claims.json"];
const protocols = ["envelope", "null_arena", "crossed_s4", "multi_foil", "xray", "custom"];
const hex = /^[a-f0-9]{64}$/;
const encoder = new TextEncoder();
const decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
const digest = (data: string | Uint8Array) => bytesToHex(sha256(typeof data === "string" ? encoder.encode(data) : data));

function bounds(name: string, bytes: number, total: number) {
  ensure(required.includes(name) || /^program-[a-f0-9]{64}\.json$/.test(name), "Unexpected witness member");
  ensure(total <= MAX_WITNESS_BYTES && (name !== "manifest.json" || bytes <= 1024 ** 2), "Witness exceeds size limit");
}

// unzipSync trusts the directory's uncompressed length and does not check CRCs.
// Check both headers and reserve a sentinel byte for each deflated member, so
// understated lengths cannot silently turn an oversized stream into valid JSON.
const crcTable = Uint32Array.from({ length: 256 }, (_, i) => {
  for (let j = 0; j < 8; j++) i = (i >>> 1) ^ (i & 1 ? 0xedb88320 : 0);
  return i;
});
function crc32(bytes: Uint8Array) {
  let crc = -1;
  for (const b of bytes) crc = (crc >>> 8) ^ crcTable[(crc ^ b) & 255];
  return ~crc >>> 0;
}

function unzip(raw: Uint8Array): Files {
  let data = raw;
  let view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const u16 = (i: number) => view.getUint16(i, true);
  const u32 = (i: number) => view.getUint32(i, true);
  let end = data.length - 22;
  while (end > 0 && data.length - end <= 65557 && u32(end) !== 0x06054b50) end--;
  ensure(end > 0 && u32(end) === 0x06054b50 && end + 22 + u16(end + 20) === data.length
    && u32(end - 20) !== 0x07064b50 && u32(end + 4) === 0, "Invalid ZIP directory");
  const count = u16(end + 10), start = u32(end + 16);
  ensure(count <= 4096 && count === u16(end + 8) && start + u32(end + 12) === end, "Invalid ZIP entry count or size");
  const entries = new Map<string, { length: number; crc: number }>();
  let pos = start, total = 0;
  for (let i = 0; i < count; i++) {
    const local = u32(pos + 42), method = u16(pos + 10), flags = u16(pos + 8);
    const size = u32(pos + 20), length = u32(pos + 24), nameLength = u16(pos + 28);
    const name = decoder.decode(data.subarray(pos + 46, pos + 46 + nameLength));
    bounds(name, length, total += length);
    const kind = u16(pos + 40) & 0xf000;
    ensure(u32(pos) === 0x02014b50 && u32(local) === 0x04034b50 && !entries.has(name)
      && (kind === 0 || kind === 0x8000) && !(flags & 1) && flags === u16(local + 6)
      && method === u16(local + 8) && (method === 8 || (method === 0 && size === length))
      && length <= 100 * Math.max(1, size) && u16(local + 26) === nameLength
      && decoder.decode(data.subarray(local + 30, local + 30 + nameLength)) === name
      && local + 30 + nameLength + u16(local + 28) + size <= start, "Unsafe ZIP entry");
    entries.set(name, { length, crc: u32(pos + 16) });
    if (method === 8) {
      if (data === raw) {
        data = new Uint8Array(raw);
        view = new DataView(data.buffer);
      }
      view.setUint32(pos + 24, length + 1, true);
    }
    pos += 46 + nameLength + u16(pos + 30) + u16(pos + 32);
  }
  ensure(pos === end, "Truncated ZIP directory");
  const members = unzipSync(data);
  const files: Files = {};
  for (const [name, { length, crc }] of entries) {
    const bytes = members[name];
    ensure(bytes.length === length && crc32(bytes) === crc, "Corrupt or oversized ZIP member");
    files[name] = decoder.decode(bytes);
  }
  return files;
}

// The browser writes sorted, compact JSON. Python additionally escapes non-ASCII
// code units and preserves float tokens such as 1.0 and 1e-06. Keep the exact
// canonical slices of evaluation inputs so those differences survive hashing.
function pythonFloat(n: number) {
  if (Object.is(n, -0)) return "-0.0";
  if (Math.abs(n) >= 1e16 || (n !== 0 && Math.abs(n) < 1e-4)) {
    return n.toExponential().replace(/e-(\d)$/, "e-0$1");
  }
  return Number.isInteger(n) ? n + ".0" : String(n);
}
function parse(text: string, mode: "plain" | "browser" | "zip", hashes?: WeakMap<object, Map<string, string>>) {
  const compact = mode !== "plain";
  let offset = 0;
  const token = /true|false|null|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?/y;
  function space() {
    if (!compact) while (offset < text.length && /[ \n\r\t]/.test(text[offset])) offset++;
  }
  function take(char: string) {
    space();
    if (text[offset] !== char) return false;
    offset++;
    return true;
  }
  function string(): string {
    const start = offset;
    ensure(text[offset++] === '"', "Expected a JSON string");
    while (offset < text.length && text[offset] !== '"') {
      if (text[offset++] === "\\") offset++;
    }
    const raw = text.slice(start, ++offset);
    const value: string = JSON.parse(raw);
    if (compact) {
      const js = JSON.stringify(value);
      ensure(raw === js || (mode === "zip" && raw === js.replace(/[\u007f-\uffff]/g,
        ch => "\\u" + ch.charCodeAt(0).toString(16).padStart(4, "0"))), "Noncanonical JSON string");
    }
    return value;
  }
  function value(depth: number): unknown {
    ensure(depth <= 128, "JSON nesting limit exceeded");
    space();
    if (text[offset] === '"') return string();
    if (take("{")) {
      const obj: Record<string, unknown> = Object.create(null);
      let prev: string | undefined;
      if (take("}")) return obj;
      do {
        space();
        const key = string();
        ensure(!Object.hasOwn(obj, key) && (!compact || prev === undefined || prev < key), "Duplicate or unsorted JSON key");
        prev = key;
        ensure(take(":"), "Expected a JSON field");
        const start = offset;
        obj[key] = value(depth + 1);
        if (hashes && ["item", "item_id", "prompt"].includes(key)) {
          if (!hashes.has(obj)) hashes.set(obj, new Map());
          hashes.get(obj)!.set(key, digest(text.slice(start, offset)));
        }
      } while (take(","));
      ensure(take("}"), "Invalid JSON object");
      return obj;
    }
    if (take("[")) {
      const items: unknown[] = [];
      if (take("]")) return items;
      do { items.push(value(depth + 1)); } while (take(","));
      ensure(take("]"), "Invalid JSON array");
      return items;
    }
    token.lastIndex = offset;
    const raw = token.exec(text)?.[0];
    ensure(raw, "Invalid JSON value");
    offset += raw.length;
    if (raw === "null" || raw === "true" || raw === "false") return JSON.parse(raw);
    const n = finite(Number(raw));
    ensure(!compact || raw === String(n) || (mode === "zip" && (raw === pythonFloat(n)
      || (!Number.isSafeInteger(n) && /^-?\d+$/.test(raw)))), "Noncanonical JSON number");
    return n;
  }
  const result = value(0);
  space();
  ensure(offset === text.length, "Trailing JSON data");
  return result;
}

function browserFiles(text: string, report: OfflineReport) {
  const wrapper = parse(text, "plain") as { files: Files; bundle_sha256: string };
  const { files } = wrapper;
  ensure(Object.keys(wrapper).length === 2 && files && typeof files === "object" && !Array.isArray(files)
    && Object.keys(files).length <= 4096, "Invalid witness wrapper");
  let total = 0;
  const sorted: Files = {};
  for (const name of Object.keys(files).sort()) {
    ensure(typeof files[name] === "string", "Expected UTF-8 member text");
    const size = encoder.encode(files[name]).length;
    bounds(name, size, total += size);
    sorted[name] = files[name];
  }
  report.bundle_sha256 = digest(JSON.stringify(sorted));
  ensure(report.bundle_sha256 === wrapper.bundle_sha256, "Bundle digest mismatch");
  return files;
}

function read(files: Files, mode: "browser" | "zip") {
  ensure(required.every(k => Object.hasOwn(files, k)), "Missing witness member");
  const manifest = parse(files["manifest.json"], mode) as Record<string, unknown>;
  const protocol = manifest.protocol;
  const inventory = Object.fromEntries(Object.entries(files).filter(([k]) => k !== "manifest.json")
    .map(([k, v]) => [k, digest(v)]));
  ensure(manifest.format_version === 1 && typeof protocol === "string" && protocols.includes(protocol)
    && typeof manifest.created_at_utc === "string" && manifest.created_at_utc
    && typeof manifest.drowse_version === "string" && manifest.drowse_version
    && "model_source_fingerprint" in manifest && "loaded_model_fingerprint" in manifest
    && same(inventory, manifest.sha256_inventory), "Invalid manifest or file inventory");

  const programs = new Set<string>();
  for (const [name, raw] of Object.entries(files)) {
    if (!name.startsWith("program") || (name === "program.json" && raw === "null")) continue;
    // The Rust serializer owns field order and number formatting in program JSON.
    const hash = inventory[name], program = parse(raw, "plain");
    ensure((name === "program.json" || name === `program-${hash}.json`) && program && typeof program === "object"
      && !Array.isArray(program) && !programs.has(hash), "Invalid program");
    programs.add(hash);
  }

  const hashes = new WeakMap<object, Map<string, string>>();
  const lines = files["receipts.jsonl"].split("\n");
  ensure(lines.pop() === "" && lines.length, "Expected nonempty JSONL with a final newline");
  const receipts = lines.map(line => parse(line, mode, hashes) as Receipt);
  const refs = new Set<string>(), evaluated = new Set<string>();
  function register(obj: object, key: string) {
    const hash = hashes.get(obj)?.get(key);
    ensure(hash, "Missing evaluation item or prompt");
    evaluated.add(hash);
  }
  function visit(row: Receipt) {
    if (row.steering || "program_sha256" in row) {
      ensure(row.program_sha256 && programs.has(row.program_sha256), "Missing steering program");
      refs.add(row.program_sha256);
    }
    const key = ["item", "prompt", "item_id"].find(k => row[k] != null);
    ensure(key, "Missing receipt identity");
    register(row, key);
    if ("panels" in row) {
      ensure(Array.isArray(row.panels), "Invalid panels");
      for (const panel of row.panels) register(panel, "prompt");
    }
    if ("trials" in row) {
      ensure(Array.isArray(row.trials), "Invalid trials");
      row.trials.forEach(visit);
    }
  }
  receipts.forEach(visit);
  ensure(refs.size === programs.size, "Unreferenced steering program");
  const lock = parse(files["split_lockbox.json"], mode) as Required<NonNullable<Seal["split_lockbox"]>>;
  ensure(Object.keys(lock).length === 3 && [lock.dev_hashes, lock.eval_hashes, lock.excluded_hashes].every(
    list => Array.isArray(list) && list.every(v => typeof v === "string" && hex.test(v))), "Invalid split lockbox");
  const claims = parse(files["claims.json"], mode) as { summary: Record<string, unknown>; claims: Required<Seal>["claims"] };
  return { protocol, receipts, evaluated, lock, claims };
}

const aliases = new Map([["S_4", "s4"], ["S_2", "s2"], ["Δ_specific", "delta_specific"]]);
function metric(summary: Record<string, unknown>, path: string) {
  let value: unknown = summary;
  for (const key of (aliases.get(path) ?? path).split(".")) {
    ensure(value && typeof value === "object" && !Array.isArray(value) && Object.hasOwn(value, key), "Unknown metric " + path);
    value = (value as Record<string, unknown>)[key];
  }
  return value;
}

export function verifyWitnessBundle(input: Uint8Array | string): OfflineReport {
  const report: OfflineReport = { status: "PASS", tamper_detected: false, discrepancies: 0,
    findings: [], summary: {}, predicates: Object.create(null) };
  let stage = "FAIL_TAMPER";
  try {
    ensure(input.length <= MAX_WITNESS_BYTES && (typeof input !== "string" || encoder.encode(input).length <= MAX_WITNESS_BYTES),
      "Witness exceeds size limit");
    const zip = typeof input !== "string" && input[0] === 0x50 && input[1] === 0x4b;
    if (zip) report.bundle_sha256 = digest(input);
    const files = zip ? unzip(input) : browserFiles(typeof input === "string" ? input : decoder.decode(input), report);
    const { protocol, receipts, evaluated, lock, claims } = read(files, zip ? "zip" : "browser");
    const registered = new Set(lock.eval_hashes);
    for (const key of new Set([...lock.dev_hashes, ...lock.excluded_hashes])) {
      if (registered.has(key)) report.findings.push("Evaluation overlap " + key);
    }
    for (const key of evaluated) if (!registered.has(key)) report.findings.push("Unregistered evaluation item " + key);
    if (report.findings.length) report.status = "FAIL_SPLIT_LEAK";
    else {
      stage = "FAIL_RECOMPUTE_MISMATCH";
      const summary = report.summary = recompute(protocol, receipts, zip);
      const allowRounding = zip && (protocol === "xray" || protocol === "envelope");
      ensure(Array.isArray(claims.claims) && Object.keys(claims.summary).length, "Missing claims or summary");
      const keys = new Set(Object.keys(claims.summary).map(k => aliases.get(k) ?? k));
      for (const key of Object.keys(summary)) if (!keys.has(key)) report.findings.push("Missing metric " + key);
      for (const [key, value] of Object.entries(claims.summary)) {
        if (!same(metric(summary, key), value, allowRounding)) report.findings.push("Summary mismatch at " + key);
      }
      for (const claim of claims.claims) {
        const { id, op } = claim;
        ensure(typeof id === "string" && id && !Object.hasOwn(report.predicates, id), "Invalid or duplicate claim ID");
        const x = finite(metric(summary, claim.metric)), t = finite(claim.threshold);
        if (!same(x, finite(claim.claimed_value), allowRounding)) report.findings.push("Claimed value mismatch at " + id);
        const ops = { ">": x > t, ">=": x >= t, "<": x < t, "<=": x <= t, "==": x === t };
        ensure(typeof op === "string" && Object.hasOwn(ops, op), "Invalid claim predicate");
        report.predicates[id] = ops[op];
      }
      if (report.findings.length) report.status = stage;
      else if (Object.values(report.predicates).includes(false)) report.status = "FAIL_CLAIM";
    }
  } catch (error) {
    report.status = stage;
    report.tamper_detected = stage === "FAIL_TAMPER";
    report.findings.push(error instanceof Error ? error.message : "Invalid bundle");
  }
  report.discrepancies = report.findings.length;
  return report;
}
