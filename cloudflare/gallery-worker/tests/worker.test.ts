import { describe, expect, it } from "vitest";
import { BRIEFING_CSP, handleRequest } from "../src/index";
import type { Env } from "../src/types";
import { GALLERY_MAX_HTML_BYTES } from "../src/validation";

interface StoredObject {
  body: string;
  httpMetadata?: R2HTTPMetadata;
  customMetadata?: Record<string, string>;
}

function createMockBucket(): R2Bucket {
  const store = new Map<string, StoredObject>();

  return {
    async get(key: string) {
      const entry = store.get(key);
      if (!entry) return null;
      return {
        key,
        size: new TextEncoder().encode(entry.body).byteLength,
        httpMetadata: entry.httpMetadata,
        customMetadata: entry.customMetadata,
        async text() {
          return entry.body;
        },
        async json() {
          return JSON.parse(entry.body);
        },
      } as unknown as R2ObjectBody;
    },
    async head(key: string) {
      const entry = store.get(key);
      if (!entry) return null;
      return {
        key,
        size: new TextEncoder().encode(entry.body).byteLength,
        httpMetadata: entry.httpMetadata,
        customMetadata: entry.customMetadata,
      } as unknown as R2Object;
    },
    async put(key: string, value: string | ArrayBuffer | ArrayBufferView | ReadableStream, options?: R2PutOptions) {
      const body = typeof value === "string" ? value : new TextDecoder().decode(value as ArrayBuffer);
      store.set(key, {
        body,
        httpMetadata: options?.httpMetadata as R2HTTPMetadata | undefined,
        customMetadata: options?.customMetadata,
      });
      return {
        key,
        size: new TextEncoder().encode(body).byteLength,
      } as unknown as R2Object;
    },
    async delete(keys: string | string[]) {
      const list = Array.isArray(keys) ? keys : [keys];
      for (const k of list) {
        store.delete(k);
      }
    },
  } as unknown as R2Bucket;
}

function makeEnv(overrides?: Partial<Env>): Env {
  return {
    GALLERY_BUCKET: createMockBucket(),
    GALLERY_WRITE_TOKEN: "write-secret-token",
    GALLERY_ADMIN_TOKEN: "admin-secret-token",
    ALLOWED_ORIGINS: "https://bartholomewtj.github.io",
    UNLISTED_TTL_DAYS: "90",
    ...overrides,
  };
}

const SAMPLE_HTML = `<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><style>body { color: #111; }</style></head>
<body><article><h1>Melatonin for chronic insomnia</h1><p>Modest effect on sleep onset.</p></article></body>
</html>`;

describe("evidence-brief-gallery Worker", () => {
  it("returns health and CORS headers for allowed origins only", async () => {
    const env = makeEnv();

    const allowed = await handleRequest(
      new Request("https://gallery.example.workers.dev/health", {
        headers: { Origin: "https://bartholomewtj.github.io" },
      }),
      env,
    );
    expect(allowed.status).toBe(200);
    expect(await allowed.json()).toEqual({ ok: true, service: "evidence-brief-gallery" });
    expect(allowed.headers.get("Access-Control-Allow-Origin")).toBe("https://bartholomewtj.github.io");
    expect(allowed.headers.get("Vary")).toBe("Origin");

    const localhost = await handleRequest(
      new Request("https://gallery.example.workers.dev/health", {
        headers: { Origin: "http://localhost:8000" },
      }),
      env,
    );
    expect(localhost.headers.get("Access-Control-Allow-Origin")).toBe("http://localhost:8000");

    const disallowed = await handleRequest(
      new Request("https://gallery.example.workers.dev/health", {
        headers: { Origin: "https://evil.example.com" },
      }),
      env,
    );
    expect(disallowed.headers.get("Access-Control-Allow-Origin")).toBeNull();
  });

  it("returns empty curated index when bucket has no index.json yet", async () => {
    const env = makeEnv();
    const res = await handleRequest(
      new Request("https://gallery.example.workers.dev/index.json", {
        headers: { Origin: "https://bartholomewtj.github.io" },
      }),
      env,
    );
    expect(res.status).toBe(200);
    expect(res.headers.get("Content-Type")).toBe("application/json; charset=utf-8");
    expect(res.headers.get("X-Content-Type-Options")).toBe("nosniff");
    expect(res.headers.get("Cache-Control")).toContain("s-maxage=300");
    const body = (await res.json()) as { items: unknown[] };
    expect(body.items).toEqual([]);
  });

  it("stores visitor briefings as unlisted with unguessable IDs and never auto-lists them", async () => {
    const env = makeEnv();

    // Missing or wrong bearer token fails with 401
    const unauth = await handleRequest(
      new Request("https://gallery.example.workers.dev/api/briefings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: "Test", html: SAMPLE_HTML }),
      }),
      env,
    );
    expect(unauth.status).toBe(401);

    const wrongToken = await handleRequest(
      new Request("https://gallery.example.workers.dev/api/briefings", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: "Bearer admin-secret-token",
        },
        body: JSON.stringify({ title: "Test", html: SAMPLE_HTML }),
      }),
      env,
    );
    expect(wrongToken.status).toBe(401);

    // Valid write token stores unlisted briefing
    const createdRes = await handleRequest(
      new Request("https://gallery.example.workers.dev/api/briefings", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: "Bearer write-secret-token",
        },
        body: JSON.stringify({ title: "  Melatonin   for insomnia ", html: SAMPLE_HTML }),
      }),
      env,
    );
    expect(createdRes.status).toBe(201);
    const created = (await createdRes.json()) as {
      ok: boolean;
      item: { id: string; title: string; html_url: string; unlisted: boolean; expires_at: string };
    };
    expect(created.ok).toBe(true);
    expect(created.item.id).toMatch(/^[0-9a-f]{32}$/);
    expect(created.item.title).toBe("Melatonin for insomnia");
    expect(created.item.unlisted).toBe(true);
    expect(created.item.expires_at).toBeTruthy();
    expect(created.item.html_url).toBe(`https://gallery.example.workers.dev/b/${created.item.id}`);

    // Curated /index.json MUST remain empty!
    const indexRes = await handleRequest(
      new Request("https://gallery.example.workers.dev/index.json"),
      env,
    );
    const index = (await indexRes.json()) as { items: unknown[] };
    expect(index.items).toEqual([]);

    // Unlisted briefing IS directly readable at /b/<id> with strict security headers
    const readRes = await handleRequest(
      new Request(`https://gallery.example.workers.dev/b/${created.item.id}`, {
        headers: { Origin: "https://bartholomewtj.github.io" },
      }),
      env,
    );
    expect(readRes.status).toBe(200);
    expect(readRes.headers.get("Content-Type")).toBe("text/html; charset=utf-8");
    expect(readRes.headers.get("X-Content-Type-Options")).toBe("nosniff");
    expect(readRes.headers.get("Content-Security-Policy")).toBe(BRIEFING_CSP);
    expect(readRes.headers.get("X-Robots-Tag")).toBe("noindex, nofollow");
    expect(readRes.headers.get("Access-Control-Allow-Origin")).toBe("https://bartholomewtj.github.io");
    expect(await readRes.text()).toBe(SAMPLE_HTML);
  });

  it("rejects scripts, event handlers, missing h1, and oversized payloads", async () => {
    const env = makeEnv();
    const post = (html: string) =>
      handleRequest(
        new Request("https://gallery.example.workers.dev/api/briefings", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: "Bearer write-secret-token",
          },
          body: JSON.stringify({ title: "Bad", html }),
        }),
        env,
      );

    expect((await post("")).status).toBe(400);
    expect((await post("<p>No heading</p>")).status).toBe(400);
    expect((await post("<h1>Hi</h1><script>alert(1)</script>")).status).toBe(400);
    expect((await post('<h1>Hi</h1><a href="javascript:alert(1)">x</a>')).status).toBe(400);
    expect((await post('<h1>Hi</h1><img src=x onerror="alert(1)">')).status).toBe(400);
    expect((await post("<h1>Hi</h1><iframe src='https://x'></iframe>")).status).toBe(400);
    expect((await post("<h1>Hi</h1>" + "a".repeat(GALLERY_MAX_HTML_BYTES + 10))).status).toBe(400);

    // Benign prose mentioning "only=" or "onset=" in a URL or text stays valid
    const benign = await post(
      '<h1>Clinical trial</h1><p>Onset=5 days; <a href="https://doi.org/10.1000/x?only=1">DOI</a></p>',
    );
    expect(benign.status).toBe(201);
  });

  it("supports admin seed, promote, inspect, and unpromote without letting write token curate", async () => {
    const env = makeEnv();

    // Write token CANNOT call admin endpoints
    const writeOnAdmin = await handleRequest(
      new Request("https://gallery.example.workers.dev/api/admin/promote", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: "Bearer write-secret-token",
        },
        body: JSON.stringify({ id: "f2e1a8674d2aafd3f06fe43dfddc591b" }),
      }),
      env,
    );
    expect(writeOnAdmin.status).toBe(401);

    // Admin seeds a curated briefing preserving its legacy 32-hex ID and date
    const seedRes = await handleRequest(
      new Request("https://gallery.example.workers.dev/api/admin/seed", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: "Bearer admin-secret-token",
        },
        body: JSON.stringify({
          id: "f2e1a8674d2aafd3f06fe43dfddc591b",
          title: "Melatonin for sleep onset and sleep quality in adults with chronic insomnia",
          date: "2026-10-28T21:00:18Z",
          html: SAMPLE_HTML,
          curated: true,
        }),
      }),
      env,
    );
    expect(seedRes.status).toBe(201);

    // Curated briefing appears in /index.json and has no noindex header
    const idx1 = (await (
      await handleRequest(new Request("https://gallery.example.workers.dev/index.json"), env)
    ).json()) as { items: Array<{ id: string; title: string; date: string; html_url: string }> };
    expect(idx1.items).toHaveLength(1);
    expect(idx1.items[0]?.id).toBe("f2e1a8674d2aafd3f06fe43dfddc591b");

    const curatedRead = await handleRequest(
      new Request("https://gallery.example.workers.dev/b/f2e1a8674d2aafd3f06fe43dfddc591b"),
      env,
    );
    expect(curatedRead.status).toBe(200);
    expect(curatedRead.headers.get("X-Robots-Tag")).toBeNull();
    expect(curatedRead.headers.get("Cache-Control")).toContain("s-maxage=3600");

    // Visitor uploads an unlisted briefing, then admin promotes it
    const visitor = (await (
      await handleRequest(
        new Request("https://gallery.example.workers.dev/api/briefings", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: "Bearer write-secret-token",
          },
          body: JSON.stringify({ title: "Newer clinical briefing", html: SAMPLE_HTML }),
        }),
        env,
      )
    ).json()) as { item: { id: string } };

    const promoteRes = await handleRequest(
      new Request("https://gallery.example.workers.dev/api/admin/promote", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: "Bearer admin-secret-token",
        },
        body: JSON.stringify({ id: visitor.item.id }),
      }),
      env,
    );
    expect(promoteRes.status).toBe(200);

    const idx2 = (await (
      await handleRequest(new Request("https://gallery.example.workers.dev/index.json"), env)
    ).json()) as { items: Array<{ id: string }> };
    expect(idx2.items.map((i) => i.id)).toEqual([
      visitor.item.id,
      "f2e1a8674d2aafd3f06fe43dfddc591b",
    ]);

    // Admin inspect reports curated state
    const inspectRes = await handleRequest(
      new Request(`https://gallery.example.workers.dev/api/admin/briefings/${visitor.item.id}`, {
        headers: { Authorization: "Bearer admin-secret-token" },
      }),
      env,
    );
    expect(inspectRes.status).toBe(200);
    const inspected = (await inspectRes.json()) as { in_index: boolean; metadata: { visibility: string } };
    expect(inspected.in_index).toBe(true);
    expect(inspected.metadata.visibility).toBe("curated");

    // Admin unpromotes without deleting object -> removed from index, still readable as unlisted
    const unpromoteRes = await handleRequest(
      new Request("https://gallery.example.workers.dev/api/admin/unpromote", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: "Bearer admin-secret-token",
        },
        body: JSON.stringify({ id: visitor.item.id }),
      }),
      env,
    );
    expect(unpromoteRes.status).toBe(200);
    const idx3 = (await (
      await handleRequest(new Request("https://gallery.example.workers.dev/index.json"), env)
    ).json()) as { items: Array<{ id: string }> };
    expect(idx3.items.map((i) => i.id)).toEqual(["f2e1a8674d2aafd3f06fe43dfddc591b"]);

    const stillReadable = await handleRequest(
      new Request(`https://gallery.example.workers.dev/b/${visitor.item.id}`),
      env,
    );
    expect(stillReadable.status).toBe(200);
    expect(stillReadable.headers.get("X-Robots-Tag")).toBe("noindex, nofollow");

    // Unpromote with delete_object removes the R2 object too
    const deleteRes = await handleRequest(
      new Request("https://gallery.example.workers.dev/api/admin/unpromote", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: "Bearer admin-secret-token",
        },
        body: JSON.stringify({ id: visitor.item.id, delete_object: true }),
      }),
      env,
    );
    expect(deleteRes.status).toBe(200);
    const gone = await handleRequest(
      new Request(`https://gallery.example.workers.dev/b/${visitor.item.id}`),
      env,
    );
    expect(gone.status).toBe(404);
  });

  it("returns 404 for expired unlisted briefings", async () => {
    const env = makeEnv();
    await env.GALLERY_BUCKET.put("briefings/abcd1234abcd1234.html", SAMPLE_HTML, {
      httpMetadata: { contentType: "text/html; charset=utf-8" },
      customMetadata: {
        title: "Expired",
        date: "2025-01-01T00:00:00Z",
        visibility: "unlisted",
        expires_at: "2025-04-01T00:00:00Z",
      },
    });
    const res = await handleRequest(
      new Request("https://gallery.example.workers.dev/b/abcd1234abcd1234"),
      env,
    );
    expect(res.status).toBe(404);
  });
});
