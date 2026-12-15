import type { BriefingMetadata, Env, GalleryIndex, GalleryItem } from "./types";
import {
  GALLERY_MAX_BODY_BYTES,
  GALLERY_MAX_CURATED,
  cleanTitle,
  computeExpiresAt,
  generateBriefingId,
  isAllowedOrigin,
  isValidBriefingId,
  normalizeIsoDate,
  parseBearerToken,
  parseTtlDays,
  timingSafeTokenEqual,
  validateHtml,
} from "./validation";

const INDEX_KEY = "index.json";

export const BRIEFING_CSP = [
  "default-src 'none'",
  "style-src 'unsafe-inline'",
  "img-src data:",
  "font-src data:",
  "base-uri 'none'",
  "form-action 'none'",
  "frame-ancestors 'none'",
  "sandbox allow-popups allow-popups-to-escape-sandbox",
].join("; ");

function briefingKey(id: string): string {
  return `briefings/${id}.html`;
}

function getEdgeCache(): Cache | null {
  if (typeof caches !== "undefined" && "default" in caches) {
    return (caches as unknown as { default: Cache }).default;
  }
  return null;
}

function applyCorsHeaders(headers: Headers, request: Request, env: Env): void {
  const origin = request.headers.get("Origin");
  if (origin && isAllowedOrigin(origin, env.ALLOWED_ORIGINS)) {
    headers.set("Access-Control-Allow-Origin", origin);
    headers.set("Vary", "Origin");
  }
  headers.set("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  headers.set("Access-Control-Allow-Headers", "Content-Type, Authorization");
  headers.set("Access-Control-Max-Age", "86400");
}

function jsonResponse(
  data: unknown,
  status: number,
  request: Request,
  env: Env,
  extraHeaders?: Record<string, string>,
): Response {
  const headers = new Headers({
    "Content-Type": "application/json; charset=utf-8",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
    ...extraHeaders,
  });
  applyCorsHeaders(headers, request, env);
  return new Response(JSON.stringify(data), { status, headers });
}

function textResponse(
  body: string,
  status: number,
  request: Request,
  env: Env,
): Response {
  const headers = new Headers({
    "Content-Type": "text/plain; charset=utf-8",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
  });
  applyCorsHeaders(headers, request, env);
  return new Response(body, { status, headers });
}

async function readJsonBody(
  request: Request,
): Promise<{ ok: true; data: Record<string, unknown> } | { ok: false; status: number; error: string }> {
  const contentLengthHeader = request.headers.get("Content-Length");
  if (contentLengthHeader) {
    const declared = Number.parseInt(contentLengthHeader, 10);
    if (Number.isFinite(declared) && declared > GALLERY_MAX_BODY_BYTES) {
      return { ok: false, status: 413, error: "Request body too large." };
    }
  }
  const rawBytes = new Uint8Array(await request.arrayBuffer());
  if (rawBytes.byteLength > GALLERY_MAX_BODY_BYTES) {
    return { ok: false, status: 413, error: "Request body too large." };
  }
  const text = new TextDecoder().decode(rawBytes);
  try {
    const parsed: unknown = text ? JSON.parse(text) : {};
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return { ok: false, status: 400, error: "Invalid JSON payload." };
    }
    return { ok: true, data: parsed as Record<string, unknown> };
  } catch {
    return { ok: false, status: 400, error: "Invalid JSON payload." };
  }
}

async function readIndex(bucket: R2Bucket, origin: string): Promise<GalleryIndex> {
  const obj = await bucket.get(INDEX_KEY);
  if (!obj) {
    return {
      version: 1,
      updated_at: new Date().toISOString().replace(/\.\d{3}Z$/, "Z"),
      items: [],
    };
  }
  try {
    const parsed = (await obj.json()) as { updated_at?: unknown; items?: unknown };
    const rawItems = Array.isArray(parsed?.items) ? parsed.items : [];
    const items: GalleryItem[] = [];
    for (const raw of rawItems) {
      if (!raw || typeof raw !== "object") continue;
      const entry = raw as Record<string, unknown>;
      const id = typeof entry.id === "string" ? entry.id.trim() : "";
      if (!isValidBriefingId(id)) continue;
      items.push({
        id,
        title: cleanTitle(entry.title),
        date: normalizeIsoDate(entry.date),
        html_url: `${origin}/b/${id}`,
      });
    }
    return {
      version: 1,
      updated_at:
        typeof parsed?.updated_at === "string"
          ? parsed.updated_at
          : new Date().toISOString().replace(/\.\d{3}Z$/, "Z"),
      items,
    };
  } catch {
    return {
      version: 1,
      updated_at: new Date().toISOString().replace(/\.\d{3}Z$/, "Z"),
      items: [],
    };
  }
}

async function writeIndex(bucket: R2Bucket, items: GalleryItem[], origin: string): Promise<GalleryIndex> {
  const normalized: GalleryItem[] = items
    .filter((item) => isValidBriefingId(item.id))
    .slice(0, GALLERY_MAX_CURATED)
    .map((item) => ({
      id: item.id,
      title: cleanTitle(item.title),
      date: normalizeIsoDate(item.date),
      html_url: `${origin}/b/${item.id}`,
    }));
  const payload: GalleryIndex = {
    version: 1,
    updated_at: new Date().toISOString().replace(/\.\d{3}Z$/, "Z"),
    items: normalized,
  };
  await bucket.put(INDEX_KEY, JSON.stringify(payload, null, 2) + "\n", {
    httpMetadata: {
      contentType: "application/json; charset=utf-8",
    },
  });
  return payload;
}

function sortItemsNewestFirst(items: GalleryItem[]): GalleryItem[] {
  return [...items].sort((a, b) => Date.parse(b.date) - Date.parse(a.date));
}

async function purgeEdgePaths(origin: string, paths: string[]): Promise<void> {
  const edgeCache = getEdgeCache();
  if (!edgeCache) return;
  await Promise.all(
    paths.map((path) => edgeCache.delete(new Request(`${origin}${path}`, { method: "GET" }))),
  );
}

async function handleGetIndex(
  request: Request,
  env: Env,
  ctx: ExecutionContext | undefined,
  url: URL,
): Promise<Response> {
  const edgeCache = getEdgeCache();
  const cacheKey = new Request(`${url.origin}/index.json`, { method: "GET" });
  if (edgeCache) {
    const cached = await edgeCache.match(cacheKey);
    if (cached) {
      const headers = new Headers(cached.headers);
      applyCorsHeaders(headers, request, env);
      return new Response(cached.body, { status: cached.status, headers });
    }
  }

  const index = await readIndex(env.GALLERY_BUCKET, url.origin);
  const body = JSON.stringify(index);
  const baseHeaders = new Headers({
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "public, max-age=60, s-maxage=300, stale-while-revalidate=600",
    "X-Content-Type-Options": "nosniff",
  });

  if (edgeCache) {
    const toCache = new Response(body, { status: 200, headers: new Headers(baseHeaders) });
    if (ctx) {
      ctx.waitUntil(edgeCache.put(cacheKey, toCache));
    } else {
      await edgeCache.put(cacheKey, toCache);
    }
  }

  applyCorsHeaders(baseHeaders, request, env);
  return new Response(body, { status: 200, headers: baseHeaders });
}

async function handleGetBriefing(
  id: string,
  request: Request,
  env: Env,
  ctx: ExecutionContext | undefined,
  url: URL,
): Promise<Response> {
  if (!isValidBriefingId(id)) {
    return textResponse("Invalid briefing id.", 400, request, env);
  }

  const edgeCache = getEdgeCache();
  const cacheKey = new Request(`${url.origin}/b/${id}`, { method: "GET" });
  if (edgeCache) {
    const cached = await edgeCache.match(cacheKey);
    if (cached) {
      const headers = new Headers(cached.headers);
      applyCorsHeaders(headers, request, env);
      return new Response(cached.body, { status: cached.status, headers });
    }
  }

  const obj = await env.GALLERY_BUCKET.get(briefingKey(id));
  if (!obj) {
    return textResponse("Briefing not found.", 404, request, env);
  }

  const meta = (obj.customMetadata || {}) as Partial<BriefingMetadata>;
  const isCurated = meta.visibility === "curated";
  if (!isCurated && meta.expires_at) {
    const expiryMs = Date.parse(meta.expires_at);
    if (!Number.isNaN(expiryMs) && expiryMs < Date.now()) {
      return textResponse("Briefing expired.", 404, request, env);
    }
  }

  const html = await obj.text();
  const headers = new Headers({
    "Content-Type": "text/html; charset=utf-8",
    "Content-Security-Policy": BRIEFING_CSP,
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": isCurated
      ? "public, max-age=300, s-maxage=3600, stale-while-revalidate=86400"
      : "private, max-age=300",
  });
  if (!isCurated) {
    headers.set("X-Robots-Tag", "noindex, nofollow");
  }

  if (edgeCache && isCurated) {
    const toCache = new Response(html, { status: 200, headers: new Headers(headers) });
    if (ctx) {
      ctx.waitUntil(edgeCache.put(cacheKey, toCache));
    } else {
      await edgeCache.put(cacheKey, toCache);
    }
  }

  applyCorsHeaders(headers, request, env);
  return new Response(html, { status: 200, headers });
}

async function handleCreateBriefing(
  request: Request,
  env: Env,
  url: URL,
): Promise<Response> {
  const token = parseBearerToken(request);
  if (!(await timingSafeTokenEqual(token, env.GALLERY_WRITE_TOKEN))) {
    return jsonResponse({ error: "Unauthorized." }, 401, request, env);
  }

  const parsed = await readJsonBody(request);
  if (!parsed.ok) {
    return jsonResponse({ error: parsed.error }, parsed.status, request, env);
  }

  const html = parsed.data.html;
  const reason = validateHtml(html);
  if (reason) {
    return jsonResponse({ error: reason }, 400, request, env);
  }

  const id = generateBriefingId();
  const title = cleanTitle(parsed.data.title);
  const date = normalizeIsoDate(undefined);
  const ttlDays = parseTtlDays(env.UNLISTED_TTL_DAYS);
  const expiresAt = computeExpiresAt(ttlDays);

  await env.GALLERY_BUCKET.put(briefingKey(id), html as string, {
    httpMetadata: {
      contentType: "text/html; charset=utf-8",
    },
    customMetadata: {
      title,
      date,
      visibility: "unlisted",
      expires_at: expiresAt,
    },
  });

  // Visitor briefings are unlisted and never auto-added to index.json.
  const item: GalleryItem = {
    id,
    title,
    date,
    html_url: `${url.origin}/b/${id}`,
    unlisted: true,
    expires_at: expiresAt,
  };
  return jsonResponse({ ok: true, item }, 201, request, env);
}

async function requireAdmin(request: Request, env: Env): Promise<Response | null> {
  const token = parseBearerToken(request);
  if (!(await timingSafeTokenEqual(token, env.GALLERY_ADMIN_TOKEN))) {
    return jsonResponse({ error: "Unauthorized." }, 401, request, env);
  }
  return null;
}

async function handleAdminSeed(
  request: Request,
  env: Env,
  url: URL,
): Promise<Response> {
  const denied = await requireAdmin(request, env);
  if (denied) return denied;

  const parsed = await readJsonBody(request);
  if (!parsed.ok) {
    return jsonResponse({ error: parsed.error }, parsed.status, request, env);
  }

  const html = parsed.data.html;
  const reason = validateHtml(html);
  if (reason) {
    return jsonResponse({ error: reason }, 400, request, env);
  }

  const rawId = typeof parsed.data.id === "string" ? parsed.data.id.trim() : "";
  const id = rawId || generateBriefingId();
  if (!isValidBriefingId(id)) {
    return jsonResponse({ error: "Invalid briefing id." }, 400, request, env);
  }

  const title = cleanTitle(parsed.data.title);
  const date = normalizeIsoDate(parsed.data.date);
  const curated = parsed.data.curated !== false;
  const ttlDays = parseTtlDays(env.UNLISTED_TTL_DAYS);

  const customMetadata: Record<string, string> = {
    title,
    date,
    visibility: curated ? "curated" : "unlisted",
  };
  if (!curated) {
    customMetadata.expires_at = computeExpiresAt(ttlDays);
  }

  await env.GALLERY_BUCKET.put(briefingKey(id), html as string, {
    httpMetadata: {
      contentType: "text/html; charset=utf-8",
    },
    customMetadata,
  });

  const item: GalleryItem = {
    id,
    title,
    date,
    html_url: `${url.origin}/b/${id}`,
    ...(curated ? {} : { unlisted: true, expires_at: customMetadata.expires_at }),
  };

  let count = 0;
  if (curated) {
    const index = await readIndex(env.GALLERY_BUCKET, url.origin);
    const filtered = index.items.filter((existing) => existing.id !== id);
    const updated = await writeIndex(
      env.GALLERY_BUCKET,
      sortItemsNewestFirst([item, ...filtered]),
      url.origin,
    );
    count = updated.items.length;
    await purgeEdgePaths(url.origin, ["/index.json", `/b/${id}`]);
  } else {
    await purgeEdgePaths(url.origin, [`/b/${id}`]);
  }

  return jsonResponse({ ok: true, curated, item, ...(curated ? { count } : {}) }, 201, request, env);
}

async function handleAdminPromote(
  request: Request,
  env: Env,
  url: URL,
): Promise<Response> {
  const denied = await requireAdmin(request, env);
  if (denied) return denied;

  const parsed = await readJsonBody(request);
  if (!parsed.ok) {
    return jsonResponse({ error: parsed.error }, parsed.status, request, env);
  }

  const id = typeof parsed.data.id === "string" ? parsed.data.id.trim() : "";
  if (!isValidBriefingId(id)) {
    return jsonResponse({ error: "Invalid briefing id." }, 400, request, env);
  }

  const existing = await env.GALLERY_BUCKET.get(briefingKey(id));
  if (!existing) {
    return jsonResponse({ error: "Briefing not found." }, 404, request, env);
  }

  const prevMeta = (existing.customMetadata || {}) as Partial<BriefingMetadata>;
  const title = cleanTitle(parsed.data.title ?? prevMeta.title);
  const date = normalizeIsoDate(parsed.data.date ?? prevMeta.date);
  const html = await existing.text();

  // Rewrite object metadata to curated and clear unlisted expires_at.
  await env.GALLERY_BUCKET.put(briefingKey(id), html, {
    httpMetadata: {
      contentType: "text/html; charset=utf-8",
    },
    customMetadata: {
      title,
      date,
      visibility: "curated",
    },
  });

  const item: GalleryItem = {
    id,
    title,
    date,
    html_url: `${url.origin}/b/${id}`,
  };

  const index = await readIndex(env.GALLERY_BUCKET, url.origin);
  const withoutCurrent = index.items.filter((entry) => entry.id !== id);
  const updated = await writeIndex(
    env.GALLERY_BUCKET,
    sortItemsNewestFirst([item, ...withoutCurrent]),
    url.origin,
  );
  await purgeEdgePaths(url.origin, ["/index.json", `/b/${id}`]);

  return jsonResponse({ ok: true, item, count: updated.items.length }, 200, request, env);
}

async function handleAdminUnpromote(
  request: Request,
  env: Env,
  url: URL,
): Promise<Response> {
  const denied = await requireAdmin(request, env);
  if (denied) return denied;

  const parsed = await readJsonBody(request);
  if (!parsed.ok) {
    return jsonResponse({ error: parsed.error }, parsed.status, request, env);
  }

  const id = typeof parsed.data.id === "string" ? parsed.data.id.trim() : "";
  if (!isValidBriefingId(id)) {
    return jsonResponse({ error: "Invalid briefing id." }, 400, request, env);
  }

  const deleteObject = Boolean(parsed.data.delete_object);
  const index = await readIndex(env.GALLERY_BUCKET, url.origin);
  const remaining = index.items.filter((entry) => entry.id !== id);
  const removed = remaining.length !== index.items.length;
  const updated = await writeIndex(env.GALLERY_BUCKET, remaining, url.origin);

  let deletedObject = false;
  if (deleteObject) {
    await env.GALLERY_BUCKET.delete(briefingKey(id));
    deletedObject = true;
  } else {
    const existing = await env.GALLERY_BUCKET.get(briefingKey(id));
    if (existing) {
      const prevMeta = (existing.customMetadata || {}) as Partial<BriefingMetadata>;
      const ttlDays = parseTtlDays(env.UNLISTED_TTL_DAYS);
      await env.GALLERY_BUCKET.put(briefingKey(id), await existing.text(), {
        httpMetadata: {
          contentType: "text/html; charset=utf-8",
        },
        customMetadata: {
          title: cleanTitle(prevMeta.title),
          date: normalizeIsoDate(prevMeta.date),
          visibility: "unlisted",
          expires_at: computeExpiresAt(ttlDays),
        },
      });
    }
  }

  await purgeEdgePaths(url.origin, ["/index.json", `/b/${id}`]);

  return jsonResponse(
    { ok: true, id, removed, deleted_object: deletedObject, count: updated.items.length },
    200,
    request,
    env,
  );
}

async function handleAdminInspect(
  id: string,
  request: Request,
  env: Env,
  url: URL,
): Promise<Response> {
  const denied = await requireAdmin(request, env);
  if (denied) return denied;

  if (!isValidBriefingId(id)) {
    return jsonResponse({ error: "Invalid briefing id." }, 400, request, env);
  }

  const head = await env.GALLERY_BUCKET.head(briefingKey(id));
  if (!head) {
    return jsonResponse({ error: "Briefing not found." }, 404, request, env);
  }

  const index = await readIndex(env.GALLERY_BUCKET, url.origin);
  const inIndex = index.items.some((entry) => entry.id === id);

  return jsonResponse(
    {
      ok: true,
      id,
      size: head.size,
      in_index: inIndex,
      metadata: head.customMetadata || {},
      html_url: `${url.origin}/b/${id}`,
    },
    200,
    request,
    env,
  );
}

export async function handleRequest(
  request: Request,
  env: Env,
  ctx?: ExecutionContext,
): Promise<Response> {
  const url = new URL(request.url);
  const path = url.pathname;

  if (request.method === "OPTIONS") {
    const headers = new Headers();
    applyCorsHeaders(headers, request, env);
    return new Response(null, { status: 204, headers });
  }

  if (request.method === "GET" && (path === "/health" || path === "/health/")) {
    return jsonResponse({ ok: true, service: "evidence-brief-gallery" }, 200, request, env);
  }

  if (request.method === "GET" && path === "/index.json") {
    return handleGetIndex(request, env, ctx, url);
  }

  if (request.method === "GET" && path.startsWith("/b/")) {
    const id = path.slice("/b/".length).replace(/\/+$/, "");
    return handleGetBriefing(id, request, env, ctx, url);
  }

  if (request.method === "POST" && (path === "/api/briefings" || path === "/api/briefings/")) {
    return handleCreateBriefing(request, env, url);
  }

  if (request.method === "POST" && (path === "/api/admin/seed" || path === "/api/admin/seed/")) {
    return handleAdminSeed(request, env, url);
  }

  if (request.method === "POST" && (path === "/api/admin/promote" || path === "/api/admin/promote/")) {
    return handleAdminPromote(request, env, url);
  }

  if (request.method === "POST" && (path === "/api/admin/unpromote" || path === "/api/admin/unpromote/")) {
    return handleAdminUnpromote(request, env, url);
  }

  if (request.method === "GET" && path.startsWith("/api/admin/briefings/")) {
    const id = path.slice("/api/admin/briefings/".length).replace(/\/+$/, "");
    return handleAdminInspect(id, request, env, url);
  }

  return jsonResponse({ error: "Not found." }, 404, request, env);
}

export default {
  fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    return handleRequest(request, env, ctx);
  },
};
