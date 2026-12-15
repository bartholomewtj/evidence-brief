export const GALLERY_MAX_HTML_BYTES = 400 * 1024;
export const GALLERY_MAX_BODY_BYTES = 512 * 1024;
export const GALLERY_MAX_TITLE = 300;
export const GALLERY_MAX_CURATED = 50;
export const DEFAULT_UNLISTED_TTL_DAYS = 90;

const BRIEFING_ID_RE = /^[a-zA-Z0-9_-]{8,64}$/;
const INLINE_EVENT_HANDLER_RE =
  /<[^>]+\s+on(?:abort|afterprint|animation\w*|auxclick|before\w*|blur|cancel|canplay\w*|change|click|close|contextmenu|copy|cuechange|cut|dblclick|drag\w*|durationchange|emptied|ended|error|focus\w*|formdata|gotpointercapture|hashchange|input|invalid|key\w*|load\w*|lostpointercapture|message\w*|mouse\w*|offline|online|page\w*|paste|pause|play\w*|pointer\w*|popstate|progress|ratechange|reset|resize|scroll\w*|search|securitypolicyviolation|seek\w*|select\w*|slotchange|stalled|storage|submit|suspend|timeupdate|toggle|touch\w*|transition\w*|unload|volumechange|waiting|wheel)\s*=/i;
const DISALLOWED_HTML_RE = /<\s*(?:script|iframe|object|embed)\b|javascript:/i;

export function isValidBriefingId(id: string): boolean {
  return BRIEFING_ID_RE.test(id);
}

export function cleanTitle(raw: unknown): string {
  const text = typeof raw === "string" ? raw : "";
  const collapsed = text.replace(/\s+/g, " ").trim();
  return collapsed.slice(0, GALLERY_MAX_TITLE) || "Untitled briefing";
}

export function normalizeIsoDate(raw: unknown): string {
  if (typeof raw === "string" && raw.trim()) {
    const parsed = Date.parse(raw.trim());
    if (!Number.isNaN(parsed)) {
      return new Date(parsed).toISOString().replace(/\.\d{3}Z$/, "Z");
    }
  }
  return new Date().toISOString().replace(/\.\d{3}Z$/, "Z");
}

export function validateHtml(html: unknown): string | null {
  if (typeof html !== "string" || !html.trim()) {
    return "Generate a briefing first.";
  }
  const byteLength = new TextEncoder().encode(html).byteLength;
  if (byteLength > GALLERY_MAX_HTML_BYTES) {
    return "This briefing is too large to share to the gallery.";
  }
  if (DISALLOWED_HTML_RE.test(html) || INLINE_EVENT_HANDLER_RE.test(html)) {
    return "This page cannot be shared to the gallery.";
  }
  if (!html.toLowerCase().includes("<h1")) {
    return "This page cannot be shared to the gallery.";
  }
  return null;
}

export function generateBriefingId(): string {
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

export function parseBearerToken(request: Request): string | null {
  const header = request.headers.get("Authorization");
  if (!header) return null;
  const match = /^Bearer\s+(.+)$/i.exec(header.trim());
  return match && match[1] ? match[1].trim() : null;
}

export async function timingSafeTokenEqual(
  provided: string | null,
  expected: string | undefined,
): Promise<boolean> {
  if (!provided || !expected) return false;
  const encoder = new TextEncoder();
  const [aHash, bHash] = await Promise.all([
    crypto.subtle.digest("SHA-256", encoder.encode(provided)),
    crypto.subtle.digest("SHA-256", encoder.encode(expected)),
  ]);
  const a = new Uint8Array(aHash);
  const b = new Uint8Array(bHash);
  let diff = 0;
  for (let i = 0; i < a.length; i++) {
    diff |= (a[i] ?? 0) ^ (b[i] ?? 0);
  }
  return diff === 0;
}

export function parseTtlDays(raw: string | undefined): number {
  const parsed = Number.parseInt((raw || "").trim(), 10);
  if (!Number.isFinite(parsed) || parsed <= 0) {
    return DEFAULT_UNLISTED_TTL_DAYS;
  }
  return Math.min(parsed, 3650);
}

export function computeExpiresAt(ttlDays: number, nowMs = Date.now()): string {
  return new Date(nowMs + ttlDays * 24 * 60 * 60 * 1000)
    .toISOString()
    .replace(/\.\d{3}Z$/, "Z");
}

export function isAllowedOrigin(origin: string | null, configured: string | undefined): boolean {
  if (!origin) return false;
  const trimmed = origin.trim();
  const allowed = (configured || "https://bartholomewtj.github.io")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  if (allowed.includes(trimmed)) return true;
  // Allow localhost / 127.0.0.1 for local `articlegen web` development.
  return /^https?:\/\/(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?$/i.test(trimmed);
}
