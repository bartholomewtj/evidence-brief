# Evidence Brief Gallery Worker

Cloudflare Worker + R2 bucket (`evidence-brief-gallery`) serving the curated gallery index and unlisted visitor briefing links at the edge — no Render cold start on reads.

## Routes

| Method & Path | Auth | Purpose |
|---|---|---|
| `GET /health` | Public | Health check (`{ ok: true, service: "evidence-brief-gallery" }`) |
| `GET /index.json` | Public (edge-cached) | Curated showcase index read by GitHub Pages |
| `GET /b/<id>` | Public | Serves one briefing HTML from R2 with strict CSP + `nosniff` |
| `POST /api/briefings` | `Bearer GALLERY_WRITE_TOKEN` | Stores a visitor-generated briefing as **unlisted** (never added to `/index.json`) |
| `POST /api/admin/seed` | `Bearer GALLERY_ADMIN_TOKEN` | Uploads a briefing with optional explicit `id`/`date` and optional curation |
| `POST /api/admin/promote` | `Bearer GALLERY_ADMIN_TOKEN` | Promotes an existing R2 briefing into `/index.json` (clears unlisted TTL) |
| `POST /api/admin/unpromote` | `Bearer GALLERY_ADMIN_TOKEN` | Removes a briefing from `/index.json` (optionally deletes object from R2) |
| `GET /api/admin/briefings/<id>` | `Bearer GALLERY_ADMIN_TOKEN` | Inspects R2 metadata and curation status |

## Local test & typecheck

```bash
cd cloudflare/gallery-worker
npm ci
npm run typecheck
npm test
```

## Deploy

```bash
cd cloudflare/gallery-worker
npx wrangler r2 bucket create evidence-brief-gallery
npx wrangler secret put GALLERY_WRITE_TOKEN
npx wrangler secret put GALLERY_ADMIN_TOKEN
npx wrangler deploy
```

Use `tools/gallery_admin.py` from the repo root to list, promote, unpromote, or seed curated briefings.
