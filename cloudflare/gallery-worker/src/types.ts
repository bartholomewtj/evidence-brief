export interface Env {
  GALLERY_BUCKET: R2Bucket;
  GALLERY_WRITE_TOKEN?: string;
  GALLERY_ADMIN_TOKEN?: string;
  ALLOWED_ORIGINS?: string;
  UNLISTED_TTL_DAYS?: string;
}

export interface GalleryItem {
  id: string;
  title: string;
  date: string;
  html_url: string;
  unlisted?: boolean;
  expires_at?: string;
}

export interface GalleryIndex {
  version: 1;
  updated_at: string;
  items: GalleryItem[];
}

export interface BriefingMetadata {
  title: string;
  date: string;
  visibility: "curated" | "unlisted";
  expires_at?: string;
}
