export type SitePageId = 'overview' | 'docs' | 'primitives' | 'labs' | 'compare';

export interface SiteRoute {
  page: SitePageId;
  docSlug?: string;
  labId?: string;
}

export function parseHashRoute(hash: string): SiteRoute {
  const cleaned = hash.replace(/^#\/?/, '').trim();
  if (!cleaned || cleaned === 'overview') {
    return { page: 'overview' };
  }
  const [first, second] = cleaned.split('/');
  if (first === 'docs') {
    return { page: 'docs', docSlug: second || 'introduction' };
  }
  if (first === 'primitives') {
    return { page: 'primitives', docSlug: second };
  }
  if (first === 'labs') {
    return { page: 'labs', labId: second || 'renderer' };
  }
  if (first === 'compare') {
    return { page: 'compare' };
  }
  return { page: 'overview' };
}

export function buildHashHref(page: SitePageId, subSlug?: string): string {
  if (page === 'overview') {
    return '#/';
  }
  if (subSlug) {
    return `#/${page}/${subSlug}`;
  }
  return `#/${page}`;
}
