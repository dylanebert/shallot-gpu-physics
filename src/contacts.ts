export const CONTACT_FLOATS = 116;
export const SHAPE_FLOATS = 12;
export const SHAPE_KIND = { capsule: 0, sphere: 1, box: 2, hull: 3 } as const;
export const HULL_WORDS = 679;
// For kind hull: info.z is the hull row index, a.xyz/b.xyz are zero,
// a.w bounds the vertices by a sphere about the body origin, and b.w is the fat margin.
