// The CIELAB colour difference ΔE*ab (CIE 1976: the Euclidean distance in L*a*b*) of two 8-bit sRGB
// colours, for the parity tests that compare the app's pictures with the browser's.
//
// The conversion follows the W3C CSS Color Module Level 4, section "Sample code for Color
// Conversions" (https://www.w3.org/TR/css-color-4/#color-conversion-code): the sRGB transfer
// function of lin_sRGB, the linear-sRGB-to-XYZ matrix of lin_sRGB_to_XYZ, and the ε, κ and f of
// XYZ_to_Lab. The W3C sample first adapts XYZ from D65 to D50, because CSS Lab is relative to D50.
// Here both pictures are sRGB and only the difference of two colours matters, thus the reference
// white is sRGB's own white D65 for both colours, and no chromatic adaptation is applied. With this
// white, sRGB white has L* = 100 and a* = b* = 0.
//
// The threshold 2.3 is the just noticeable difference of ΔE*ab that Mokrzycki and Tatol, "Colour
// difference ΔE - A survey", Machine Graphics and Vision 20(4):383-411, 2011, Section 6.2, attribute
// to Nickerson.

/** The reference white: D65 as the W3C sample gives it, (x, y) = (0.3127, 0.3290) with Y = 1. */
const WHITE = [0.3127 / 0.3290, 1, (1 - 0.3127 - 0.3290) / 0.3290] as const;
/** Linear sRGB to XYZ (W3C lin_sRGB_to_XYZ). */
const M = [
  [506752 / 1228815, 87881 / 245763, 12673 / 70218],
  [87098 / 409605, 175762 / 245763, 12673 / 175545],
  [7918 / 409605, 87881 / 737289, 1001167 / 1053270],
];
const EPSILON = 216 / 24389;
const KAPPA = 24389 / 27;

/** The sRGB decoding of each 8-bit level (W3C lin_sRGB). */
const LINEAR = Float64Array.from({ length: 256 }, (_, i) => {
  const c = i / 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
});

const f = (t: number) => (t > EPSILON ? Math.cbrt(t) : (KAPPA * t + 16) / 116);

/** L*, a* and b* of an 8-bit sRGB colour, written into `out` (W3C XYZ_to_Lab, with the D65 white). */
export function srgb8ToLab(r: number, g: number, b: number, out: Float64Array = new Float64Array(3)): Float64Array {
  const lr = LINEAR[r], lg = LINEAR[g], lb = LINEAR[b];
  const fx = f((M[0][0] * lr + M[0][1] * lg + M[0][2] * lb) / WHITE[0]);
  const fy = f((M[1][0] * lr + M[1][1] * lg + M[1][2] * lb) / WHITE[1]);
  const fz = f((M[2][0] * lr + M[2][1] * lg + M[2][2] * lb) / WHITE[2]);
  out[0] = 116 * fy - 16;
  out[1] = 500 * (fx - fy);
  out[2] = 200 * (fy - fz);
  return out;
}

const lab1 = new Float64Array(3), lab2 = new Float64Array(3);

/** ΔE*ab between two 8-bit sRGB colours; 0 exactly when they are the same colour. */
export function deltaEab(r1: number, g1: number, b1: number, r2: number, g2: number, b2: number): number {
  if (r1 === r2 && g1 === g2 && b1 === b2) return 0;
  srgb8ToLab(r1, g1, b1, lab1);
  srgb8ToLab(r2, g2, b2, lab2);
  return Math.hypot(lab1[0] - lab2[0], lab1[1] - lab2[1], lab1[2] - lab2[2]);
}

/** The just noticeable difference of ΔE*ab (Mokrzycki and Tatol, Section 6.2). */
export const DELTA_E_JND = 2.3;
/** The upper ends of the histogram's bins: 0, (0, 0.5], (0.5, 1], (1, 1.5], (1.5, 2.3], (2.3, 3.5], (3.5, 5], and over 5. */
const BINS = [0, 0.5, 1, 1.5, 2.3, 3.5, 5];

/**
 * The ΔE*ab of a set of interior pixels, measured beside a comparer's level rule and not gated: the largest ΔE,
 * the pixels over 2.3, a histogram, the largest ΔE among the pixels within the comparer's level limit (what the
 * level rule admits), the pixels on which the two rules disagree, the largest alpha difference (alpha is not a
 * colour coordinate), and the worst pixel.
 */
export class DeltaEStats {
  limit: number;
  pixels = 0;
  over = 0;
  maxDeltaE = 0;
  maxLevels = 0;
  admitted = 0;
  /** Pixels within the level limit and over 2.3, and pixels over the level limit and within 2.3. */
  admittedOver = 0;
  rejectedUnder = 0;
  maxAlpha = 0;
  alphaNot255 = 0;
  bins = [0, 0, 0, 0, 0, 0, 0, 0];
  worst: { x: number; y: number; app: number[]; web: number[]; levels: number; deltaE: number } | null = null;

  /** `limit` is the comparer's level limit for these pixels (2, or 3 in the bloom). */
  constructor(limit: number) {
    this.limit = limit;
  }

  /** Adds the pixel at byte offset `o` of two RGBA pictures; `levels` is its difference as the comparer measures it. */
  add(app: Uint8Array, web: Uint8Array, o: number, x: number, y: number, levels: number): void {
    const e = deltaEab(app[o], app[o + 1], app[o + 2], web[o], web[o + 1], web[o + 2]);
    this.pixels++;
    this.maxLevels = Math.max(this.maxLevels, levels);
    this.maxAlpha = Math.max(this.maxAlpha, Math.abs(app[o + 3] - web[o + 3]));
    if (app[o + 3] !== 255 || web[o + 3] !== 255) this.alphaNot255++;
    if (e > DELTA_E_JND) this.over++;
    if (levels <= this.limit) this.admitted = Math.max(this.admitted, e);
    if (levels <= this.limit && e > DELTA_E_JND) this.admittedOver++;
    if (levels > this.limit && e <= DELTA_E_JND) this.rejectedUnder++;
    let bin = 0;
    while (bin < BINS.length && e > BINS[bin]) bin++;
    this.bins[bin]++;
    if (e > this.maxDeltaE) {
      this.maxDeltaE = e;
      this.worst = { x, y, app: [...app.subarray(o, o + 4)], web: [...web.subarray(o, o + 4)], levels, deltaE: e };
    }
  }

  summary(): object {
    const round = (v: number) => Math.round(v * 1000) / 1000;
    return {
      pixels: this.pixels, maxLevels: this.maxLevels, maxDeltaE: round(this.maxDeltaE), over: this.over, bins: this.bins,
      admitted: round(this.admitted), limit: this.limit, admittedOver: this.admittedOver, rejectedUnder: this.rejectedUnder,
      maxAlpha: this.maxAlpha, alphaNot255: this.alphaNot255,
      worst: this.worst && { ...this.worst, deltaE: round(this.worst.deltaE) },
    };
  }
}

/** The log line of one compared picture: `deltaE <project> <picture> {"interior": ..., "bloom": ..., ...extra}`. */
export function deltaELine(project: string, picture: string, groups: Record<string, DeltaEStats>, extra: object = {}): string {
  const json = { ...Object.fromEntries(Object.entries(groups).map(([k, s]) => [k, s.summary()])), ...extra };
  return `deltaE ${project} ${picture} ${JSON.stringify(json)}`;
}
