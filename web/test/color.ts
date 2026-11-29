// The CIELAB color difference ΔE*ab (CIE 1976: the Euclidean distance in L*a*b*) of two 8-bit sRGB
// colors, for the parity tests that compare the app's pictures with the browser's.
//
// The conversion follows the W3C CSS Color Module Level 4, section "Sample code for Color
// Conversions" (https://www.w3.org/TR/css-color-4/#color-conversion-code): the sRGB transfer
// function of lin_sRGB, the linear-sRGB-to-XYZ matrix of lin_sRGB_to_XYZ, and the ε, κ and f of
// XYZ_to_Lab. The W3C sample first adapts XYZ from D65 to D50, because CSS Lab is relative to D50.
// Here both pictures are sRGB and only the difference of two colors matters, thus the reference
// white is sRGB's own white D65 for both colors, and no chromatic adaptation is applied. With this
// white, sRGB white has L* = 100 and a* = b* = 0.
//
// The rule of the parity tests: two pixels have the same color when their ΔE*ab is at most 2.3 and
// their alpha is equal. Alpha is not a color coordinate, and both sides write it deterministically
// (255 on both sides in every picture measured), thus it must be equal.
//
// The source of 2.3: Mokrzycki and Tatol, "Colour difference ΔE - A survey", Machine Graphics and
// Vision 20(4):383-411, 2011, Section 6.2, gives "ΔE*ab ≈ 2.3 JND" (a just noticeable difference),
// attributed there to Nickerson, and the range "2 < ΔE < 3.5 - unexperienced observer also notices
// the difference". The survey states the value and reports no measurement of its own. Mahy et al.
// 1994, which is often cited for 2.3, was not verified from its text.
//
// The measurement that admits 2.3 here (commit 197e66c0 printed the ΔE*ab of every interior pixel):
// over the interior pixels outside the bloom, the largest ΔE*ab between the app and the browser was
// 1.548 on SwiftShader and 0.751 on WebGPU, the same in two runs. Nearly every pixel that differs
// differs by one level per channel, and a difference of one level per channel never exceeds 1.932
// (a full scan of the 2^24 sRGB colors). Both maxima sit below 2.3.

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

/** L*, a* and b* of an 8-bit sRGB color, written into `out` (W3C XYZ_to_Lab, with the D65 white). */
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

/** ΔE*ab between two 8-bit sRGB colors; 0 exactly when they are the same color. */
export function deltaEab(r1: number, g1: number, b1: number, r2: number, g2: number, b2: number): number {
  if (r1 === r2 && g1 === g2 && b1 === b2) return 0;
  srgb8ToLab(r1, g1, b1, lab1);
  srgb8ToLab(r2, g2, b2, lab2);
  return Math.hypot(lab1[0] - lab2[0], lab1[1] - lab2[1], lab1[2] - lab2[2]);
}

/** The just noticeable difference of ΔE*ab (Mokrzycki and Tatol, Section 6.2); the source is in the header. */
export const DELTA_E_JND = 2.3;

/** ΔE*ab between the pixels at byte offsets `p` of `a` and `q` of `b`, two RGBA8 pictures. */
export function pixelDeltaE(a: Uint8Array, p: number, b: Uint8Array, q: number): number {
  return deltaEab(a[p], a[p + 1], a[p + 2], b[q], b[q + 1], b[q + 2]);
}

/** The one rule: the pixel at `p` of `a` and the pixel at `q` of `b` have the same color (ΔE*ab ≤ 2.3, equal alpha). */
export function sameColor(a: Uint8Array, p: number, b: Uint8Array, q: number): boolean {
  return a[p + 3] === b[q + 3] && pixelDeltaE(a, p, b, q) <= DELTA_E_JND;
}

/** The upper ends of the histogram's bins: 0, (0, 0.5], (0.5, 1], (1, 1.5], (1.5, 2.3], (2.3, 3.5], (3.5, 5], and over 5. */
const BINS = [0, 0.5, 1, 1.5, 2.3, 3.5, 5];

const round = (v: number) => Math.round(v * 1000) / 1000;

interface Worst { x: number; y: number; app: number[]; browser: number[]; deltaE: number }

/**
 * The interior pixels of a picture under the rule: the pixels over 2.3, those with another alpha, the largest ΔE*ab,
 * a histogram of ΔE*ab, the worst pixel and the first pixel with another alpha.
 */
export class ColorStats {
  pixels = 0;
  over = 0;
  alphaUnequal = 0;
  maxDeltaE = 0;
  bins = [0, 0, 0, 0, 0, 0, 0, 0];
  worst: Worst | null = null;
  firstAlpha: Worst | null = null;

  /** Adds the pixel at byte offset `o` of the two RGBA8 pictures, whose ΔE*ab is `e`. */
  add(app: Uint8Array, web: Uint8Array, o: number, x: number, y: number, e: number): void {
    this.pixels++;
    if (e > DELTA_E_JND) this.over++;
    let bin = 0;
    while (bin < BINS.length && e > BINS[bin]) bin++;
    this.bins[bin]++;
    const at = () => ({ x, y, app: [...app.subarray(o, o + 4)], browser: [...web.subarray(o, o + 4)], deltaE: round(e) });
    if (e > this.maxDeltaE) {
      this.maxDeltaE = e;
      this.worst = at();
    }
    if (app[o + 3] !== web[o + 3]) {
      this.alphaUnequal++;
      this.firstAlpha ??= at();
    }
  }

  /** The text of a failure: the counts over the rule, the largest ΔE*ab and the worst pixel with both colors. */
  describe(): string {
    const w = this.worst, a = this.firstAlpha;
    return `${this.over} of ${this.pixels} interior pixels over ΔE*ab ${DELTA_E_JND}, largest ΔE*ab ${round(this.maxDeltaE)}` +
      (w ? `, worst at (${w.x}, ${w.y}): app ${w.app}, browser ${w.browser}, ΔE*ab ${w.deltaE}` : '') +
      `; ${this.alphaUnequal} with another alpha` + (a ? `, first at (${a.x}, ${a.y}): app ${a.app}, browser ${a.browser}` : '');
  }

  summary(): object {
    return { pixels: this.pixels, over: this.over, alphaUnequal: this.alphaUnequal, maxDeltaE: round(this.maxDeltaE),
      bins: this.bins, worst: this.worst, firstAlpha: this.firstAlpha };
  }
}
