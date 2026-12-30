// The 8-bit audio that phone lines carry (G.711 μ-law).

const BIAS = 132;
const CLIP = 32635;

export function encodeMulaw(samples: Int16Array): Buffer {
  return Buffer.from(
    Uint8Array.from(samples, (sample) => {
      const sign = sample < 0 ? 128 : 0;
      const value = Math.min(Math.abs(sample), CLIP) + BIAS;
      // The position of the highest bit set, counted from the eighth.
      const exponent = 24 - Math.clz32(value);
      const mantissa = (value >> (exponent + 3)) & 15;
      return ~(sign | (exponent << 4) | mantissa);
    }),
  );
}

export function decodeMulaw(bytes: Uint8Array): Int16Array {
  return Int16Array.from(bytes, (byte) => {
    const bits = ~byte;
    const value = (((bits & 15) << 3) + BIAS) << ((bits & 112) >> 4);
    return bits & 128 ? BIAS - value : value - BIAS;
  });
}
