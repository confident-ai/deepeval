import { validateSamplingRate } from "@/tracing/utils";

describe("validateSamplingRate", () => {
  it.each([0, 0.1, 0.5, 0.9, 1])("accepts %p", (rate) => {
    expect(() => validateSamplingRate(rate)).not.toThrow();
  });

  it.each([-1, -0.001, 1.001, 2, 100, NaN, Infinity, -Infinity])(
    "rejects %p",
    (rate) => {
      expect(() => validateSamplingRate(rate)).toThrow("Invalid sampling rate");
    },
  );
});
