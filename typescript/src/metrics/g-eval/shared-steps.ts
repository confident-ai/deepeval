/**
 * Evaluation steps written from a metric's criteria. Its copies share them, so
 * that every test case is judged by the same steps, and they're paid for once.
 */
export class SharedSteps {
  private steps?: Promise<string[]>;

  get(write: () => Promise<string[]>): Promise<string[]> {
    this.steps ??= write().catch((error) => {
      // The next test case tries again.
      this.steps = undefined;
      throw error;
    });
    return this.steps;
  }
}
