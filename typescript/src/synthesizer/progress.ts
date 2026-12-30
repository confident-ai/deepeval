import * as cliProgress from "cli-progress";

const PREFIX = "\x1b[2m[Confident AI Synthesizer Log]\x1b[0m";
const COLORS = { SUCCESS: "\x1b[32m", WARNING: "\x1b[33m" };

export interface ProgressStep {
  advance(by?: number): void;
}

/** The progress bars of one generation, and what to say once they're done. */
export class SynthesizerProgress {
  // Without a terminal, the library would still print each bar at the end.
  private readonly bars = process.stderr.isTTY
    ? new cliProgress.MultiBar(
        {
          clearOnComplete: true,
          hideCursor: true,
          format: "{label} {bar} | {percentage}% | {duration_formatted}",
        },
        cliProgress.Presets.shades_classic,
      )
    : undefined;
  private readonly messages: string[] = [];

  start(label: string, total: number): ProgressStep {
    const bar = this.bars?.create(total, 0, { label });
    return { advance: (by = 1) => bar?.increment(by) };
  }

  log(status: keyof typeof COLORS, message: string, description: string): void {
    this.say(
      `${PREFIX} ${status}: ${COLORS[status]}${message}\x1b[0m: ${description}`,
    );
  }

  /** Printed at the end, so that it doesn't break up the bars. */
  say(message: string): void {
    this.messages.push(message);
  }

  stop(): void {
    this.bars?.stop();
    for (const message of this.messages.splice(0)) console.log(message);
  }
}
