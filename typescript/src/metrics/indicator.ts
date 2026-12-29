const PURPLE = "\x1b[38;2;106;0;255m";
const DIM = "\x1b[38;2;70;70;82m";
const RESET = "\x1b[0m";

// An indeterminate "pulse" progress bar (a bright window sliding across a dim
// track, wrapping), mirroring rich's animated BarColumn in Python's per-metric
// indicator. Re-rendered each animation frame.
function animatedBar(frame: number, width = 24, window = 6): string {
  const pos = frame % width;
  let bar = "";
  for (let i = 0; i < width; i++) {
    const lit = (i - pos + width) % width < window;
    bar += lit ? `${PURPLE}━` : `${DIM}━`;
  }
  return bar + RESET;
}

/** Show `text` beside a moving bar, until what it returns is called. */
export async function startIndicator(text: string): Promise<() => void> {
  const ora = (await import("ora")).default;
  const spinner = ora({
    text: `${animatedBar(0)} ${text}`,
    color: "magenta",
    stream: process.stderr,
  }).start();
  let frame = 0;
  const timer = setInterval(() => {
    frame += 1;
    spinner.text = `${animatedBar(frame)} ${text}`;
  }, 90);
  return () => {
    clearInterval(timer);
    spinner.stop();
  };
}
