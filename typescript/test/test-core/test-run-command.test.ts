import { buildProgram } from "@/cli";
import { normalizeTestRunArgs } from "@/cli/commands/test";
import { runTest } from "@/cli/test-run";
import { onTestRunEnd } from "@/index";
import { runTestRunEndHooks } from "@/evaluate/test-run";

jest.mock("@/cli/test-run", () => ({ runTest: jest.fn(async () => 0) }));

const parse = async (...args: string[]) => {
  await buildProgram().parseAsync(
    normalizeTestRunArgs(["node", "deepeval", "test", "run", ...args]),
  );
  return (runTest as jest.Mock).mock.calls.at(-1)[0];
};

beforeEach(() => {
  jest.spyOn(process, "exit").mockImplementation((() => {}) as never);
});
afterEach(() => jest.restoreAllMocks());

test("the short flags match Python's", async () => {
  expect(
    await parse(
      "a.test.ts",
      "-i",
      "-c",
      "-x",
      "-n",
      "2",
      "-r",
      "3",
      "-id",
      "nightly",
    ),
  ).toMatchObject({
    paths: ["a.test.ts"],
    ignoreErrors: true,
    useCache: true,
    exitOnFirstFailure: true,
    numProcesses: 2,
    repeat: 3,
    identifier: "nightly",
  });
});

test("the old `-i <name>` says what changed", () => {
  expect(() =>
    normalizeTestRunArgs(["node", "deepeval", "test", "run", "a", "-i", "x"]),
  ).toThrow('-id "x"');
  // An existing path, after a flag that takes no value.
  const args = ["node", "deepeval", "test", "run", "-i", "package.json"];
  expect(normalizeTestRunArgs(args)).toEqual(args);
});

test("other commands' arguments aren't touched", () => {
  const args = ["node", "deepeval", "inspect", "-id", "x"];
  expect(normalizeTestRunArgs(args)).toBe(args);
});

test("onTestRunEnd hooks run once each, in order", async () => {
  const calls: number[] = [];
  onTestRunEnd(async () => void calls.push(1));
  onTestRunEnd(() => calls.push(2));
  await runTestRunEndHooks();
  await runTestRunEndHooks();
  expect(calls).toEqual([1, 2]);
});
