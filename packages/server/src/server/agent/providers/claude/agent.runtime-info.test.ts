import type { Query, SDKMessage } from "@anthropic-ai/claude-agent-sdk";
import pino from "pino";
import { describe, expect, test, vi } from "vitest";

import { ClaudeAgentClient } from "./agent.js";

describe("Claude runtime info before a turn", () => {
  const client = new ClaudeAgentClient({ logger: pino({ level: "silent" }) });

  test("reports the explicitly configured model before the first turn", async () => {
    const session = await client.createSession({
      provider: "claude",
      cwd: process.cwd(),
      model: "claude-haiku-5-5",
    });
    try {
      expect(await session.getRuntimeInfo()).toMatchObject({ model: "claude-haiku-5-5" });
    } finally {
      await session.close();
    }
  });

  test("reports the persisted configured model after rebuilding an idle session", async () => {
    const session = await client.resumeSession({
      provider: "claude",
      sessionId: "runtime-model-before-turn",
      metadata: { cwd: process.cwd(), model: "claude-haiku-5-5" },
    });
    try {
      expect(await session.getRuntimeInfo()).toMatchObject({
        sessionId: "runtime-model-before-turn",
        model: "claude-haiku-5-5",
      });
      expect((await session.getRuntimeInfo()).model).toBe("claude-haiku-5-5");
      expect((await session.getRuntimeInfo()).extra?.runtimeModel).toBeUndefined();
    } finally {
      await session.close();
    }
  });

  test("leaves the model unknown when Claude will choose its default", async () => {
    const session = await client.createSession({ provider: "claude", cwd: process.cwd() });
    try {
      expect((await session.getRuntimeInfo()).model).toBeNull();
    } finally {
      await session.close();
    }
  });

  const INDEPENDENT_VERSION = "2.1.284";
  const LEGACY_VERSION = "2.1.283";

  async function createThinkingSession(input: {
    version: string;
    thinkingOptionId?: string;
    providerOptions?: Record<string, unknown>;
  }) {
    const versioned = new ClaudeAgentClient({
      logger: pino({ level: "silent" }),
      resolveBinary: async () => "/test/claude",
      resolveVersion: async () => input.version,
    });
    return versioned.createSession({
      provider: "claude",
      cwd: process.cwd(),
      model: "claude-opus-4-8",
      ...(input.thinkingOptionId ? { thinkingOptionId: input.thinkingOptionId } : {}),
      ...(input.providerOptions ? { providerOptions: input.providerOptions } : {}),
    });
  }

  test.each([
    { version: INDEPENDENT_VERSION, thinkingOptionId: undefined, expected: undefined },
    { version: INDEPENDENT_VERSION, thinkingOptionId: "default", expected: undefined },
    { version: INDEPENDENT_VERSION, thinkingOptionId: "off", expected: "off" },
    { version: INDEPENDENT_VERSION, thinkingOptionId: "low", expected: "low" },
    { version: INDEPENDENT_VERSION, thinkingOptionId: "medium", expected: "medium" },
    { version: INDEPENDENT_VERSION, thinkingOptionId: "high", expected: "high" },
    { version: INDEPENDENT_VERSION, thinkingOptionId: "xhigh", expected: "xhigh" },
    { version: INDEPENDENT_VERSION, thinkingOptionId: "max", expected: "max" },
    { version: INDEPENDENT_VERSION, thinkingOptionId: "ultracode", expected: "xhigh" },
    { version: LEGACY_VERSION, thinkingOptionId: "xhigh", expected: "xhigh" },
    { version: LEGACY_VERSION, thinkingOptionId: "ultracode", expected: "ultracode" },
    {
      version: LEGACY_VERSION,
      thinkingOptionId: "xhigh",
      providerOptions: { ultracode: true },
      expected: "ultracode",
    },
  ])(
    "runtime thinking option is $expected for $thinkingOptionId on Claude Code $version",
    async ({ version, thinkingOptionId, providerOptions, expected }) => {
      const session = await createThinkingSession({ version, thinkingOptionId, providerOptions });
      try {
        expect((await session.getRuntimeInfo()).thinkingOptionId).toBe(expected);
      } finally {
        await session.close();
      }
    },
  );

  interface ScriptedInit {
    sessionId: string;
    model?: string;
    permissionMode?: string;
  }

  // Each prompt the session sends makes the stub emit the next scripted SDK init, then a result.
  function createScriptedClient(
    inits: ScriptedInit[],
    options?: {
      gate?: Promise<void>;
      // Messages the second and later prompts emit, after the gate opens, instead of an init.
      laterPrompt?: { gate: Promise<void>; messages: SDKMessage[] };
    },
  ) {
    let nextInit = 0;
    return new ClaudeAgentClient({
      logger: pino({ level: "silent" }),
      resolveBinary: async () => "/test/claude",
      resolveVersion: async () => INDEPENDENT_VERSION,
      queryFactory: (input) => {
        async function* events() {
          if (typeof input.prompt === "string") throw new Error("Expected streaming input");
          for await (const _prompt of input.prompt) {
            if (options?.laterPrompt && nextInit > 0) {
              await options.laterPrompt.gate;
              for (const message of options.laterPrompt.messages) yield message;
              await new Promise<never>(() => {});
            }
            // With a gate, the turn emits the first init, waits for the test, emits the rest
            // and never finishes, so the test can read runtime info while the turn runs.
            const turnInits = options?.gate ? inits : [inits[Math.min(nextInit, inits.length - 1)]];
            nextInit += 1;
            for (const [index, init] of turnInits.entries()) {
              if (options?.gate && index === 1) await options.gate;
              yield {
                type: "system",
                subtype: "init",
                session_id: init.sessionId,
                ...(init.model ? { model: init.model } : {}),
                permissionMode: init.permissionMode ?? "default",
              } as SDKMessage;
            }
            if (options?.gate) await new Promise<never>(() => {});
            yield { type: "assistant", message: { content: "DONE" } } as SDKMessage;
            yield {
              type: "result",
              subtype: "success",
              usage: { input_tokens: 1, cache_read_input_tokens: 0, output_tokens: 1 },
              total_cost_usd: 0,
            } as SDKMessage;
          }
        }
        const output = events();
        return {
          next: () => output.next(),
          return: () => output.return(undefined),
          [Symbol.asyncIterator]() {
            return this;
          },
          setPermissionMode: async () => {},
          setModel: async () => {},
          applyFlagSettings: async () => {},
          interrupt: async () => {},
          close: () => {},
        } as unknown as Query;
      },
    });
  }

  test("reports each session id the SDK assigns, from unknown to id1 to id2", async () => {
    const scripted = createScriptedClient([
      { sessionId: "id1", model: "claude-opus-5-5" },
      { sessionId: "id2", model: "claude-opus-5-5" },
    ]);
    const session = await scripted.createSession({
      provider: "claude",
      cwd: process.cwd(),
      model: "claude-opus-5-5",
    });
    try {
      expect((await session.getRuntimeInfo()).sessionId).toBeNull();
      await session.run("first");
      expect((await session.getRuntimeInfo()).sessionId).toBe("id1");
      await session.run("second");
      expect((await session.getRuntimeInfo()).sessionId).toBe("id2");
    } finally {
      await session.close();
    }
  });

  test("reports the configured model after a query restart until the next init", async () => {
    const scripted = createScriptedClient([{ sessionId: "id1", model: "claude-sonnet-4-6" }]);
    const session = await scripted.createSession({
      provider: "claude",
      cwd: process.cwd(),
      model: "claude-opus-5-5",
    });
    try {
      await session.run("first");
      expect((await session.getRuntimeInfo()).model).toBe("claude-sonnet-4-6");
      await session.setThinkingOption?.("high");
      await session.setMode("plan");
      await session.applyOptions?.({ ultracode: false });
      expect((await session.getRuntimeInfo()).model).toBe("claude-opus-5-5");
    } finally {
      await session.close();
    }
  });

  test("reports the mode after setMode on a resumed session with a known id", async () => {
    const scripted = createScriptedClient([{ sessionId: "id1", model: "claude-opus-5-5" }]);
    const session = await scripted.resumeSession({
      provider: "claude",
      sessionId: "id1",
      metadata: { cwd: process.cwd(), model: "claude-opus-5-5" },
    });
    try {
      expect(await session.getRuntimeInfo()).toMatchObject({ sessionId: "id1" });
      await session.setMode("plan");
      expect(await session.getRuntimeInfo()).toMatchObject({ sessionId: "id1", modeId: "plan" });
    } finally {
      await session.close();
    }
  });

  test("forgets the observed model after the model setting is cleared and the query restarts", async () => {
    const scripted = createScriptedClient([
      { sessionId: "id1", model: "claude-sonnet-4-6" },
      { sessionId: "id2", model: "custom-model-not-in-manifest" },
    ]);
    const session = await scripted.createSession({
      provider: "claude",
      cwd: process.cwd(),
      model: "claude-opus-5-5",
    });
    try {
      await session.run("first");
      expect((await session.getRuntimeInfo()).model).toBe("claude-sonnet-4-6");
      await session.setModel?.(null);
      await session.setThinkingOption?.("high");
      await session.setMode("plan");
      await session.run("second");
      expect(await session.getRuntimeInfo()).toMatchObject({
        sessionId: "id2",
        model: null,
        extra: { runtimeModel: "custom-model-not-in-manifest" },
      });
    } finally {
      await session.close();
    }
  });

  test("falls back to the configured model when a new init reports an unknown model", async () => {
    const scripted = createScriptedClient([
      { sessionId: "id1", model: "claude-sonnet-4-6" },
      { sessionId: "id2", model: "custom-model-not-in-manifest" },
    ]);
    const session = await scripted.createSession({
      provider: "claude",
      cwd: process.cwd(),
      model: "claude-opus-5-5",
    });
    try {
      await session.run("first");
      await session.setThinkingOption?.("high");
      await session.setMode("plan");
      expect((await session.getRuntimeInfo()).model).toBe("claude-opus-5-5");
      await session.run("second");
      expect(await session.getRuntimeInfo()).toMatchObject({
        sessionId: "id2",
        model: "claude-opus-5-5",
        extra: { runtimeModel: "custom-model-not-in-manifest" },
      });
    } finally {
      await session.close();
    }
  });

  test("keeps the observed model when a later init has no model field", async () => {
    const gate = Promise.withResolvers<void>();
    const scripted = createScriptedClient(
      [{ sessionId: "id1", model: "claude-sonnet-4-6" }, { sessionId: "id1" }],
      { gate: gate.promise },
    );
    const session = await scripted.createSession({
      provider: "claude",
      cwd: process.cwd(),
      model: "claude-opus-5-5",
    });
    try {
      await session.startTurn("first");
      await vi.waitFor(async () => {
        expect((await session.getRuntimeInfo()).model).toBe("claude-sonnet-4-6");
      });
      gate.resolve();
      expect((await session.getRuntimeInfo()).model).toBe("claude-sonnet-4-6");
    } finally {
      await session.close();
    }
  });

  test("keeps the observed model when a later init in the same query reports an unknown model", async () => {
    const gate = Promise.withResolvers<void>();
    const scripted = createScriptedClient(
      [
        { sessionId: "id1", model: "claude-sonnet-4-6" },
        { sessionId: "id1", model: "custom-model-not-in-manifest" },
      ],
      { gate: gate.promise },
    );
    const session = await scripted.createSession({
      provider: "claude",
      cwd: process.cwd(),
      model: "claude-opus-5-5",
    });
    try {
      await session.startTurn("first");
      await vi.waitFor(async () => {
        expect((await session.getRuntimeInfo()).model).toBe("claude-sonnet-4-6");
      });
      gate.resolve();
      await vi.waitFor(async () => {
        expect((await session.getRuntimeInfo()).extra?.runtimeModel).toBe(
          "custom-model-not-in-manifest",
        );
      });
      expect((await session.getRuntimeInfo()).model).toBe("claude-sonnet-4-6");
    } finally {
      await session.close();
    }
  });

  test("reports the mode Claude Code announces in a later init while the turn runs", async () => {
    const gate = Promise.withResolvers<void>();
    const scripted = createScriptedClient(
      [
        { sessionId: "id1", permissionMode: "default" },
        { sessionId: "id1", permissionMode: "plan" },
      ],
      { gate: gate.promise },
    );
    const session = await scripted.createSession({
      provider: "claude",
      cwd: process.cwd(),
      model: "claude-opus-5-5",
    });
    try {
      await session.startTurn("first");
      await vi.waitFor(async () => {
        expect(await session.getRuntimeInfo()).toMatchObject({
          sessionId: "id1",
          modeId: "default",
        });
      });
      gate.resolve();
      await vi.waitFor(async () => {
        expect((await session.getRuntimeInfo()).modeId).toBe("plan");
      });
    } finally {
      await session.close();
    }
  });

  test("reports a changed session id while the turn is still running", async () => {
    const gate = Promise.withResolvers<void>();
    const scripted = createScriptedClient([{ sessionId: "id1" }, { sessionId: "id2" }], {
      gate: gate.promise,
    });
    const session = await scripted.createSession({
      provider: "claude",
      cwd: process.cwd(),
      model: "claude-opus-5-5",
    });
    try {
      await session.startTurn("first");
      await vi.waitFor(async () => {
        expect((await session.getRuntimeInfo()).sessionId).toBe("id1");
      });
      gate.resolve();
      await vi.waitFor(async () => {
        expect((await session.getRuntimeInfo()).sessionId).toBe("id2");
      });
      expect((await session.getRuntimeInfo()).model).toBe("claude-opus-5-5");
    } finally {
      await session.close();
    }
  });

  // The restart leaves buildOptions' transient model in place; a cached snapshot must keep the
  // observed model while only the mode and session id move.
  async function restartWithLoadedSnapshot(laterPrompt: {
    gate: Promise<void>;
    messages: SDKMessage[];
  }) {
    const scripted = createScriptedClient([{ sessionId: "id1", model: "claude-sonnet-4-6" }], {
      laterPrompt,
    });
    const session = await scripted.createSession({
      provider: "claude",
      cwd: process.cwd(),
      model: "claude-opus-5-5",
      providerOptions: { ultracode: false },
    });
    await session.run("first");
    await session.setThinkingOption?.("high");
    expect((await session.getRuntimeInfo()).model).toBe("claude-sonnet-4-6");
    await session.setMode("plan");
    await session.applyOptions?.({ ultracode: false });
    return session;
  }

  test("after a query restart with a loaded snapshot, setMode updates the mode and keeps the observed model", async () => {
    const gate = Promise.withResolvers<void>();
    const session = await restartWithLoadedSnapshot({ gate: gate.promise, messages: [] });
    try {
      expect(await session.getRuntimeInfo()).toMatchObject({
        model: "claude-sonnet-4-6",
        modeId: "plan",
      });
    } finally {
      await session.close();
    }
  });

  test("after a query restart with a loaded snapshot, a status message updates the mode and keeps the observed model", async () => {
    const gate = Promise.withResolvers<void>();
    const session = await restartWithLoadedSnapshot({
      gate: gate.promise,
      messages: [
        { type: "system", subtype: "status", status: null, permissionMode: "acceptEdits" },
      ] as unknown as SDKMessage[],
    });
    try {
      await session.startTurn("second");
      gate.resolve();
      await vi.waitFor(async () => {
        expect((await session.getRuntimeInfo()).modeId).toBe("acceptEdits");
      });
      expect((await session.getRuntimeInfo()).model).toBe("claude-sonnet-4-6");
    } finally {
      await session.close();
    }
  });

  test("after a query restart with a loaded snapshot, a replaced session id updates the id and keeps the observed model", async () => {
    const gate = Promise.withResolvers<void>();
    const session = await restartWithLoadedSnapshot({
      gate: gate.promise,
      messages: [
        { type: "assistant", session_id: "id2", message: { content: "hi" } },
      ] as unknown as SDKMessage[],
    });
    try {
      await session.startTurn("second");
      gate.resolve();
      await vi.waitFor(async () => {
        expect((await session.getRuntimeInfo()).sessionId).toBe("id2");
      });
      expect((await session.getRuntimeInfo()).model).toBe("claude-sonnet-4-6");
    } finally {
      await session.close();
    }
  });
});
