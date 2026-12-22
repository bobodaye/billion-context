import assert from "node:assert/strict";
import http from "node:http";
import { once } from "node:events";
import test from "node:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createInitialState, defaultConfig, type CompressionState, type CoreMessage } from "acp-kernel";
import { fitTimelineReport } from "../src/server/timeline-report-fit.ts";
import { estimateRawBodyTokens } from "../src/preflight.ts";
import { sideRequestGuard } from "../src/server/side-request.ts";
import { startServer } from "../src/server.ts";
import type { ProxyOptions } from "../src/config.ts";
import { SessionStore, _setStoreForTest } from "../src/persist.ts";
import { _resetPluginStateForTest, resolveConversation } from "../src/plugin.ts";
import { _resetSessionsForTest } from "../src/session.ts";
import { _setForTest } from "../src/registry.ts";
import { resetToolRingForTest } from "../src/tool-ring.ts";

function message(id: string, role: CoreMessage["role"], text: string, contentType: CoreMessage["contentType"] = "text"): CoreMessage {
    return { id, role, contentType, text };
}

function reportBody(messages: unknown[], extra: Record<string, unknown> = {}): Record<string, unknown> {
    return { model: "fake-a", max_completion_tokens: 100, stream: false, messages, ...extra };
}

function fixture(lastMessages: CoreMessage[], state: CompressionState = createInitialState()) {
    return { lastMessages, state };
}

const limit = 4000;
const guardLimit = 4000;

test("fits a normal declared report from the pruned view, preserving scaffolding and input objects", () => {
    const history = [
        message("u1", "user", "Earlier request"),
        message("a1", "assistant", "Earlier answer"),
    ];
    const session = fixture(history);
    const instruction = { role: "user", content: "Write the timeline report. EVIDENCE_ONLY_7c1" };
    const original = reportBody([
        { role: "system", content: "Report helper system" },
        { role: "user", content: "Earlier request" },
        { role: "assistant", content: "Earlier answer" },
        { role: "user", content: "a huge history that is about to be replaced" },
        instruction,
    ]);
    const before = structuredClone(original);
    const stateBefore = structuredClone(session.state);

    const result = fitTimelineReport({
        parsed: original,
        protocol: "openai",
        declaredPurpose: "timeline-report",
        session,
        modelContextLimit: limit,
        guardLimit,
        accepts: () => true,
    });

    assert.ok(result);
    assert.equal(result.stage, "full");
    assert.equal(result.parsed.max_completion_tokens, 100);
    const out = result.parsed.messages as { role: string; content: unknown }[];
    assert.equal(out.length, 3);
    assert.deepEqual(out[0], { role: "system", content: "Report helper system" });
    assert.equal(out[1].role, "user");
    assert.ok(String(out[1].content).includes("Earlier request"));
    assert.deepEqual(out[2], instruction);
    assert.deepEqual(original, before, "the caller's request is not mutated");
    assert.deepEqual(session.state, stateBefore, "the kernel state is not mutated");
    assert.ok(result.estimate <= result.budget);
});

test("head-tail keeps both ends of an oversized record and marks the omitted middle", () => {
    const text = `HEAD_SENTINEL_51e ${"x".repeat(40000)} TAIL_SENTINEL_92a`;
    const result = fitTimelineReport({
        parsed: reportBody([{ role: "user", content: text }, { role: "user", content: "REPORT_INSTRUCTION_KEEP" }]),
        protocol: "openai",
        declaredPurpose: "timeline-report",
        session: fixture([message("u1", "user", text)]),
        modelContextLimit: 4000,
        guardLimit: 4000,
        accepts: () => true,
    });
    assert.ok(result);
    assert.equal(result.stage, "head-tail");
    const out = result.parsed.messages as { role: string; content: string }[];
    const record = out[out.length - 2]!.content;
    assert.ok(record.includes("HEAD_SENTINEL_51e"));
    assert.ok(record.includes("TAIL_SENTINEL_92a"));
    assert.ok(record.includes("中间部分因输入窗口限制已省略"));
    assert.equal(out.at(-1)!.content, "REPORT_INSTRUCTION_KEEP");
    assert.ok(result.estimate <= result.budget);
});

test("summaries-only is the next stage, and minimal is still a bounded forwarded request", () => {
    const raw = "RAW_SECRET_5b " + "x".repeat(25000);
    const session = fixture([
        message("u1", "user", raw),
        message("acp_summary_b1", "system", "SUMMARY_CANARY_7f decision", "text"),
    ]);
    const base = {
        parsed: reportBody([{ role: "user", content: raw }, { role: "user", content: "REPORT_INSTRUCTION_7f" }]),
        protocol: "openai" as const,
        declaredPurpose: "timeline-report",
        session,
        modelContextLimit: 4000,
        guardLimit: 4000,
    };
    const summaries = fitTimelineReport({ ...base, accepts: (candidate) => String((candidate.messages as { content: string }[]).at(-2)!.content).startsWith("[压缩摘要]") });
    assert.ok(summaries);
    assert.equal(summaries.stage, "summaries");
    const summaryRecord = (summaries.parsed.messages as { content: string }[]).at(-2)!.content;
    assert.ok(summaryRecord.includes("SUMMARY_CANARY_7f"));
    assert.ok(!summaryRecord.includes("RAW_SECRET_5b"));

    const minimal = fitTimelineReport({ ...base, accepts: (candidate) => String((candidate.messages as { content: string }[]).at(-2)!.content).includes("历史记录因输入窗口限制已省略") });
    assert.ok(minimal);
    assert.equal(minimal.stage, "minimal");
    assert.equal((minimal.parsed.messages as { content: string }[]).at(-1)!.content, "REPORT_INSTRUCTION_7f");
    assert.ok(minimal.estimate <= minimal.budget);
});

test("a folded snapshot is marked, and a non-fitting or non-leaf request is left to the original guard", () => {
    const session = { ...fixture([message("u1", "user", "small")]), lastMessagesFolded: true };
    const folded = fitTimelineReport({
        parsed: reportBody([{ role: "user", content: "history" }, { role: "user", content: "report" }]),
        protocol: "openai",
        declaredPurpose: "timeline-report",
        session,
        modelContextLimit: limit,
        guardLimit,
        accepts: () => true,
    });
    assert.ok(folded);
    assert.ok((folded.parsed.messages as { content: string }[]).at(-2)!.content.includes("早期内容可能不完整"));

    const common = { parsed: reportBody([{ role: "user", content: "history" }, { role: "user", content: "report" }]), protocol: "openai" as const, session, modelContextLimit: limit, guardLimit, accepts: () => true };
    assert.equal(fitTimelineReport({ ...common, declaredPurpose: "session-title" }), null);
    assert.equal(fitTimelineReport({ ...common, declaredPurpose: "timeline-report", accepts: () => false }), null);
    assert.equal(fitTimelineReport({ ...common, declaredPurpose: "timeline-report", parsed: reportBody([{ role: "user", content: "history" }, { role: "user", content: "report" }], { tools: [{ type: "function", function: { name: "x", parameters: {} } }] }) }), null);
    assert.equal(fitTimelineReport({ ...common, declaredPurpose: "timeline-report", session: fixture([]) }), null);
    assert.equal(fitTimelineReport({
        ...common,
        declaredPurpose: "timeline-report",
        parsed: reportBody([{ role: "user", content: "history" }, { role: "user", content: "x".repeat(20000) }]),
    }), null, "a fixed instruction that cannot fit the budget keeps the original refusal");
});

test("wire adaptation covers Anthropic and Responses without dropping their fixed fields", () => {
    const session = fixture([message("u1", "user", "evidence")]);
    const base = { declaredPurpose: "timeline-report", session, modelContextLimit: limit, guardLimit, accepts: () => true };
    const anthropic = fitTimelineReport({
        ...base,
        protocol: "anthropic",
        parsed: { model: "fake-a", max_tokens: 100, system: [{ type: "text", text: "fixed system" }], messages: [{ role: "user", content: "old" }, { role: "user", content: [{ type: "text", text: "REPORT_ANTHROPIC" }] }] },
    });
    assert.ok(anthropic);
    assert.deepEqual(anthropic.parsed.system, [{ type: "text", text: "fixed system" }]);
    const am = anthropic.parsed.messages as { role: string; content: unknown }[];
    assert.equal(am.length, 2);
    assert.equal(am[0].role, "user");
    assert.ok(Array.isArray(am[0].content));
    assert.deepEqual(am[1], { role: "user", content: [{ type: "text", text: "REPORT_ANTHROPIC" }] });

    const responses = fitTimelineReport({
        ...base,
        protocol: "responses",
        parsed: { model: "fake-a", max_output_tokens: 100, instructions: "fixed instructions", input: [{ role: "developer", content: "fixed dev" }, { role: "user", content: "old" }, { role: "user", content: "REPORT_RESPONSES" }] },
    });
    assert.ok(responses);
    assert.equal(responses.parsed.instructions, "fixed instructions");
    const ri = responses.parsed.input as { role: string; content: unknown }[];
    assert.deepEqual(ri[0], { role: "developer", content: "fixed dev" });
    assert.equal(ri[1].role, "user");
    assert.ok(typeof ri[1].content === "string" && ri[1].content.includes("evidence"));
    assert.equal(ri[2].role, "user");
    assert.equal(ri[2].content, "REPORT_RESPONSES");
});

process.env.NODE_ENV = "test";
const testRoot = mkdtempSync(join(tmpdir(), "bili-timeline-fit-"));
test.after(() => rmSync(testRoot, { recursive: true, force: true }));

test("handle: an oversized timeline-report returns a fitted 200 while other side requests keep the 413", async () => {
    for (const key of ["XDG_STATE_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME"]) process.env[key] = testRoot;
    _resetSessionsForTest();
    _resetPluginStateForTest();
    resetToolRingForTest();
    const store = new SessionStore({ dir: join(testRoot, "sessions"), enabled: false, debounceMs: 60000 });
    _setStoreForTest(store);
    _setForTest({});
    const forwarded: Record<string, unknown>[] = [];
    const upstream = await new Promise<{ url: string; close: () => Promise<void> }>((resolve) => {
        const server = http.createServer((req, res) => {
            const chunks: Buffer[] = [];
            req.on("data", (c: Buffer) => chunks.push(c));
            req.on("end", () => {
                forwarded.push(JSON.parse(Buffer.concat(chunks).toString("utf8")) as Record<string, unknown>);
                res.writeHead(200, { "content-type": "application/json" });
                res.end(JSON.stringify({ id: "chat_test", object: "chat.completion", choices: [{ index: 0, message: { role: "assistant", content: "answer" }, finish_reason: "stop" }], usage: { prompt_tokens: 900, completion_tokens: 10, total_tokens: 910 } }));
            });
        });
        server.listen(0, "127.0.0.1", () => resolve({ url: `http://127.0.0.1:${(server.address() as { port: number }).port}`, close: async () => { server.close(); } }));
    });
    const proxy = await startServer({
        port: 0, host: "127.0.0.1", upstream: upstream.url, routes: { [upstream.url]: { models: { "fake-a": { context: 4000 } } } }, modelContextLimit: 4000,
        kernelConfig: defaultConfig(4000), compress: { injectTool: true, injectNudge: true, preserveRecentMessages: 1, preserveRecentTokens: 0, minCompressRangeChars: 100 }, promptCache: { routing: "auto" }, sessionHeader: "x-acp-session", log: false, debug: false, passthrough: false, autoUpdate: false, mitm: { enabled: false, domains: [] },
    } as ProxyOptions);
    await once(proxy, "listening");
    try {
        const origin = `http://127.0.0.1:${(proxy.address() as { port: number }).port}`;
        const dshSend = (body: Record<string, unknown>, purpose: string) => fetch(`${origin}/bili/${upstream.url}/v1/chat/completions`, {
            method: "POST",
            headers: { "content-type": "application/json", "x-acp-session": "timeline-it", "x-bili-plugin": "dsh", "x-bili-plugin-conversation": "timeline-it", "x-bili-plugin-purpose": purpose },
            body: JSON.stringify(body),
        });
        const main = await dshSend({ model: "fake-a", max_completion_tokens: 500, stream: false, messages: [{ role: "system", content: "MAIN SYSTEM" }, { role: "user", content: "EARLY_ALPHA_8e2 request" }, { role: "assistant", content: "noted" }, { role: "user", content: "current question" }], tools: [{ type: "function", function: { name: "bash", description: "run a command", parameters: { type: "object", properties: {} } } }] }, "conversation");
        assert.equal(main.status, 200);
        const session = resolveConversation("timeline-it").session!;
        assert.equal(session.stats.requests, 1);
        const stateBefore = JSON.stringify(session.state);
        const snapshotBefore = JSON.stringify(session.lastMessages);
        const history: Record<string, unknown>[] = [{ role: "system", content: "REPORT_HELPER_SYSTEM" }];
        for (let i = 0; i < 30; i++) history.push({ role: i % 2 === 0 ? "user" : "assistant", content: `OLD_${i} ` + "z".repeat(18000) });
        const reportInstruction = "Write the timeline report for this snapshot. REPORT_DIRECTIVE_4d9";
        const report = reportBody([...history, { role: "user", content: reportInstruction }]);
        assert.equal(sideRequestGuard(report, "openai", 4000).blocked, true, "the raw request is over the guard");

        const fittedResponse = await dshSend(report, "timeline-report");
        assert.equal(fittedResponse.status, 200);
        const fitted = forwarded.at(-1)!;
        assert.equal(forwarded.length, 2);
        assert.ok(!JSON.stringify(fitted).includes("zzzzzzzzzzzz"));
        const messages = fitted.messages as { role: string; content: unknown }[];
        assert.equal(messages.at(-1)!.content, reportInstruction);
        assert.equal(messages.at(-2)!.role, "user");
        assert.ok(String(messages.at(-2)!.content).includes("EARLY_ALPHA_8e2"));
        assert.equal((fitted.messages as { role: string }[])[0].role, "system");
        assert.equal(fitted.max_completion_tokens, 100);
        assert.ok(estimateRawBodyTokens(fitted) <= Math.min(4000 * 0.60 - 100, 4000 * 0.80));
        assert.equal(session.stats.requests, 1, "the leaf report ran no kernel request");
        assert.equal(JSON.stringify(session.state), stateBefore, "kernel state is untouched");
        assert.equal(JSON.stringify(session.lastMessages), snapshotBefore, "the host snapshot is untouched");

        for (const [label, body, purpose] of [
            ["other auxiliary purpose", report, "auto-review"],
            ["timeline with tools", { ...report, tools: [{ type: "function", function: { name: "bash", parameters: { type: "object", properties: {} } } }] }, "timeline-report"],
        ] as const) {
            const refused = await dshSend(body, purpose);
            assert.equal(refused.status, 413, label + " keeps the guard");
            const err = await refused.json() as { error?: { code?: string } };
            assert.equal(err.error?.code, "side_request_payload_too_large");
            assert.equal(forwarded.length, 2, label + " is not forwarded");
        }
    } finally {
        store.cancelAll();
        proxy.close();
        upstream.close();
        await new Promise((r) => setTimeout(r, 50));
    }
});
