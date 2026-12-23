import assert from "node:assert/strict";
import http from "node:http";
import { once } from "node:events";
import test from "node:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createInitialState, defaultConfig, type CompressionState, type CoreMessage } from "acp-kernel";
import { fitTimelineReport } from "../src/server/timeline-report-fit.ts";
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

function stateWithBlock(blockId: string, summary: string, coveredIds: string[]): CompressionState {
    const state = createInitialState();
    state.blocks.push({
        blockId,
        runId: "r1",
        tier: 1,
        summary,
        directMessageIds: [...coveredIds],
        effectiveMessageIds: [...coveredIds],
        directBlockIds: [],
        compressedTokens: 500,
        createdAt: 1,
        survivedCount: 0,
        generation: "young",
        active: true,
    });
    return state;
}

function lastUserRecord(result: { parsed: Record<string, unknown> }): string {
    const out = result.parsed.messages as { role: string; content: unknown }[];
    return String(out[out.length - 2]!.content);
}

test("rewrites every valid report from the pruned view, even when the caller was not blocked", () => {
    const session = fixture([
        message("u1", "user", "EARLY_ALPHA request in the main view"),
        message("a1", "assistant", "Earlier answer in the main view"),
    ]);
    const instruction = { role: "user", content: "Write the timeline report. REPORT_DIRECTIVE_KEEP" };
    const original = reportBody([
        { role: "system", content: "Report helper system" },
        { role: "developer", content: "Report helper developer" },
        { role: "user", content: "RAW_SNAPSHOT_ONLY should never be the report history" },
        { role: "assistant", content: "RAW_SNAPSHOT_ONLY assistant" },
        instruction,
    ]);
    const before = structuredClone(original);
    const stateBefore = structuredClone(session.state);
    const messagesBefore = structuredClone(session.lastMessages);

    assert.equal(sideRequestGuard(original, "openai", 4000).blocked, false, "the original small request is not over the guard");
    const result = fitTimelineReport({
        parsed: original,
        protocol: "openai",
        declaredPurpose: "timeline-report",
        session,
    });

    assert.ok(result);
    assert.deepEqual(result.stats, { messages: 2, summaries: 0, folded: false });
    assert.equal(result.parsed.max_completion_tokens, 100);
    const out = result.parsed.messages as { role: string; content: unknown }[];
    assert.equal(out.length, 4);
    assert.deepEqual(out[0], { role: "system", content: "Report helper system" });
    assert.deepEqual(out[1], { role: "developer", content: "Report helper developer" });
    const record = String(out[2].content);
    assert.ok(record.includes("EARLY_ALPHA request in the main view"));
    assert.ok(record.includes("Earlier answer in the main view"));
    assert.ok(!record.includes("RAW_SNAPSHOT_ONLY"));
    assert.ok(record.includes("[历史记录"));
    assert.deepEqual(out[3], instruction);
    assert.deepEqual(original, before, "the caller's request is not mutated");
    assert.deepEqual(session.state, stateBefore, "the kernel state is not mutated");
    assert.deepEqual(session.lastMessages, messagesBefore, "the session view is not mutated");
});

test("a real folded view keeps its active summary and recent originals, but drops covered old raw text", () => {
    const session = {
        ...fixture([
            message("u0", "user", "OPENING_USER_KEEP"),
            message("a1", "assistant", "FOLDED_OLD_ASSISTANT_SECRET"),
            message("u1", "user", "FOLDED_OLD_USER_SECRET"),
            message("a2", "assistant", "RECENT_ASSISTANT_KEEP"),
            message("u2", "user", "RECENT_USER_KEEP"),
        ], stateWithBlock("b1", "SUMMARY_CANARY_7f decision", ["a1", "u1"])),
        lastMessagesFolded: true,
    };
    const stateBefore = structuredClone(session.state);
    const messagesBefore = structuredClone(session.lastMessages);
    const result = fitTimelineReport({
        parsed: reportBody([
            { role: "user", content: "RAW_SNAPSHOT_ONLY old host snapshot" },
            { role: "user", content: "REPORT_FOLDED_KEEP" },
        ]),
        protocol: "openai",
        declaredPurpose: "timeline-report",
        session,
    });

    assert.ok(result);
    assert.deepEqual(result.stats, { messages: 4, summaries: 1, folded: true });
    const record = lastUserRecord(result);
    assert.ok(record.includes("[压缩摘要]"));
    assert.ok(record.includes("SUMMARY_CANARY_7f decision"));
    assert.ok(record.includes("RECENT_ASSISTANT_KEEP"));
    assert.ok(record.includes("RECENT_USER_KEEP"));
    assert.ok(record.includes("早期内容可能不完整"));
    assert.ok(!record.includes("FOLDED_OLD_ASSISTANT_SECRET"));
    assert.ok(!record.includes("FOLDED_OLD_USER_SECRET"));
    assert.ok(!record.includes("RAW_SNAPSHOT_ONLY"));
    assert.deepEqual(session.state, stateBefore);
    assert.deepEqual(session.lastMessages, messagesBefore);
});

test("without summaries prune returns the originals, and the rewriter never truncates them", () => {
    const huge = "Z".repeat(24000);
    const session = fixture([
        message("u1", "user", "NEW_SESSION_RAW_KEEP"),
        message("a1", "assistant", huge),
    ]);
    const result = fitTimelineReport({
        parsed: reportBody([
            { role: "user", content: "RAW_SNAPSHOT_ONLY" },
            { role: "user", content: "REPORT_NO_SUMMARY" },
        ]),
        protocol: "openai",
        declaredPurpose: "timeline-report",
        session,
    });
    assert.ok(result);
    assert.deepEqual(result.stats, { messages: 2, summaries: 0, folded: false });
    const record = lastUserRecord(result);
    assert.ok(record.includes("NEW_SESSION_RAW_KEEP"));
    assert.ok(record.includes(huge), "the full huge message must remain; oversize is the side guard's decision");
    assert.ok(record.length > huge.length);
});

test("non-report purposes and non-leaf shapes are left alone", () => {
    const session = fixture([message("u1", "user", "history")]);
    const parsed = reportBody([
        { role: "user", content: "history" },
        { role: "user", content: "report" },
    ]);
    const base = { parsed, protocol: "openai" as const, session };
    assert.equal(fitTimelineReport({ ...base, declaredPurpose: "session-title" }), null);
    assert.equal(fitTimelineReport({ ...base, declaredPurpose: "auto-review" }), null);
    assert.equal(fitTimelineReport({ ...base, declaredPurpose: "timeline-report", session: fixture([]) }), null);
    assert.equal(fitTimelineReport({
        ...base,
        declaredPurpose: "timeline-report",
        parsed: reportBody([
            { role: "user", content: "history" },
            { role: "user", content: "report" },
        ], { tools: [{ type: "function", function: { name: "x", parameters: {} } }] }),
    }), null);
    assert.equal(fitTimelineReport({
        ...base,
        declaredPurpose: "timeline-report",
        parsed: reportBody([
            { role: "user", content: "history" },
            { role: "assistant", content: "not a user report instruction" },
        ]),
    }), null);
});

test("OpenAI, Anthropic and Responses keep fixed fields and the original report instruction", () => {
    const session = fixture([message("u1", "user", "VIEW_EVIDENCE")]);

    const openaiOriginal = reportBody([
        { role: "system", content: "fixed system" },
        { role: "user", content: "old raw snapshot" },
        { role: "user", content: "REPORT_OPENAI" },
    ], { temperature: 0.1 });
    const openai = fitTimelineReport({ parsed: openaiOriginal, protocol: "openai", declaredPurpose: "timeline-report", session });
    assert.ok(openai);
    assert.equal(openai.parsed.temperature, 0.1);
    const om = openai.parsed.messages as { role: string; content: unknown }[];
    assert.deepEqual(om[0], { role: "system", content: "fixed system" });
    assert.ok(String(om[1].content).includes("VIEW_EVIDENCE"));
    assert.equal(om[2].content, "REPORT_OPENAI");

    const anthropicInstruction = [{ type: "text", text: "REPORT_ANTHROPIC" }];
    const anthropic = fitTimelineReport({
        parsed: {
            model: "fake-a",
            max_tokens: 100,
            temperature: 0.2,
            system: [{ type: "text", text: "fixed system" }],
            messages: [{ role: "user", content: "old raw snapshot" }, { role: "user", content: anthropicInstruction }],
        },
        protocol: "anthropic",
        declaredPurpose: "timeline-report",
        session,
    });
    assert.ok(anthropic);
    assert.deepEqual(anthropic.parsed.system, [{ type: "text", text: "fixed system" }]);
    assert.equal(anthropic.parsed.max_tokens, 100);
    assert.equal(anthropic.parsed.temperature, 0.2);
    const am = anthropic.parsed.messages as { role: string; content: unknown }[];
    assert.equal(am.length, 2);
    assert.equal(am[0].role, "user");
    assert.ok(Array.isArray(am[0].content));
    assert.ok(String((am[0].content as { text: string }[])[0]!.text).includes("VIEW_EVIDENCE"));
    assert.deepEqual(am[1], { role: "user", content: anthropicInstruction });

    const responses = fitTimelineReport({
        parsed: {
            model: "fake-a",
            max_output_tokens: 100,
            instructions: "fixed instructions",
            temperature: 0.3,
            input: [
                { role: "developer", content: "fixed dev" },
                { role: "user", content: "old raw snapshot" },
                { role: "user", content: "REPORT_RESPONSES" },
            ],
        },
        protocol: "responses",
        declaredPurpose: "timeline-report",
        session,
    });
    assert.ok(responses);
    assert.equal(responses.parsed.instructions, "fixed instructions");
    assert.equal(responses.parsed.max_output_tokens, 100);
    assert.equal(responses.parsed.temperature, 0.3);
    const ri = responses.parsed.input as { role: string; content: unknown }[];
    assert.deepEqual(ri[0], { role: "developer", content: "fixed dev" });
    assert.ok(String(ri[1].content).includes("VIEW_EVIDENCE"));
    assert.equal(ri[2].content, "REPORT_RESPONSES");
});

process.env.NODE_ENV = "test";
const testRoot = mkdtempSync(join(tmpdir(), "bili-timeline-pruned-"));
test.after(() => rmSync(testRoot, { recursive: true, force: true }));

test("handle: every valid timeline-report uses the pruned view, while other shapes and purposes keep the side guard", async () => {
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
        const send = (sessionId: string, body: Record<string, unknown>, purpose: string) => fetch(`${origin}/bili/${upstream.url}/v1/chat/completions`, {
            method: "POST",
            headers: { "content-type": "application/json", "x-acp-session": sessionId, "x-bili-plugin": "dsh", "x-bili-plugin-conversation": sessionId, "x-bili-plugin-purpose": purpose },
            body: JSON.stringify(body),
        });

        const mainBody = { model: "fake-a", max_completion_tokens: 500, stream: false, messages: [{ role: "system", content: "MAIN SYSTEM" }, { role: "user", content: "EARLY_ALPHA_8e2 request" }, { role: "assistant", content: "noted" }, { role: "user", content: "current question" }], tools: [{ type: "function", function: { name: "bash", description: "run a command", parameters: { type: "object", properties: {} } } }] };
        assert.equal((await send("timeline-it", mainBody, "conversation")).status, 200);
        const session = resolveConversation("timeline-it").session!;
        assert.equal(session.stats.requests, 1);
        const stateBefore = JSON.stringify(session.state);
        const snapshotBefore = JSON.stringify(session.lastMessages);

        const instruction = "Write the timeline report. REPORT_DIRECTIVE_4d9";
        const rawSnapshot = [
            { role: "system", content: "REPORT_HELPER_SYSTEM" },
            { role: "user", content: "RAW_SNAPSHOT_ONLY small request" },
            { role: "user", content: instruction },
        ];
        const smallReport = reportBody(rawSnapshot);
        assert.equal(sideRequestGuard(smallReport, "openai", 4000).blocked, false);
        const smallResponse = await send("timeline-it", smallReport, "timeline-report");
        assert.equal(smallResponse.status, 200, "a report below the old trigger is still rewritten");
        const smallForwarded = forwarded.at(-1)!;
        assert.ok(!JSON.stringify(smallForwarded).includes("RAW_SNAPSHOT_ONLY"), "raw host snapshot is not sent");
        const smallMessages = smallForwarded.messages as { role: string; content: unknown }[];
        assert.equal(smallMessages[0]!.role, "system");
        assert.equal(smallMessages[0]!.content, "REPORT_HELPER_SYSTEM");
        assert.ok(String(smallMessages.at(-2)!.content).includes("EARLY_ALPHA_8e2"));
        assert.equal(smallMessages.at(-1)!.content, instruction);
        assert.equal(smallForwarded.max_completion_tokens, 100);
        assert.equal(session.stats.requests, 1, "the leaf report ran no kernel request");

        const history: Record<string, unknown>[] = [{ role: "system", content: "REPORT_HELPER_SYSTEM" }];
        for (let i = 0; i < 30; i++) history.push({ role: i % 2 === 0 ? "user" : "assistant", content: `OLD_${i} ` + "z".repeat(18000) });
        const reportInstruction = "Write the timeline report for this snapshot. REPORT_DIRECTIVE_LARGE";
        const largeReport = reportBody([...history, { role: "user", content: reportInstruction }]);
        assert.equal(sideRequestGuard(largeReport, "openai", 4000).blocked, true, "the raw request is over the guard");

        const largeResponse = await send("timeline-it", largeReport, "timeline-report");
        assert.equal(largeResponse.status, 200, "the raw request was over the guard, but the pruned session view fits");
        assert.equal(forwarded.length, 3);
        const largeForwarded = forwarded.at(-1)!;
        assert.ok(!JSON.stringify(largeForwarded).includes("zzzzzzzzzzzz"));
        const largeMessages = largeForwarded.messages as { role: string; content: unknown }[];
        assert.equal(largeMessages[0]!.role, "system");
        assert.equal(largeMessages[0]!.content, "REPORT_HELPER_SYSTEM");
        assert.ok(String(largeMessages.at(-2)!.content).includes("EARLY_ALPHA_8e2"));
        assert.equal(largeMessages.at(-1)!.content, reportInstruction);
        assert.equal(largeForwarded.max_completion_tokens, 100);
        assert.equal(session.stats.requests, 1, "the leaf report ran no kernel request");
        assert.equal(JSON.stringify(session.state), stateBefore, "kernel state is untouched");
        assert.equal(JSON.stringify(session.lastMessages), snapshotBefore, "the host snapshot is untouched");

        const expect413 = async (sessionId: string, body: Record<string, unknown>, purpose: string, label: string) => {
            const countBefore = forwarded.length;
            const refused = await send(sessionId, body, purpose);
            assert.equal(refused.status, 413, label);
            const err = await refused.json() as { error?: { code?: string } };
            assert.equal(err.error?.code, "side_request_payload_too_large", label);
            assert.equal(forwarded.length, countBefore, label + " must not reach the upstream");
        };

        const titleBody = reportBody([
            { role: "system", content: "TITLE_HELPER" },
            { role: "user", content: "TITLE_SIDE_RAW_SNAPSHOT_ONLY" },
            { role: "user", content: "please name this conversation" },
        ]);
        assert.equal(sideRequestGuard(titleBody, "openai", 4000).blocked, false);
        assert.equal((await send("timeline-it", titleBody, "session-title")).status, 200);
        const titleForwarded = forwarded.at(-1)!;
        assert.ok(JSON.stringify(titleForwarded).includes("TITLE_SIDE_RAW_SNAPSHOT_ONLY"), "other side requests still passthrough raw");
        assert.ok(!JSON.stringify(titleForwarded).includes("EARLY_ALPHA_8e2"), "the pruned session view must not leak into a title request");

        await expect413("timeline-it", largeReport, "auto-review", "other oversized auxiliary requests keep the original 413");
        assert.equal(forwarded.length, 4);

        const smallToolsReport = {
            ...smallReport,
            tools: [{ type: "function", function: { name: "bash", parameters: { type: "object", properties: {} } } }],
        };
        assert.equal(sideRequestGuard(smallToolsReport, "openai", 4000).blocked, false);
        assert.equal((await send("timeline-it", smallToolsReport, "timeline-report")).status, 200);
        assert.ok(JSON.stringify(forwarded.at(-1)).includes("RAW_SNAPSHOT_ONLY"), "a non-leaf timeline shape keeps its original request");
        assert.equal(forwarded.length, 5);

        const largeToolsReport = {
            ...largeReport,
            tools: [{ type: "function", function: { name: "bash", parameters: { type: "object", properties: {} } } }],
        };
        await expect413("timeline-it", largeToolsReport, "timeline-report", "an oversized non-leaf timeline request keeps the original 413");
        assert.equal(forwarded.length, 5);

        assert.equal((await send("timeline-nosumm", mainBody, "conversation")).status, 200);
        const noSummary = resolveConversation("timeline-nosumm").session!;
        const hugeView: CoreMessage[] = [];
        for (let i = 0; i < 3; i++) hugeView.push(message(`h${i}`, i % 2 === 0 ? "user" : "assistant", "Q".repeat(24000)));
        noSummary.lastMessages = hugeView;
        noSummary.state = createInitialState();
        noSummary.lastMessagesFolded = false;
        const noSummaryBefore = JSON.stringify(noSummary.lastMessages);
        const noSummaryReport = reportBody([
            { role: "user", content: "Q".repeat(24000) },
            { role: "user", content: "REPORT_NO_SUMMARY_413" },
        ]);
        assert.equal(sideRequestGuard(noSummaryReport, "openai", 4000).blocked, true);
        const countBeforeNoSummary = forwarded.length;
        await expect413("timeline-nosumm", noSummaryReport, "timeline-report", "a new session without summaries still gets 413 when its pruned view is too large");
        assert.equal(forwarded.length, countBeforeNoSummary);
        assert.equal(JSON.stringify(noSummary.lastMessages), noSummaryBefore, "the oversized original view is not truncated or mutated");
    } finally {
        store.cancelAll();
        proxy.close();
        upstream.close();
        await new Promise((r) => setTimeout(r, 50));
    }
});
