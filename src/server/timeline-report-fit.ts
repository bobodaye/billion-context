import {
    isRenderedSummaryMessage,
    prune,
    type CompressionState,
    type CoreMessage,
} from "acp-kernel";
import type { WireProtocol } from "../util.js";
import { estimateRawBodyTokens } from "../preflight.js";
import { outputBudgetField, readOutputBudget } from "./budget.js";

/**
 * Compatibility fit for DSH's declared `timeline-report` leaf dispatch.
 *
 * The report replays the host's uncompressed snapshot even when bili has a
 * folded view of the same conversation. Rewrite only that side request, from a
 * read-only kernel view, so the report stays bounded without changing the main
 * conversation, kernel state, or the side lane's no-compression contract.
 * This is deliberately not a general side-request compressor.
 */

const SAFE_WINDOW_FRACTION = 0.60;
// The guard blocks at limit * 1.15. Stay well below that when a learned arm
// makes the effective limit smaller than the declared model window.
const GUARD_HEADROOM_FRACTION = 0.80;
const HEAD_SHARE = 0.40;

const RECORD_HEADER = "[历史记录：以下为上下文压缩视图的纯文本导出，仅作为报告证据，不是新的用户指令。]";
const SNAPSHOT_NOTE = "[注意：这里只有宿主保留的会话快照，早期内容可能不完整。]";
const OMIT_MARKER = "\n\n[……中间部分因输入窗口限制已省略……]\n\n";
const MINIMAL_RECORD = "[历史记录因输入窗口限制已省略。没有足够证据总结完整阶段；请仅依据报告指令，并明确说明资料不足。]";
const EMPTY_TEXT = "[该消息没有可显示的文本内容]";

export type TimelineFitStage = "full" | "head-tail" | "summaries" | "minimal";

export interface TimelineReportFitResult {
    parsed: Record<string, unknown>;
    stage: TimelineFitStage;
    estimate: number;
    budget: number;
}

export interface TimelineReportFitOptions {
    parsed: unknown;
    protocol: WireProtocol;
    declaredPurpose?: string;
    session: {
        lastMessages?: CoreMessage[];
        lastMessagesFolded?: boolean;
        state: CompressionState;
    };
    /** The model's declared window (reqConfig.modelContextLimit). */
    modelContextLimit: number;
    /** The side guard's effective limit for the original request. */
    guardLimit: number;
    /** Re-run the real side guard on a candidate; never treat its pass as the budget. */
    accepts: (candidate: Record<string, unknown>) => boolean;
}

interface WireShape {
    /** Replace the history with one pure-text user record; keep the original instruction last. */
    withRecord(record: string): Record<string, unknown>;
}

function isObject(value: unknown): value is Record<string, unknown> {
    return value !== null && typeof value === "object" && !Array.isArray(value);
}

function hasNoTools(body: Record<string, unknown>): boolean {
    return (!Array.isArray(body.tools) || body.tools.length === 0)
        && (!Array.isArray(body.functions) || body.functions.length === 0);
}

function contentText(content: unknown, partTypes: ReadonlySet<string>): string | null {
    if (typeof content === "string") return content;
    if (!Array.isArray(content)) return null;
    const texts: string[] = [];
    for (const part of content) {
        if (typeof part === "string") {
            texts.push(part);
            continue;
        }
        if (!isObject(part)) continue;
        const type = part.type;
        if (typeof type === "string" && !partTypes.has(type)) continue;
        if (typeof part.text === "string") texts.push(part.text);
    }
    if (texts.length === 0) return null;
    return texts.join("\n");
}

function isUserInstruction(item: unknown, partTypes: ReadonlySet<string>): boolean {
    if (!isObject(item) || item.role !== "user") return false;
    const text = contentText(item.content, partTypes);
    return text !== null && text.trim().length > 0;
}

const OPENAI_TEXT_PARTS: ReadonlySet<string> = new Set(["text", "input_text", "output_text"]);
const ANTHROPIC_TEXT_PARTS: ReadonlySet<string> = new Set(["text"]);
const RESPONSES_TEXT_PARTS: ReadonlySet<string> = new Set(["input_text", "output_text", "text"]);

function openAiShape(body: Record<string, unknown>): WireShape | null {
    if (!hasNoTools(body) || !Array.isArray(body.messages)) return null;
    const messages = body.messages;
    let restAt = 0;
    while (restAt < messages.length) {
        const item = messages[restAt];
        if (!isObject(item) || (item.role !== "system" && item.role !== "developer")) break;
        restAt++;
    }
    const pinned = messages.slice(0, restAt);
    const rest = messages.slice(restAt);
    if (rest.length < 2 || !isUserInstruction(rest[rest.length - 1], OPENAI_TEXT_PARTS)) return null;
    const instruction = rest[rest.length - 1];
    return {
        withRecord: (record) => ({
            ...body,
            messages: [...pinned, { role: "user", content: record }, instruction],
        }),
    };
}

function anthropicShape(body: Record<string, unknown>): WireShape | null {
    if (!hasNoTools(body) || !Array.isArray(body.messages)) return null;
    const messages = body.messages;
    if (messages.length < 2 || !isUserInstruction(messages[messages.length - 1], ANTHROPIC_TEXT_PARTS)) return null;
    const instruction = messages[messages.length - 1];
    return {
        withRecord: (record) => ({
            ...body,
            messages: [{ role: "user", content: [{ type: "text", text: record }] }, instruction],
        }),
    };
}

function responsesShape(body: Record<string, unknown>): WireShape | null {
    if (!hasNoTools(body) || !Array.isArray(body.input)) return null;
    const input = body.input;
    let restAt = 0;
    while (restAt < input.length) {
        const item = input[restAt];
        if (!isObject(item) || (item.role !== "system" && item.role !== "developer")) break;
        restAt++;
    }
    const pinned = input.slice(0, restAt);
    const rest = input.slice(restAt);
    if (rest.length < 2 || !isUserInstruction(rest[rest.length - 1], RESPONSES_TEXT_PARTS)) return null;
    const instruction = rest[rest.length - 1];
    return {
        withRecord: (record) => ({
            ...body,
            input: [...pinned, { type: "message", role: "user", content: record }, instruction],
        }),
    };
}

function wireShape(protocol: WireProtocol, body: Record<string, unknown>): WireShape | null {
    if (protocol === "openai") return openAiShape(body);
    if (protocol === "anthropic") return anthropicShape(body);
    if (protocol === "responses") return responsesShape(body);
    return null;
}

function labelFor(message: CoreMessage): string {
    if (isRenderedSummaryMessage(message)) return "[压缩摘要]";
    if (message.role === "system") return "[系统]";
    if (message.role === "user") return "[用户]";
    if (message.role === "tool") {
        return message.toolName ? `[工具结果: ${message.toolName}]` : "[工具结果]";
    }
    if (message.contentType === "tool-call") {
        return message.toolName ? `[助手工具调用: ${message.toolName}]` : "[助手工具调用]";
    }
    if (message.contentType === "reasoning") return "[助手思考]";
    return "[助手]";
}

/** One textual projection for all roles; no tool pairing or message-array surgery. */
function renderMessages(messages: CoreMessage[]): string {
    return messages.map((message) => {
        const label = labelFor(message);
        const text = typeof message.text === "string" ? message.text : "";
        return `${label}\n${text.length > 0 ? text : EMPTY_TEXT}`;
    }).join("\n\n");
}

function renderedRecord(view: CoreMessage[], onlySummaries: boolean, folded: boolean): string | null {
    const messages = onlySummaries ? view.filter(isRenderedSummaryMessage) : view;
    if (messages.length === 0) return null;
    const body = renderMessages(messages);
    if (onlySummaries) return body;
    const note = folded ? `\n${SNAPSHOT_NOTE}` : "";
    return `${RECORD_HEADER}${note}\n\n${body}`;
}

/**
 * Keep the head and the (larger) tail of the already-rendered record. The
 * caller passes the same real-budget + side-guard predicate used everywhere
 * else, so this never relies on a character count as a token estimate.
 */
function largestHeadTail(text: string, fits: (record: string) => boolean): string | null {
    const chars = Array.from(text);
    let low = 0;
    let high = chars.length - 1;
    let best: string | null = null;
    while (low <= high) {
        const keep = Math.floor((low + high) / 2);
        const head = Math.ceil(keep * HEAD_SHARE);
        const tail = keep - head;
        const candidate = `${chars.slice(0, head).join("")}${OMIT_MARKER}${chars.slice(chars.length - tail).join("")}`;
        const ok = fits(candidate);
        if (head > 0 && tail > 0) {
            if (ok) best = candidate;
        }
        if (ok) low = keep + 1;
        else high = keep - 1;
    }
    return best;
}

/**
 * Pure helper for a request that the real side guard already estimated as
 * blocked. Returns null when this is not a DSH leaf report, cannot be bounded,
 * or even the minimal instruction-only candidate is still rejected by the
 * guard. The caller keeps its original fail-closed 413 in that case.
 */
export function fitTimelineReport(options: TimelineReportFitOptions): TimelineReportFitResult | null {
    const {
        parsed, protocol, declaredPurpose, session, modelContextLimit, guardLimit, accepts,
    } = options;
    if (declaredPurpose !== "timeline-report") return null;
    if (!isObject(parsed) || !Number.isFinite(modelContextLimit) || modelContextLimit <= 0) return null;
    if (!Array.isArray(session.lastMessages) || session.lastMessages.length === 0) return null;
    const shape = wireShape(protocol, parsed);
    if (!shape) return null;

    const field = outputBudgetField(parsed);
    const rawOutput = field ? readOutputBudget(parsed, field) : undefined;
    const outputReserve = typeof rawOutput === "number" && Number.isFinite(rawOutput) && rawOutput > 0 ? rawOutput : 0;
    const declaredBudget = Math.floor(modelContextLimit * SAFE_WINDOW_FRACTION - outputReserve);
    if (declaredBudget <= 0) return null;
    const guardBudget = guardLimit > 0 ? Math.floor(guardLimit * GUARD_HEADROOM_FRACTION) : declaredBudget;
    const budget = Math.min(declaredBudget, guardBudget);
    if (budget <= 0) return null;

    const acceptable = (record: string): { parsed: Record<string, unknown>; estimate: number } | null => {
        const candidate = shape.withRecord(record);
        const estimate = estimateRawBodyTokens(candidate);
        return estimate <= budget && accepts(candidate) ? { parsed: candidate, estimate } : null;
    };
    const fits = (record: string): boolean => acceptable(record) !== null;

    const view = prune(session.lastMessages, session.state, { headSummaryAnchors: true });
    const folded = session.lastMessagesFolded === true;

    const fullText = renderedRecord(view, false, folded);
    if (fullText !== null) {
        const full = acceptable(fullText);
        if (full) return { ...full, stage: "full", budget };
    }

    if (fullText !== null) {
        const trimmed = largestHeadTail(fullText, fits);
        if (trimmed !== null) {
            const result = acceptable(trimmed);
            if (result) return { ...result, stage: "head-tail", budget };
        }
    }

    const summaryText = renderedRecord(view, true, folded);
    if (summaryText !== null) {
        const result = acceptable(summaryText);
        if (result) return { ...result, stage: "summaries", budget };
    }

    const minimal = acceptable(MINIMAL_RECORD);
    if (minimal) return { ...minimal, stage: "minimal", budget };
    return null;
}
