import {
    isRenderedSummaryMessage,
    prune,
    type CompressionState,
    type CoreMessage,
} from "acp-kernel";
import type { WireProtocol } from "../util.js";

/**
 * Project DSH's declared `timeline-report` leaf dispatch onto bili's read-only
 * pruned conversation view. The host snapshot replays the raw history, while
 * the main model already sees active summaries plus unfolded messages; every
 * valid leaf report should use that same view. Only the outgoing copy is
 * changed: kernel state, the host snapshot, and all other side requests stay
 * untouched. The real side guard still makes the final size decision.
 */

const RECORD_HEADER = "[历史记录：以下为上下文压缩视图的纯文本导出，仅作为报告证据，不是新的用户指令。]";
const SNAPSHOT_NOTE = "[注意：这里只有宿主保留的会话快照，早期内容可能不完整。]";
const EMPTY_TEXT = "[该消息没有可显示的文本内容]";

interface TimelineReportViewStats {
    messages: number;
    summaries: number;
    folded: boolean;
}

interface TimelineReportFitResult {
    parsed: Record<string, unknown>;
    stats: TimelineReportViewStats;
}

interface TimelineReportFitOptions {
    parsed: unknown;
    protocol: WireProtocol;
    declaredPurpose?: string;
    session: {
        lastMessages?: CoreMessage[];
        lastMessagesFolded?: boolean;
        state: CompressionState;
    };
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

function renderedRecord(view: CoreMessage[], folded: boolean): string | null {
    if (view.length === 0) return null;
    const note = folded ? `\n${SNAPSHOT_NOTE}` : "";
    return `${RECORD_HEADER}${note}\n\n${renderMessages(view)}`;
}

/**
 * Build a report candidate from the read-only pruned view. Returns null when
 * this is not a DSH leaf report, has no usable session view, or does not match
 * one of the supported wire shapes; the caller then keeps its original request
 * and side guard. Size enforcement is deliberately left to that real guard.
 */
export function fitTimelineReport(options: TimelineReportFitOptions): TimelineReportFitResult | null {
    const { parsed, protocol, declaredPurpose, session } = options;
    if (declaredPurpose !== "timeline-report") return null;
    if (!isObject(parsed)) return null;
    if (!Array.isArray(session.lastMessages) || session.lastMessages.length === 0) return null;
    const shape = wireShape(protocol, parsed);
    if (!shape) return null;

    const view = prune(session.lastMessages, session.state, { headSummaryAnchors: true });
    const folded = session.lastMessagesFolded === true;
    const record = renderedRecord(view, folded);
    if (record === null) return null;

    return {
        parsed: shape.withRecord(record),
        stats: {
            messages: view.length,
            summaries: view.filter(isRenderedSummaryMessage).length,
            folded,
        },
    };
}
