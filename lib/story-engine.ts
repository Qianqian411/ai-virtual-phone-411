import { loadCharacters } from "./character-storage";
import {
  loadBindingConfig,
  loadApiConfigs,
  loadPresets,
  loadRegexes,
  loadWorldBooks,
  resolveBinding,
  resolveUserIdentity,
} from "./settings-storage";
import type { ApiConfig, PresetConfig, RegexConfig, WorldBookConfig } from "./settings-types";
import { assemblePromptPayload, type LLMMessage } from "./llm-prompt-assembler";
import { previewMessagesForApi, sendLLMRequestPreferStream, sendLLMStreamRequest, sendLLMRequest, ChatEngineError } from "./chat-engine";
import { loadMemoryConfig } from "./memory-storage";
import { retrieveCoreMemoriesForPrompt, retrieveMemoriesForPrompt } from "./memory-service";
import { formatCoreMemories, formatLongTermMemories } from "./memory-injector";
import { prepareShortTermContext } from "./short-term-assembler";
import { buildCalendarScheduleMarker, getCurrentCalendarScheduleForPrompt } from "./calendar-storage";
import { getWeekStartIso } from "./calendar-utils";
import { parseStoryResponse } from "./story-parser";
import { STORY_PARSER_VERSION } from "./story-parser";
import { loadStoryMessages, replaceStoryMessages, type StoryMessage } from "./story-storage";
import type { ChatMessage } from "./chat-storage";
import { MacroEngine } from "./macro-engine";

const DEFAULT_STORY_FOLD_TAGS = "think,thinking,summary";
const DEFAULT_STORY_CONTEXT_EXCLUDED_TAGS = "think,thinking";

export type StoryGenerationResult = {
  rawText: string;
  renderedText: string;
  storySummary: string;
  regexSignature: string;
  parserVersion: number;
  promptMessages: LLMMessage[];
  model: string;
  presetName: string;
};

export type StoryPreviewResult = {
  messages: LLMMessage[];
  characterName: string;
  model: string;
  presetName: string;
};

function escapeTagName(tag: string): string {
  return tag.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function stripContextExcludedTags(text: string, excludedTags?: string): string {
  const tags = Array.from(new Set((excludedTags ?? DEFAULT_STORY_CONTEXT_EXCLUDED_TAGS).split(",").map(t => t.trim()).filter(Boolean)));
  if (tags.length === 0) return text;

  const tagAlternation = tags.map(escapeTagName).join("|");
  const rx = new RegExp(`<(${tagAlternation})>[\\s\\S]*?<\\/\\1>`, "gi");
  return text.replace(rx, "").replace(/\n{3,}/g, "\n\n").trim();
}

function toHistoryMessage(message: StoryMessage, contextExcludedTags?: string): ChatMessage {
  return {
    id: message.id,
    sessionId: message.sessionId,
    role: message.role,
    content: stripContextExcludedTags(message.rawContent, contextExcludedTags),
    status: "sent",
    createdAt: message.createdAt,
  };
}

function resolveStoryConfigs(characterId: string): {
  apiConfig: ApiConfig;
  preset: PresetConfig | null;
  regexes: RegexConfig[];
  worldBooks: WorldBookConfig[];
  regexSignature: string;
  summaryTag: string;
} {
  const character = loadCharacters().find((item) => item.id === characterId);
  if (!character) {
    throw new ChatEngineError(`Character not found: ${characterId}`);
  }

  const bindings = loadBindingConfig();
  const activeSlot = resolveBinding(bindings, characterId, "story");
  if (!activeSlot.apiConfigId) {
    throw new ChatEngineError(`No API Configuration bound for ${character.name}. Please go to Settings -> 绑定管理 -> 剧情 to assign one.`);
  }

  const apiConfig = loadApiConfigs().find((config) => config.id === activeSlot.apiConfigId);
  if (!apiConfig) {
    throw new ChatEngineError(`API Configuration not found for ${character.name}.`);
  }

  const presets = loadPresets();
  let preset = activeSlot.presetId ? presets.find((item) => item.id === activeSlot.presetId) || null : null;
  if (!preset) {
    preset = presets.find((item) => item.builtIn) ?? null;
  }

  const allRegexes = loadRegexes();
  const charBinding = bindings.characterBindings.find((item) => item.characterId === characterId);
  const storyOverrideRegexIds = charBinding?.appOverrides.story?.regexIds;
  const regexIds = storyOverrideRegexIds && storyOverrideRegexIds.length > 0
    ? storyOverrideRegexIds
    : activeSlot.regexIds || [];
  const regexes = regexIds
    .map((id) => allRegexes.find((regex) => regex.id === id))
    .filter(Boolean) as RegexConfig[];

  const allWorldBooks = loadWorldBooks();
  const worldBooks = (activeSlot.worldBookIds || [])
    .map((id) => allWorldBooks.find((worldBook) => worldBook.id === id))
    .filter(Boolean) as WorldBookConfig[];
  const summaryTag = preset?.story_summary_tag?.trim() || "summary";

  return {
    apiConfig,
    preset,
    regexes,
    worldBooks,
    regexSignature: [...regexes.map((regex) => `${regex.id}:${regex.updatedAt}`), `summary:${summaryTag}`].join("|"),
    summaryTag,
  };
}

export function getStoryRenderSignature(characterId: string): { regexSignature: string; parserVersion: number; regexes: RegexConfig[] } {
  const { regexSignature, regexes } = resolveStoryConfigs(characterId);
  return {
    regexSignature,
    parserVersion: STORY_PARSER_VERSION,
    regexes,
  };
}

/**
 * 剧情专用的「边生成边显示」请求：和 chat-engine 的 sendLLMRequestPreferStream 同一思路
 * （流式传输 + 失败退回），区别是把流出的增量快照实时交给 onSnapshot 供界面渲染。
 * 预览快照是未经解析的原文，由调用方自行走 parseStoryResponse。
 */
async function sendStoryStreamWithPreview(
  config: ApiConfig,
  preset: PresetConfig | null,
  messages: LLMMessage[],
  regexes: RegexConfig[],
  meta?: { characterName?: string; userName?: string },
  options?: Parameters<typeof sendLLMRequest>[5],
  onSnapshot?: (snapshot: string, phase: "thinking" | "writing") => void,
): Promise<string> {
  let received = false;
  let reasoning = "";
  let content = "";
  const emit = () => {
    // 思维链包成 <think> 块拼在正文前，与最终落库格式一致：正文一来就先闭合 think，
    // 这样折叠块在生成中就能正常展开查看，也不会把后续正文吞进折叠区
    const snapshot = reasoning
      ? `<think>\n${reasoning}${content ? "\n</think>\n\n" : ""}${content}`
      : content;
    if (snapshot) {
      // phase 让调用方区分「还在思考」和「已经在写正文」：
      // 思考阶段的输出又碎又长（常见上万字），此时跑正则解析会把主线程占死，
      // 进而让流式连接被浏览器判定异常而中断。调用方应据此跳过解析。
      try { onSnapshot?.(snapshot, content ? "writing" : "thinking"); } catch { /* 预览回调异常不影响生成 */ }
    }
  };
  try {
    const result = await sendLLMStreamRequest(config, preset, messages, regexes, meta, {
      skipOutputRegex: options?.skipOutputRegex,
      includeReasoning: options?.includeReasoning,
      appId: options?.appId,
      appTags: options?.appTags,
      followUpCount: options?.followUpCount,
      debugSessionId: options?.debugSessionId,
      signal: options?.signal,
    }, {
      onDelta: (text: string) => {
        received = true;
        content += text;
        emit();
      },
      onReasoningDelta: (text: string) => {
        received = true;
        reasoning += text;
        emit();
      },
    });
    return result.content;
  } catch (error) {
    if (received || options?.signal?.aborted) throw error;
    console.warn("[StoryEngine] 流式预览没有收到内容，退回收齐后显示：", error);
    return sendLLMRequest(config, preset, messages, regexes, meta, options);
  }
}

export async function generateStoryCompletion(
  characterId: string,
  history: StoryMessage[],
  options?: {
    sessionFoldTags?: string;
    sessionContextExcludedTags?: string;
    signal?: AbortSignal;
    /** 边生成边显示：传入回调即按流式增量实时渲染（走同一套解析/正则管线，最终落库内容不变） */
    onDelta?: (snapshot: { rawText: string; renderedText: string; phase: "thinking" | "writing" }) => void;
  },
): Promise<StoryGenerationResult> {
  const character = loadCharacters().find((item) => item.id === characterId);
  if (!character) {
    throw new ChatEngineError(`Character not found: ${characterId}`);
  }

  const { apiConfig, preset, regexes, worldBooks, regexSignature, summaryTag } = resolveStoryConfigs(characterId);
  const effectiveFoldTags = options?.sessionFoldTags?.trim() || DEFAULT_STORY_FOLD_TAGS;
  const effectiveContextExcludedTags = options?.sessionContextExcludedTags?.trim() || DEFAULT_STORY_CONTEXT_EXCLUDED_TAGS;
  const llmMessages = await buildStoryPromptMessages(characterId, history, preset, regexes, worldBooks, effectiveContextExcludedTags);

  const userIdentity = resolveUserIdentity(characterId, "story");
  const macroEngine = new MacroEngine(character.name, userIdentity?.name ?? "用户");

  const parseOutput = (rawText: string) => parseStoryResponse(rawText, regexes, {
    summaryTag,
    foldTags: effectiveFoldTags,
    macroEngine,
    activeTags: ["story"],
  });

  let rawOutput: string;
  if (options?.onDelta) {
    // 边生成边显示：同样优先流式（避开 iOS 约 60 秒空闲断开），区别只是把增量交给调用方实时渲染。
    // 什么都没收到就失败（接口不支持 SSE 等）时退回收齐后整段显示的路径；
    // 已收到内容后再断开，或调用方主动中止，按原样抛出（避免同一次长生成计费两次）。
    //
    // 性能约束（重要）：parseOutput 会跑正则，而 snapshot 是累积全文。模型思考阶段的
    // 增量极碎（一次几个字）但总量极大（常见上万字），若每个 delta 都全量解析，
    // 主线程会被占死，流式连接随之被浏览器判定异常并中断——表现为「客户端取消」。
    // 因此：思考阶段完全不解析（折叠块里显示纯文本即可）；正文阶段按固定间隔节流。
    const RENDER_INTERVAL_MS = 200;
    let lastRenderAt = 0;
    let pendingRender: ReturnType<typeof setTimeout> | null = null;
    let lastRaw = "";
    let lastRendered = "";
    const renderNow = () => {
      const now = Date.now();
      if (now - lastRenderAt < RENDER_INTERVAL_MS) return;
      lastRenderAt = now;
      pendingRender = null;
      try {
        lastRendered = parseOutput(lastRaw).renderedText;
      } catch { /* 解析失败就沿用上一版渲染结果 */ }
      try {
        options.onDelta?.({ rawText: lastRaw, renderedText: lastRendered, phase: "writing" });
      } catch { /* 预览回调异常不影响生成主流程 */ }
    };
    rawOutput = await sendStoryStreamWithPreview(apiConfig, preset, llmMessages, regexes, {
      characterName: character.name,
    }, { skipOutputRegex: true, includeReasoning: true, appId: "story", appTags: ["story"], signal: options.signal },
      (snapshot, phase) => {
        lastRaw = snapshot;
        if (phase === "thinking") {
          // 思考阶段：跳过 parseOutput（正则全量解析），但保留 <think> 包裹，
          // 这样界面仍能识别成折叠块并正常折叠/展开，只是不做标签级清洗。
          try {
            options.onDelta?.({ rawText: snapshot, renderedText: snapshot, phase: "thinking" });
          } catch { /* ignore */ }
          return;
        }
        // 正文阶段：节流解析，避免高频 delta 把主线程打满。
        if (pendingRender) return;
        pendingRender = setTimeout(() => renderNow(), RENDER_INTERVAL_MS);
      });
    if (pendingRender) {
      clearTimeout(pendingRender);
      pendingRender = null;
    }
    // 收尾：直接解析最终快照并推给界面，不走节流。
    // 最后一个 delta 很可能因为「刚渲染过」被节流挡掉，若不在这里补一次，
    // 界面会停在倒数第二版，直到落库才突然跳到最终结果。
    if (lastRaw) {
      try {
        lastRendered = parseOutput(lastRaw).renderedText;
      } catch { /* 解析失败就沿用上一版渲染结果 */ }
      try {
        options.onDelta?.({ rawText: lastRaw, renderedText: lastRendered, phase: "writing" });
      } catch { /* 预览回调异常不影响生成主流程 */ }
    }
  } else {
    // 剧情一次生成很长：优先流式，避免 iOS Safari 约 60 秒无数据就断开（见 sendLLMRequestPreferStream）
    rawOutput = await sendLLMRequestPreferStream(apiConfig, preset, llmMessages, regexes, {
      characterName: character.name,
    }, { skipOutputRegex: true, includeReasoning: true, appId: "story", appTags: ["story"], signal: options?.signal });
  }

  const parsed = parseOutput(rawOutput);
  return {
    rawText: parsed.rawText,
    renderedText: parsed.renderedText,
    storySummary: parsed.summaryText,
    regexSignature,
    parserVersion: STORY_PARSER_VERSION,
    promptMessages: llmMessages,
    model: apiConfig.defaultModel,
    presetName: preset?.name || "默认预设",
  };
}

async function buildStoryPromptMessages(
  characterId: string,
  history: StoryMessage[],
  preset: PresetConfig | null,
  regexes: RegexConfig[],
  worldBooks: WorldBookConfig[],
  contextExcludedTags: string = DEFAULT_STORY_CONTEXT_EXCLUDED_TAGS,
): Promise<LLMMessage[]> {
  const character = loadCharacters().find((item) => item.id === characterId);
  if (!character) {
    throw new ChatEngineError(`Character not found: ${characterId}`);
  }

  const userIdentity = resolveUserIdentity(characterId, "story");
  const historyMessages = history.map((message) => toHistoryMessage(message, contextExcludedTags));
  const memConfig = loadMemoryConfig();
  const { recentBlocks, truncatedHistory, wbActivationContext, unifiedRecentItems } = prepareShortTermContext(characterId, "story", {
    userName: userIdentity?.name ?? "用户",
    history: historyMessages,
  });

  const [memories, coreMemories] = await Promise.all([
    retrieveMemoriesForPrompt(characterId, wbActivationContext, memConfig).catch(() => null),
    retrieveCoreMemoriesForPrompt(characterId, memConfig).catch(() => null),
  ]);

  const now = new Date();

  return assemblePromptPayload({
    character,
    history: truncatedHistory,
    preset,
    worldBooks,
    regexes,
    userIdentity,
    appId: "story",
    scheduleSummary: buildCalendarScheduleMarker("character", characterId, getWeekStartIso(now)),
    currentSchedule: getCurrentCalendarScheduleForPrompt("character", characterId, now),
    coreMemories: coreMemories ? formatCoreMemories(coreMemories) : "",
    longTermMemories: memories ? formatLongTermMemories(memories) : "",
    worldBookActivationContext: wbActivationContext,
    recentBlocks,
    unifiedRecentItems,
  });
}

export async function previewStoryPromptPayload(
  characterId: string,
  history: StoryMessage[],
  options?: { sessionContextExcludedTags?: string },
): Promise<StoryPreviewResult> {
  const character = loadCharacters().find((item) => item.id === characterId);
  if (!character) {
    throw new ChatEngineError(`Character not found: ${characterId}`);
  }
  const { apiConfig, preset, regexes, worldBooks } = resolveStoryConfigs(characterId);
  const effectiveContextExcludedTags = options?.sessionContextExcludedTags?.trim() || DEFAULT_STORY_CONTEXT_EXCLUDED_TAGS;
  const llmMessages = await buildStoryPromptMessages(characterId, history, preset, regexes, worldBooks, effectiveContextExcludedTags);
  return {
    messages: previewMessagesForApi(apiConfig, preset, llmMessages),
    characterName: character.name,
    model: apiConfig.defaultModel,
    presetName: preset?.name || "默认预设",
  };
}

export function rebuildStorySessionRenderCache(characterId: string, sessionId: string, options?: { sessionFoldTags?: string }): StoryMessage[] {
  const { regexSignature, parserVersion } = getStoryRenderSignature(characterId);
  const { regexes, summaryTag } = resolveStoryConfigs(characterId);
  const effectiveFoldTags = options?.sessionFoldTags?.trim() || DEFAULT_STORY_FOLD_TAGS;

  const character = loadCharacters().find((c) => c.id === characterId);
  const userIdentity = resolveUserIdentity(characterId, "story");
  const macroEngine = new MacroEngine(character?.name ?? "", userIdentity?.name ?? "用户");

  const rebuilt = loadStoryMessages(sessionId).map((message) => {
    if (message.role !== "assistant") {
      return {
        ...message,
        renderedContent: message.renderedContent || message.rawContent,
        regexSignature,
        parserVersion,
      };
    }
    const parsed = parseStoryResponse(message.rawContent, regexes, {
      summaryTag,
      foldTags: effectiveFoldTags,
      macroEngine,
      activeTags: ["story"],
    });
    return {
      ...message,
      renderedContent: parsed.renderedText,
      storySummary: parsed.summaryText || message.storySummary,
      regexSignature,
      parserVersion,
    };
  });
  replaceStoryMessages(sessionId, rebuilt);
  return rebuilt;
}
