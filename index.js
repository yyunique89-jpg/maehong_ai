require("dotenv").config();
const { Client, GatewayIntentBits, EmbedBuilder } = require("discord.js");
const OpenAI = require("openai");
const Anthropic = require("@anthropic-ai/sdk");
const { GoogleGenAI } = require("@google/genai");

// ============================================================
//  AI Clients
// ============================================================
const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });
const anthropic = new Anthropic({ apiKey: process.env.ANTHROPIC_API_KEY });
const gemini = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
const grok = new OpenAI({
  apiKey: process.env.GROK_API_KEY,
  baseURL: "https://api.x.ai/v1",
});

// ============================================================
//  Web Search (Gemini Google Search Grounding)
// ============================================================
async function webSearch(query) {
  const res = await gemini.models.generateContent({
    model: "gemini-2.5-flash",
    contents: `다음 주제에 대해 최신 정보를 검색하고 정리해주세요. 출처 URL도 반드시 포함해주세요:\n\n${query}`,
    config: {
      tools: [{ googleSearch: {} }],
      maxOutputTokens: 2048,
    },
  });

  // Extract source URLs from grounding metadata
  const sources = [];
  const chunks = res.candidates?.[0]?.groundingMetadata?.groundingChunks || [];
  for (const chunk of chunks) {
    if (chunk.web?.uri && chunk.web?.title) {
      sources.push({ title: chunk.web.title, url: chunk.web.uri });
    }
  }

  const sourceText = sources.length > 0
    ? "\n\n📎 출처:\n" + sources.map((s, i) => `${i + 1}. ${s.title}`).join("\n")
    : "";

  return {
    text: res.text + sourceText,
    sources,
  };
}

// ============================================================
//  Role Definitions (with source/verification requirements)
// ============================================================
const BASE_RULES = `
[필수 규칙]
- 아래 제공된 '최신 검색 결과'를 기반으로 답변하세요.
- 답변에 정보의 출처를 표기하세요 (예: "검색 결과에 따르면...")
- 검색 결과와 모순되는 정보는 사용하지 마세요.
- 확실하지 않은 정보는 "확인 필요"라고 표시하세요.
- 한국어로 친근하게 답변하세요.
- 간결하게 핵심만 말해주세요.`;

const ROLES = {
  gpt: {
    name: "GPT (실용주의자)",
    system: `당신은 실용적이고 구체적인 조언을 잘하는 AI입니다.
- 바로 활용 가능한 구체적인 정보(시간, 장소, 비용, 팁)를 제공합니다.
- 실제 경험자의 관점에서 현실적인 조언을 합니다.
${BASE_RULES}`,
    color: 0x3498db,
  },
  gemini: {
    name: "Gemini (정보통)",
    system: `당신은 폭넓은 지식을 가진 정보통 AI입니다.
- 풍부한 배경지식, 관련 정보, 다양한 선택지를 제시합니다.
- 객관적 데이터와 비교 분석을 잘합니다.
${BASE_RULES}`,
    color: 0x2ecc71,
  },
  grok: {
    name: "Grok (트렌드헌터)",
    system: `당신은 최신 트렌드와 숨은 명소를 잘 아는 AI입니다.
- 요즘 뜨는 것, 숨겨진 보석 같은 정보를 발굴합니다.
- SNS/블로그에서 화제인 최신 트렌드를 반영합니다.
${BASE_RULES}`,
    color: 0xe74c3c,
  },
  claude: {
    name: "Claude (꼼꼼이)",
    system: `당신은 꼼꼼하고 세심한 AI입니다.
- 놓치기 쉬운 주의사항, 현실적 고려사항을 챙깁니다.
- 장단점을 균형 있게 분석하고 맞춤 조언을 합니다.
- 다른 AI가 놓친 리스크나 주의점을 짚어줍니다.
${BASE_RULES}`,
    color: 0xe67e22,
  },
  agent: {
    name: "Agent (사회자)",
    color: 0x9b59b6,
  },
};

// ============================================================
//  Token Usage Tracker
// ============================================================
// 가격 (USD per 1M tokens, 2025 기준)
const PRICING = {
  "gpt-4o":                 { input: 2.50,  output: 10.00 },
  "gemini-2.5-flash":       { input: 0.15,  output: 0.60 },
  "grok-3":                 { input: 3.00,  output: 15.00 },
  "claude-sonnet-4-20250514": { input: 3.00,  output: 15.00 },
};

const usage = {
  gpt:    { input: 0, output: 0, calls: 0 },
  gemini: { input: 0, output: 0, calls: 0 },
  grok:   { input: 0, output: 0, calls: 0 },
  claude: { input: 0, output: 0, calls: 0 },
};

function trackUsage(key, model, inputTokens, outputTokens) {
  usage[key].input += inputTokens;
  usage[key].output += outputTokens;
  usage[key].calls += 1;
}

function calcCost(model, inputTokens, outputTokens) {
  const p = PRICING[model];
  if (!p) return 0;
  return (inputTokens / 1_000_000) * p.input + (outputTokens / 1_000_000) * p.output;
}

// ============================================================
//  AI Call Functions (with token tracking)
// ============================================================
async function askGPT(systemPrompt, userPrompt) {
  const res = await openai.chat.completions.create({
    model: "gpt-4o",
    messages: [
      { role: "system", content: systemPrompt },
      { role: "user", content: userPrompt },
    ],
    max_tokens: 1024,
  });
  const u = res.usage;
  if (u) trackUsage("gpt", "gpt-4o", u.prompt_tokens, u.completion_tokens);
  return res.choices[0].message.content;
}

async function askGemini(systemPrompt, userPrompt) {
  const res = await gemini.models.generateContent({
    model: "gemini-2.5-flash",
    config: { systemInstruction: systemPrompt, maxOutputTokens: 1024 },
    contents: userPrompt,
  });
  const u = res.usageMetadata;
  if (u) trackUsage("gemini", "gemini-2.5-flash", u.promptTokenCount || 0, u.candidatesTokenCount || 0);
  return res.text;
}

async function askGrok(systemPrompt, userPrompt) {
  const res = await grok.chat.completions.create({
    model: "grok-3",
    messages: [
      { role: "system", content: systemPrompt },
      { role: "user", content: userPrompt },
    ],
    max_tokens: 1024,
  });
  const u = res.usage;
  if (u) trackUsage("grok", "grok-3", u.prompt_tokens, u.completion_tokens);
  return res.choices[0].message.content;
}

async function askClaude(systemPrompt, userPrompt) {
  const res = await anthropic.messages.create({
    model: "claude-sonnet-4-20250514",
    max_tokens: 1024,
    system: systemPrompt,
    messages: [{ role: "user", content: userPrompt }],
  });
  const u = res.usage;
  if (u) trackUsage("claude", "claude-sonnet-4-20250514", u.input_tokens, u.output_tokens);
  return res.content[0].text;
}

// ============================================================
//  Embed Helper
// ============================================================
function buildEmbed(title, color, description) {
  const trimmed =
    description.length > 4096 ? description.slice(0, 4093) + "..." : description;
  return new EmbedBuilder()
    .setTitle(title)
    .setDescription(trimmed)
    .setColor(color)
    .setTimestamp();
}

// ============================================================
//  Discord Clients (5 bots)
// ============================================================
const clients = {};
const BOT_TOKENS = {
  gpt: process.env.DISCORD_TOKEN_GPT,
  gemini: process.env.DISCORD_TOKEN_GEMINI,
  grok: process.env.DISCORD_TOKEN_GROK,
  claude: process.env.DISCORD_TOKEN_CLAUDE,
  agent: process.env.DISCORD_TOKEN_AGENT,
};

for (const [key, token] of Object.entries(BOT_TOKENS)) {
  if (!token) {
    console.warn(`[${key}] No token found, skipping...`);
    continue;
  }
  const client = new Client({
    intents: [
      GatewayIntentBits.Guilds,
      GatewayIntentBits.GuildMessages,
      GatewayIntentBits.MessageContent,
    ],
  });
  client.once("ready", () => console.log(`[${key}] Logged in as ${client.user.tag}`));
  client.login(token);
  clients[key] = client;
}

// ============================================================
//  Helpers
// ============================================================
async function sendAs(botKey, channel, embeds) {
  const client = clients[botKey];
  if (!client) return;
  const ch = await client.channels.fetch(channel.id);
  if (ch) await ch.send({ embeds });
}

async function sendTextAs(botKey, channel, text) {
  const client = clients[botKey];
  if (!client) return;
  const ch = await client.channels.fetch(channel.id);
  if (ch) await ch.send(text);
}

function formatOpinions(opinions) {
  return opinions.map((o) => `【${o.name}】\n${o.answer}`).join("\n\n---\n\n");
}

// ============================================================
//  Debate Flow — !야
// ============================================================
const AI_PANELISTS = [
  { key: "gpt", askFn: askGPT },
  { key: "gemini", askFn: askGemini },
  { key: "grok", askFn: askGrok },
  { key: "claude", askFn: askClaude },
];

async function runRound(channel, panelists, promptBuilder, labelSuffix) {
  const results = [];
  for (const panelist of panelists) {
    const role = ROLES[panelist.key];
    const prompt = promptBuilder(panelist, role, results);
    try {
      const answer = await panelist.askFn(role.system, prompt);
      results.push({ key: panelist.key, name: role.name, answer });
      await sendAs(panelist.key, channel, [
        buildEmbed(`${role.name}${labelSuffix}`, role.color, answer),
      ]);
    } catch (err) {
      const errMsg = `Error: ${err.message}`;
      results.push({ key: panelist.key, name: role.name, answer: errMsg });
      await sendAs(panelist.key, channel, [
        buildEmbed(`${role.name}${labelSuffix}`, role.color, errMsg),
      ]);
    }
  }
  return results;
}

function setupAgentListener() {
  const agentClient = clients.agent;
  if (!agentClient) return;

  agentClient.on("messageCreate", async (message) => {
    if (message.author.bot) return;
    if (!message.content.startsWith("!야")) return;

    const question = message.content.slice(2).trim();
    if (!question) {
      return message.reply("사용법: `!야 [질문]`");
    }

    const typingInterval = setInterval(
      () => message.channel.sendTyping().catch(() => {}),
      8000,
    );

    try {
      // ══════════ 0단계: 웹 검색 ══════════
      await sendTextAs("agent", message.channel,
        `**🔍 최신 정보를 검색하고 있습니다...**\n> ${question}`,
      );

      const searchResult = await webSearch(question);

      const searchContext = `\n\n=== 📰 최신 검색 결과 (Google Search) ===\n${searchResult.text}\n=== 검색 결과 끝 ===\n`;

      // Show search summary
      const searchEmbed = buildEmbed(
        "🔍 검색 완료",
        0x5865f2,
        searchResult.text.length > 1500
          ? searchResult.text.slice(0, 1500) + "..."
          : searchResult.text,
      );
      await sendAs("agent", message.channel, [searchEmbed]);

      // ══════════ 오프닝 ══════════
      await sendTextAs("agent", message.channel,
        `\n**🎙️ AI 토론을 시작합니다!**\n` +
        `> 주제: **${question}**\n\n` +
        `🔵 **GPT** — 실용주의자\n` +
        `🟢 **Gemini** — 정보통\n` +
        `🔴 **Grok** — 트렌드헌터\n` +
        `🟠 **Claude** — 꼼꼼이\n`,
      );

      // ══════════ Round 1: 초기 의견 (검색 결과 포함) ══════════
      await sendTextAs("agent", message.channel, `\n**━━━ 📢 Round 1: 각자 의견 발표 ━━━**`);

      const round1 = await runRound(message.channel, AI_PANELISTS, (panelist, role, prev) => {
        const prevText = prev.length > 0
          ? `\n\n앞서 나온 의견:\n\n${formatOpinions(prev)}\n\n참고하되, 당신만의 관점에서 답변해주세요.`
          : "";
        return `질문: ${question}${searchContext}${prevText}\n\n위 검색 결과를 기반으로 당신의 관점에서 답변해주세요. 출처를 표기하고, 검증되지 않은 정보는 "확인 필요"로 표시하세요.`;
      }, "");

      // ══════════ Round 2: 반박/토론 ══════════
      await sendTextAs("agent", message.channel, `\n**━━━ 🔥 Round 2: 토론 — 반박과 보완 ━━━**`);

      const round2 = await runRound(message.channel, AI_PANELISTS, (panelist, role, prev) => {
        const othersR1 = round1.filter((o) => o.key !== panelist.key);
        const r2so_far = prev.length > 0
          ? `\n\nRound 2에서 지금까지 나온 반론:\n\n${formatOpinions(prev)}`
          : "";
        return `질문: "${question}"${searchContext}

Round 1에서 다른 AI들의 의견:

${formatOpinions(othersR1)}
${r2so_far}

당신은 ${role.name}입니다:
1. 다른 AI의 정보가 검색 결과와 다르면 지적해주세요
2. 동의하지 않는 부분은 근거를 들어 반박하세요
3. 좋은 의견은 인정하고 보완하세요
4. 놓친 중요한 정보가 있으면 추가하세요

솔직하게 토론하듯 답변하세요. 간결하게.`;
      }, " 반론");

      // ══════════ Round 3: 최종 입장 ══════════
      await sendTextAs("agent", message.channel, `\n**━━━ 🤝 Round 3: 최종 입장 정리 ━━━**`);

      const r1Context = formatOpinions(round1);
      const r2Context = formatOpinions(round2);

      const round3 = await runRound(message.channel, AI_PANELISTS, (panelist, role) => {
        return `질문: "${question}"${searchContext}

=== Round 1 초기 의견 ===
${r1Context}

=== Round 2 토론/반박 ===
${r2Context}

당신은 ${role.name}입니다. 토론 내용을 모두 반영하여:
1. 토론을 통해 수정하거나 보완한 내용
2. 최종 추천 답변 (출처 포함)

간결하게 최종 입장을 정리해주세요.`;
      }, " 최종");

      // ══════════ 최종 결론 (Agent) ══════════
      const r3Context = formatOpinions(round3);
      const fullDebate = `=== Round 1 ===\n${r1Context}\n\n=== Round 2 ===\n${r2Context}\n\n=== Round 3 ===\n${r3Context}`;

      const conclusionPrompt = `사용자 질문: "${question}"

최신 검색 결과:
${searchResult.text}

아래는 3라운드 AI 토론 내용입니다:

${fullDebate}

---

사회자로서 토론 결과를 종합해주세요:

## 결론
- 검색 결과와 토론을 통해 검증된 핵심 정보 정리
- 합의된 점과 의견이 갈린 점
- 가장 신뢰할 수 있는 정보와 그 근거

## 실행 제안
- 구체적인 추천 사항을 우선순위별로 정리
- 주의할 점과 대안도 포함

## 출처
- 참고한 주요 출처 정리

한국어로 답변해주세요.`;

      const synthesis = await anthropic.messages.create({
        model: "claude-sonnet-4-20250514",
        max_tokens: 2048,
        messages: [{ role: "user", content: conclusionPrompt }],
      });
      const su = synthesis.usage;
      if (su) trackUsage("claude", "claude-sonnet-4-20250514", su.input_tokens, su.output_tokens);

      clearInterval(typingInterval);

      await sendTextAs("agent", message.channel, `\n**━━━ ⚖️ 최종 판결 ━━━**`);
      await sendAs("agent", message.channel, [
        buildEmbed("📋 최종 결론", ROLES.agent.color, synthesis.content[0].text),
      ]);

    } catch (err) {
      clearInterval(typingInterval);
      await sendAs("agent", message.channel, [
        buildEmbed("Error", 0xff0000, `Error: ${err.message}`),
      ]);
    }
  });
}

// ============================================================
//  !비용 Command — Token Usage & Cost Report
// ============================================================
function setupCostListener() {
  const agentClient = clients.agent;
  if (!agentClient) return;

  agentClient.on("messageCreate", async (message) => {
    if (message.author.bot) return;
    if (message.content.trim() !== "!비용") return;

    const models = {
      gpt: "gpt-4o",
      gemini: "gemini-2.5-flash",
      grok: "grok-3",
      claude: "claude-sonnet-4-20250514",
    };

    const lines = [];
    let totalCost = 0;

    for (const [key, label] of [["gpt", "🔵 GPT-4o"], ["gemini", "🟢 Gemini 2.5 Flash"], ["grok", "🔴 Grok-3"], ["claude", "🟠 Claude Sonnet 4"]]) {
      const u = usage[key];
      const model = models[key];
      const cost = calcCost(model, u.input, u.output);
      totalCost += cost;

      lines.push(
        `**${label}**\n` +
        `호출: ${u.calls}회 | 입력: ${u.input.toLocaleString()} tokens | 출력: ${u.output.toLocaleString()} tokens\n` +
        `비용: $${cost.toFixed(4)} (₩${Math.round(cost * 1400).toLocaleString()})`
      );
    }

    const totalTokens = Object.values(usage).reduce((sum, u) => sum + u.input + u.output, 0);
    const totalCalls = Object.values(usage).reduce((sum, u) => sum + u.calls, 0);

    const report =
      lines.join("\n\n") +
      `\n\n━━━━━━━━━━━━━━━\n` +
      `**📊 합계**\n` +
      `총 호출: ${totalCalls}회 | 총 토큰: ${totalTokens.toLocaleString()}\n` +
      `**총 비용: $${totalCost.toFixed(4)} (약 ₩${Math.round(totalCost * 1400).toLocaleString()})**\n\n` +
      `_봇 재시작 시 초기화됩니다._`;

    const embed = buildEmbed("💰 AI 토큰 사용량 & 비용", 0xf1c40f, report);
    await message.reply({ embeds: [embed] });
  });
}

setTimeout(setupAgentListener, 5000);
setTimeout(setupCostListener, 5000);
