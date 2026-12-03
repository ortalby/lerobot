import Anthropic from "@anthropic-ai/sdk";
import { WORD_BANK } from "./word_bank.js";

const MODEL = "claude-opus-5-5";
const STORE_KEY = "neta.apiKey";
const STORE_PROMPT = "neta.systemPrompt";

const ENERGY = {
  1: { label: "אדום – עייפה", note: "רמה 1 – בלי כוח" },
  2: { label: "צהוב – בסדר", note: "רמה 2 – כוח בינוני" },
  3: { label: "ירוק – יש כוח", note: "רמה 3 – יש כוח" },
};

// Short words defined in the system prompt that she can say at any moment.
const SHORTCUTS = ["תפריט", "עייפה", "עוד", "קל", "לאט", "שוב", "ביי"];

// ─── Local storage (only on this device) ──────────────────────────────────────

function load(key) {
  try {
    return localStorage.getItem(key) || "";
  } catch {
    return "";
  }
}

function save(key, value) {
  try {
    if (value) localStorage.setItem(key, value);
    else localStorage.removeItem(key);
    return true;
  } catch {
    return false;
  }
}

// ─── State ────────────────────────────────────────────────────────────────────

const state = {
  messages: [], // full API history, including hidden turns
  view: [], // what is shown on screen: {role, text}
  energy: 2,
  category: Object.keys(WORD_BANK)[0],
  sentContext: "", // last session-context note sent to the model
  turns: 0,
  active: false,
  busy: false,
};

const $ = (id) => document.getElementById(id);

// ─── Session context the model receives as a system message ──────────────────

function contextNote() {
  const data = WORD_BANK[state.category];
  const now = new Date();
  const day = now.toLocaleDateString("he-IL", { weekday: "long" });
  const time = now.toLocaleTimeString("he-IL", { hour: "2-digit", minute: "2-digit" });
  return [
    "מצב השיחה לפי הממשק:",
    `שעה מקומית: ${time}, ${day}.`,
    `רמת מאמץ שנבחרה: ${ENERGY[state.energy].note}.`,
    `נושא מילים יומיומיות לתרגול: ${state.category}.`,
    `מילים מהנושא: ${data.words.join(", ")}.`,
    `משפטים מהנושא: ${data.sentences.join(" | ")}.`,
    "כשמתרגלות עברית, העדיפי את המילים והמשפטים מהנושא הזה, בלשון נקבה ובחיבור לחיים שלה.",
  ].join("\n");
}

// The context is sent again only when it changed, so the history stays append-only.
function withContext() {
  const note = contextNote();
  const key = `${state.energy}|${state.category}`;
  if (state.sentContext !== key) {
    state.messages.push({ role: "system", content: note });
    state.sentContext = key;
  }
}

// ─── Claude call ─────────────────────────────────────────────────────────────

function client() {
  return new Anthropic({ apiKey: load(STORE_KEY), dangerouslyAllowBrowser: true });
}

async function ask(bubble) {
  const anthropic = client();
  const system = load(STORE_PROMPT);
  let shown = "";

  // A server-side web search can pause the turn; resend to let it continue.
  for (;;) {
    const stream = anthropic.messages.stream({
      model: MODEL,
      max_tokens: 16000,
      system,
      output_config: { effort: "medium" },
      cache_control: { type: "ephemeral" },
      tools: [
        {
          type: "web_search_20260209",
          name: "web_search",
          max_uses: 3,
          user_location: {
            type: "approximate",
            timezone: Intl.DateTimeFormat().resolvedOptions().timeZone,
          },
        },
      ],
      messages: state.messages,
    });
    stream.on("text", (delta) => {
      shown += delta;
      bubble.textContent = shown;
      scrollChat();
    });
    const message = await stream.finalMessage();
    state.messages.push({ role: "assistant", content: message.content });

    if (message.stop_reason === "pause_turn") continue;
    if (message.stop_reason === "refusal") {
      throw new Error("refusal");
    }
    return shown;
  }
}

function errorText(err) {
  if (err instanceof Anthropic.AuthenticationError) return "מפתח ה-API לא תקין. צריך לבדוק אותו בהגדרות.";
  if (err instanceof Anthropic.PermissionDeniedError) return "למפתח הזה אין הרשאה למודל או לחיפוש ברשת.";
  if (err instanceof Anthropic.RateLimitError) return "יותר מדי בקשות כרגע. נסי שוב בעוד דקה.";
  if (err instanceof Anthropic.BadRequestError) return `הבקשה נדחתה: ${err.message}`;
  if (err instanceof Anthropic.APIStatusError) return `שגיאה מהשרת (${err.status}). נסי שוב.`;
  if (err instanceof Anthropic.APIConnectionError) return "אין חיבור לאינטרנט או לשרת. נסי שוב.";
  if (err && err.message === "refusal") return "המודל לא ענה על ההודעה הזו.";
  return `שגיאה: ${err && err.message ? err.message : err}`;
}

// ─── Turn handling ───────────────────────────────────────────────────────────

async function turn(userText, { hidden = false } = {}) {
  if (state.busy) return;
  state.busy = true;
  setBusy(true);

  const before = state.messages.length;
  const sentBefore = state.sentContext;
  state.messages.push({ role: "user", content: userText });
  withContext();
  if (!hidden) addBubble("user", userText);
  const bubble = addBubble("assistant", "");
  bubble.classList.add("thinking");
  bubble.textContent = "…";

  try {
    await ask(bubble);
    bubble.classList.remove("thinking");
    state.turns += 1;
  } catch (err) {
    // Roll the history back so the next attempt starts from a valid conversation.
    state.messages.length = before;
    state.sentContext = sentBefore;
    bubble.classList.remove("thinking");
    bubble.classList.add("error");
    bubble.textContent = errorText(err);
  } finally {
    state.busy = false;
    setBusy(false);
    renderStatus();
  }
}

function startSession() {
  if (!load(STORE_KEY) || !load(STORE_PROMPT)) {
    openSettings();
    return;
  }
  state.messages = [];
  state.sentContext = "";
  state.turns = 0;
  state.active = true;
  $("chat").innerHTML = "";
  renderStatus();
  turn("שלום", { hidden: true });
}

function send(text) {
  const value = text.trim();
  if (!value || !state.active) return;
  $("input").value = "";
  turn(value);
}

// ─── Rendering ───────────────────────────────────────────────────────────────

function addBubble(role, text) {
  const div = document.createElement("div");
  div.className = `bubble ${role}`;
  div.textContent = text;
  $("chat").appendChild(div);
  scrollChat();
  return div;
}

function scrollChat() {
  const chat = $("chat");
  chat.scrollTop = chat.scrollHeight;
}

function setBusy(busy) {
  for (const el of document.querySelectorAll("[data-needs-session]")) {
    el.disabled = busy || !state.active;
  }
}

function renderStatus() {
  $("status").textContent = state.active
    ? `פניות: ${state.turns} · ${ENERGY[state.energy].label} · נושא: ${state.category}`
    : "לחצי על התחלת שיחה";
  setBusy(state.busy);
}

function renderWordBank() {
  const data = WORD_BANK[state.category];
  const box = $("wordbank");
  box.innerHTML = "";
  const title = document.createElement("h3");
  title.textContent = `${data.emoji} ${state.category}`;
  box.appendChild(title);
  const words = document.createElement("div");
  words.className = "chips";
  for (const w of data.words) {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = w;
    words.appendChild(chip);
  }
  box.appendChild(words);
  const sTitle = document.createElement("h4");
  sTitle.textContent = "משפטים";
  box.appendChild(sTitle);
  const list = document.createElement("ul");
  for (const s of data.sentences) {
    const li = document.createElement("li");
    li.textContent = s;
    list.appendChild(li);
  }
  box.appendChild(list);
}

// ─── Settings ────────────────────────────────────────────────────────────────

function openSettings() {
  $("key").value = load(STORE_KEY);
  $("prompt").value = load(STORE_PROMPT);
  $("settings-msg").textContent = "";
  $("settings").showModal();
}

function saveSettings(e) {
  e.preventDefault();
  const key = $("key").value.trim();
  const prompt = $("prompt").value.trim();
  if (!key || !prompt) {
    $("settings-msg").textContent = "צריך גם מפתח וגם פרומפט.";
    return;
  }
  if (!save(STORE_KEY, key) || !save(STORE_PROMPT, prompt)) {
    $("settings-msg").textContent = "הדפדפן לא מאפשר לשמור. בדקי שזה לא חלון גלישה בסתר.";
    return;
  }
  $("settings").close();
}

function clearSettings() {
  save(STORE_KEY, "");
  save(STORE_PROMPT, "");
  $("key").value = "";
  $("prompt").value = "";
  $("settings-msg").textContent = "המפתח והפרומפט נמחקו מהמכשיר הזה.";
}

async function loadPromptFile(e) {
  const file = e.target.files[0];
  if (!file) return;
  $("prompt").value = await file.text();
}

// ─── Wiring ──────────────────────────────────────────────────────────────────

function init() {
  const select = $("category");
  for (const name of Object.keys(WORD_BANK)) {
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = `${WORD_BANK[name].emoji} ${name}`;
    select.appendChild(opt);
  }
  select.value = state.category;
  select.addEventListener("change", () => {
    state.category = select.value;
    renderWordBank();
    renderStatus();
  });

  for (const btn of document.querySelectorAll("[data-energy]")) {
    btn.addEventListener("click", () => {
      state.energy = Number(btn.dataset.energy);
      for (const b of document.querySelectorAll("[data-energy]")) {
        b.setAttribute("aria-pressed", String(b === btn));
      }
      renderStatus();
    });
  }

  const shortcuts = $("shortcuts");
  for (const word of SHORTCUTS) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = word;
    b.dataset.needsSession = "";
    b.addEventListener("click", () => send(word));
    shortcuts.appendChild(b);
  }

  $("switch-category").addEventListener("click", () =>
    send(`בואי נדבר על ${state.category}`)
  );
  $("start").addEventListener("click", startSession);
  $("composer").addEventListener("submit", (e) => {
    e.preventDefault();
    send($("input").value);
  });
  $("input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send($("input").value);
    }
  });
  $("open-settings").addEventListener("click", openSettings);
  $("settings-form").addEventListener("submit", saveSettings);
  $("clear-settings").addEventListener("click", clearSettings);
  $("close-settings").addEventListener("click", () => $("settings").close());
  $("prompt-file").addEventListener("change", loadPromptFile);

  renderWordBank();
  renderStatus();
  if (!load(STORE_KEY) || !load(STORE_PROMPT)) openSettings();
}

init();
