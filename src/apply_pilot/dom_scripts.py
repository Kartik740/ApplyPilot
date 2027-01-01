"""Self-contained JavaScript IIFEs for deterministic form inspection, batch filling, and safe navigation."""

from __future__ import annotations

import json
import re

TERMINAL_SUBMIT_EXACT_RE = re.compile(
    r"^(submit|submit application|send application|complete application|confirm\s*&\s*apply|finish\s*&\s*apply)$",
    re.IGNORECASE,
)
TERMINAL_SUBMIT_PHRASE_RE = re.compile(
    r"(submit application|send application|complete application|confirm\s*&\s*apply|finish\s*&\s*apply)",
    re.IGNORECASE,
)


def is_terminal_submit_label(text: str) -> bool:
    """Return True if a button label indicates terminal application submission."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return False
    return bool(TERMINAL_SUBMIT_EXACT_RE.match(clean) or TERMINAL_SUBMIT_PHRASE_RE.search(clean))


def truncate_json_payload(data: dict, max_chars: int = 5500) -> str:
    """Serialize a structured dict to compact JSON strictly within `max_chars`."""
    serialized = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    if len(serialized) <= max_chars:
        return serialized

    trimmed = dict(data)
    # Trim JD snippet first, then options, then fields from the tail.
    if isinstance(trimmed.get("jd_snippet"), str) and len(trimmed["jd_snippet"]) > 300:
        trimmed["jd_snippet"] = trimmed["jd_snippet"][:300] + "...[truncated]"
        trimmed["truncated"] = True
        serialized = json.dumps(trimmed, ensure_ascii=False, separators=(",", ":"))
        if len(serialized) <= max_chars:
            return serialized

    if isinstance(trimmed.get("fields"), list):
        fields_copy = [dict(f) for f in trimmed["fields"]]
        for field in fields_copy:
            if isinstance(field.get("options"), list) and len(field["options"]) > 8:
                field["options"] = field["options"][:8] + ["...[truncated]"]
        trimmed["fields"] = fields_copy
        trimmed["truncated"] = True
        serialized = json.dumps(trimmed, ensure_ascii=False, separators=(",", ":"))
        if len(serialized) <= max_chars:
            return serialized

        while fields_copy and len(serialized) > max_chars:
            fields_copy.pop()
            trimmed["fields"] = fields_copy
            trimmed["omitted_fields"] = trimmed.get("omitted_fields", 0) + 1
            serialized = json.dumps(trimmed, ensure_ascii=False, separators=(",", ":"))
        if len(serialized) <= max_chars:
            return serialized

    # Final hard-cap fallback (always valid JSON <= max_chars when max_chars >= 64).
    minimal = {
        "url": str(data.get("url", ""))[:200],
        "active_stage": str(data.get("active_stage", ""))[:100],
        "truncated": True,
        "note": "Page payload exceeded max_chars; narrow inspection or query specific elements.",
    }
    raw = json.dumps(minimal, ensure_ascii=False, separators=(",", ":"))
    return raw[:max_chars] if len(raw) > max_chars else raw


def build_inspect_form_js(*, include_jd: bool = False, max_chars: int = 5500) -> str:
    """Build a read-only JS IIFE returning compact form, button, error, stepper, and optional JD metadata."""
    include_jd_json = json.dumps(bool(include_jd))
    max_chars_json = json.dumps(int(max(256, max_chars)))

    return rf"""
(() => {{
  const INCLUDE_JD = {include_jd_json};
  const MAX_CHARS = {max_chars_json};
  let nextIdx = 1;

  const isVisible = (el) => {{
    if (!el || !el.getClientRects) return false;
    const style = window.getComputedStyle(el);
    if (!style || style.display === "none" || style.visibility === "hidden" || parseFloat(style.opacity || "1") === 0) {{
      return false;
    }}
    return el.getClientRects().length > 0;
  }};

  const cleanText = (s) => (s || "").replace(/\s+/g, " ").trim();

  const docs = [document];
  for (const frame of Array.from(document.querySelectorAll("iframe"))) {{
    try {{
      if (frame.contentDocument) docs.push(frame.contentDocument);
    }} catch (_) {{}}
  }}

  const uniqueInDoc = (doc, sel) => {{
    try {{
      return doc.querySelectorAll(sel).length === 1;
    }} catch (_) {{
      return false;
    }}
  }};

  const cssEsc = (s) => (window.CSS && CSS.escape) ? CSS.escape(s) : s.replace(/([^a-zA-Z0-9_-])/g, "\\$1");

  const getSelector = (doc, el) => {{
    if (el.id) {{
      const sel = "#" + cssEsc(el.id);
      if (uniqueInDoc(doc, sel)) return sel;
    }}
    const name = el.getAttribute("name");
    if (name && el.type !== "radio" && el.type !== "checkbox") {{
      const sel = `${{el.tagName.toLowerCase()}}[name="${{name.replace(/"/g, '\\"')}}"]`;
      if (uniqueInDoc(doc, sel)) return sel;
    }}
    const existing = el.getAttribute("data-ap-idx");
    if (existing) return `[data-ap-idx="${{existing}}"]`;
    const assigned = String(nextIdx++);
    el.setAttribute("data-ap-idx", assigned);
    return `[data-ap-idx="${{assigned}}"]`;
  }};

  const getLabel = (doc, el) => {{
    if (el.id) {{
      const lbl = doc.querySelector(`label[for="${{el.id.replace(/"/g, '\\"')}}"]`);
      if (lbl && cleanText(lbl.innerText || lbl.textContent)) {{
        return cleanText(lbl.innerText || lbl.textContent).slice(0, 140);
      }}
    }}
    const ariaLabel = el.getAttribute("aria-label");
    if (ariaLabel && cleanText(ariaLabel)) return cleanText(ariaLabel).slice(0, 140);
    const labelledBy = el.getAttribute("aria-labelledby");
    if (labelledBy) {{
      const parts = labelledBy.split(/\s+/).map((id) => {{
        const ref = doc.getElementById(id);
        return ref ? cleanText(ref.innerText || ref.textContent) : "";
      }}).filter(Boolean);
      if (parts.length) return parts.join(" ").slice(0, 140);
    }}
    const wrapping = el.closest("label");
    if (wrapping && cleanText(wrapping.innerText || wrapping.textContent)) {{
      return cleanText(wrapping.innerText || wrapping.textContent).slice(0, 140);
    }}
    const fs = el.closest("fieldset");
    if (fs) {{
      const leg = fs.querySelector("legend");
      if (leg && cleanText(leg.innerText || leg.textContent)) {{
        return cleanText(leg.innerText || leg.textContent).slice(0, 140);
      }}
    }}
    const placeholder = el.getAttribute("placeholder");
    if (placeholder && cleanText(placeholder)) return cleanText(placeholder).slice(0, 140);
    return el.getAttribute("name") || el.id || "";
  }};

  const submitExact = /^(submit|submit application|send application|complete application|confirm\s*&\s*apply|finish\s*&\s*apply)$/i;
  const submitPhrase = /(submit application|send application|complete application|confirm\s*&\s*apply|finish\s*&\s*apply)/i;
  const navExact = /^(next|continue|save and continue|save\s*&\s*continue|proceed|review|review application|review\s*&\s*submit|apply for this job|start application)$/i;
  const navPhrase = /(save and continue|save\s*&\s*continue|review application|review\s*&\s*submit|apply for this job|start application)/i;

  const fields = [];
  const seenRadioNames = new Set();
  const navButtons = [];
  const visibleErrors = [];
  let activeStage = "";
  const remainingStages = [];

  for (const doc of docs) {{
    // 1. Stepper status
    const activeStep = doc.querySelector('[aria-current="step"], .step-pill.active, [class*="step"][class*="active"]');
    if (activeStep) {{
      if (!activeStage) activeStage = cleanText(activeStep.innerText || activeStep.textContent).slice(0, 80);
      if (activeStep.parentElement) {{
        const siblings = Array.from(activeStep.parentElement.children);
        const idx = siblings.indexOf(activeStep);
        if (idx >= 0) {{
          for (let i = idx + 1; i < siblings.length; i++) {{
            const sib = siblings[i];
            if (!isVisible(sib)) continue;
            const cls = (sib.className || "").toString().toLowerCase();
            if (cls.includes("done") || cls.includes("complete")) continue;
            const t = cleanText(sib.innerText || sib.textContent);
            if (t && t.length <= 60) remainingStages.push(t);
          }}
        }}
      }}
    }}

    // 2. Visible validation errors
    const alerts = Array.from(doc.querySelectorAll('[role="alert"], .error, .field-error, .error-banner'));
    for (const el of alerts) {{
      if (!isVisible(el)) continue;
      const t = cleanText(el.innerText || el.textContent);
      if (t) visibleErrors.push(t.slice(0, 180));
    }}

    // 3. Interactive form fields
    const controls = Array.from(doc.querySelectorAll('input, textarea, select, [role="combobox"]'));
    for (const el of controls) {{
      if (!isVisible(el)) continue;
      const tag = el.tagName.toLowerCase();
      const inputType = (el.getAttribute("type") || "").toLowerCase();
      if (tag === "input" && ["hidden", "submit", "button", "reset", "image"].includes(inputType)) continue;
      if (el.disabled) continue;

      const role = (el.getAttribute("role") || "").toLowerCase();
      if (tag === "input" && inputType === "radio") {{
        const rName = el.getAttribute("name");
        if (rName) {{
          if (seenRadioNames.has(rName)) continue;
          seenRadioNames.add(rName);
          const group = Array.from(doc.querySelectorAll(`input[type="radio"][name="${{rName.replace(/"/g, '\\"')}}"]`)).filter(isVisible);
          const options = group.slice(0, 20).map((r) => {{
            const rl = getLabel(doc, r);
            return rl && rl !== r.value ? rl : (r.value || "");
          }}).filter(Boolean);
          const checked = group.find((r) => r.checked);
          let groupLabel = rName;
          const rg = el.closest('[role="radiogroup"], fieldset');
          if (rg) {{
            const aria = rg.getAttribute("aria-label");
            const leg = rg.querySelector("legend");
            groupLabel = cleanText(aria || (leg ? leg.innerText : "") || rName).slice(0, 140);
          }}
          fields.push({{
            selector: `input[type="radio"][name="${{rName.replace(/"/g, '\\"')}}"]`,
            label: groupLabel,
            kind: "radio",
            required: group.some((r) => r.required || r.getAttribute("aria-required") === "true"),
            current_value: checked ? (checked.value || getLabel(doc, checked)) : "",
            options,
          }});
          continue;
        }}
      }}

      let kind = "text";
      if (role === "combobox" || el.getAttribute("aria-haspopup") === "listbox") kind = "combobox";
      else if (tag === "textarea") kind = "textarea";
      else if (tag === "select") kind = "select";
      else if (["email", "tel", "url", "number", "date", "checkbox", "radio", "file"].includes(inputType)) kind = inputType;

      let currentValue = "";
      if (kind === "checkbox") currentValue = el.checked ? "true" : "false";
      else if (kind === "file") currentValue = (el.files && el.files.length > 0) ? el.files[0].name : "";
      else if (kind === "select") {{
        const opt = el.options && el.selectedIndex >= 0 ? el.options[el.selectedIndex] : null;
        currentValue = opt ? cleanText(opt.textContent || opt.value) : (el.value || "");
      }} else {{
        currentValue = String(el.value || "").slice(0, 120);
      }}

      const entry = {{
        selector: getSelector(doc, el),
        label: getLabel(doc, el),
        kind,
        required: Boolean(el.required || el.getAttribute("aria-required") === "true"),
        current_value: currentValue,
      }};

      if (kind === "select") {{
        entry.options = Array.from(el.options || []).slice(0, 25).map((o) => cleanText(o.textContent || o.value)).filter(Boolean);
      }} else if (kind === "combobox") {{
        const ctrlId = el.getAttribute("aria-controls");
        if (ctrlId) {{
          const lb = doc.getElementById(ctrlId);
          if (lb && isVisible(lb)) {{
            entry.options = Array.from(lb.querySelectorAll('[role="option"], li')).slice(0, 25).map((o) => cleanText(o.innerText || o.textContent)).filter(Boolean);
          }}
        }}
      }}
      fields.push(entry);
    }}

    // 4. Navigation & action buttons
    const btns = Array.from(doc.querySelectorAll('button, input[type="submit"], input[type="button"], a[role="button"], [role="button"]'));
    for (const btn of btns) {{
      if (!isVisible(btn) || btn.disabled) continue;
      if (btn.getAttribute("aria-disabled") === "true") continue;
      const text = cleanText(btn.innerText || btn.textContent || btn.value || btn.getAttribute("aria-label"));
      if (!text) continue;
      let classification = "other";
      if (submitExact.test(text) || submitPhrase.test(text)) classification = "terminal_submit";
      else if (navExact.test(text) || navPhrase.test(text)) classification = "safe_nav";
      navButtons.push({{
        text: text.slice(0, 80),
        selector: getSelector(doc, btn),
        classification,
      }});
    }}
  }}

  const payload = {{
    url: location.href,
    title: document.title,
    active_stage: activeStage,
    remaining_stages: Array.from(new Set(remainingStages)),
    visible_errors: Array.from(new Set(visibleErrors)).slice(0, 10),
    navigation_buttons: navButtons.slice(0, 15),
    fields: fields.slice(0, 40),
  }};

  if (INCLUDE_JD || fields.length === 0) {{
    payload.jd_snippet = cleanText(document.body ? document.body.innerText : "").slice(0, 1800);
  }}

  const str = JSON.stringify(payload);
  if (str.length <= MAX_CHARS) return payload;
  if (payload.jd_snippet) payload.jd_snippet = payload.jd_snippet.slice(0, 400) + "...";
  payload.truncated = true;
  return payload;
}})()
""".strip()


def build_fill_fields_js(entries: list[dict[str, str | bool]]) -> str:
    """Build an async JS IIFE that batch-fills controlled inputs, selects, radios, checkboxes, and comboboxes."""
    entries_json = json.dumps(entries, ensure_ascii=False)
    return rf"""
(async () => {{
  const ENTRIES = {entries_json};
  const clean = (s) => String(s == null ? "" : s).replace(/\s+/g, " ").trim();
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  const docs = [document];
  for (const frame of Array.from(document.querySelectorAll("iframe"))) {{
    try {{
      if (frame.contentDocument) docs.push(frame.contentDocument);
    }} catch (_) {{}}
  }}

  const findEl = (sel) => {{
    for (const doc of docs) {{
      try {{
        const el = doc.querySelector(sel);
        if (el) return {{ doc, el }};
      }} catch (_) {{}}
    }}
    return null;
  }};

  const findAll = (sel) => {{
    for (const doc of docs) {{
      try {{
        const list = Array.from(doc.querySelectorAll(sel));
        if (list.length) return {{ doc, list }};
      }} catch (_) {{}}
    }}
    return null;
  }};

  const setNativeValue = (el, val) => {{
    const tag = el.tagName.toLowerCase();
    const proto = tag === "textarea"
      ? window.HTMLTextAreaElement.prototype
      : tag === "select"
        ? window.HTMLSelectElement.prototype
        : window.HTMLInputElement.prototype;
    const desc = Object.getOwnPropertyDescriptor(proto, "value");
    if (desc && desc.set) desc.set.call(el, val);
    else el.value = val;
    el.dispatchEvent(new Event("input", {{ bubbles: true }}));
    el.dispatchEvent(new Event("change", {{ bubbles: true }}));
    el.dispatchEvent(new Event("blur", {{ bubbles: true }}));
  }};

  const filled = [];
  const alreadyMatched = [];
  const failed = [];

  for (const item of ENTRIES) {{
    const sel = String(item.selector || "").trim();
    const rawVal = item.value;
    const strVal = clean(rawVal);
    if (!sel) {{
      failed.push({{ selector: sel, reason: "empty selector" }});
      continue;
    }}

    const found = findEl(sel);
    if (!found) {{
      failed.push({{ selector: sel, reason: "element not found" }});
      continue;
    }}
    const {{ doc, el }} = found;
    const tag = el.tagName.toLowerCase();
    const inputType = (el.getAttribute("type") || "").toLowerCase();
    const role = (el.getAttribute("role") || "").toLowerCase();
    const requestedKind = String(item.kind || "auto").toLowerCase();
    const kind = requestedKind !== "auto"
      ? requestedKind
      : (role === "combobox" || el.getAttribute("aria-haspopup") === "listbox")
        ? "combobox"
        : tag === "textarea"
          ? "textarea"
          : tag === "select"
            ? "select"
            : inputType || "text";

    try {{
      if (kind === "file") {{
        failed.push({{ selector: sel, reason: "Use upload_file(selector, path) for file inputs" }});
        continue;
      }}

      if (kind === "checkbox") {{
        const desired = rawVal === true || ["true", "yes", "1", "checked", "on"].includes(strVal.toLowerCase());
        if (Boolean(el.checked) === desired) {{
          alreadyMatched.push({{ selector: sel, value: String(desired) }});
        }} else {{
          el.scrollIntoView({{ block: "center" }});
          el.click();
          el.dispatchEvent(new Event("change", {{ bubbles: true }}));
          filled.push({{ selector: sel, value: String(Boolean(el.checked)) }});
        }}
        continue;
      }}

      if (kind === "radio") {{
        const groupRes = findAll(sel);
        const radios = groupRes ? groupRes.list : [el];
        const targetLower = strVal.toLowerCase();
        const match = radios.find((r) => {{
          const rv = clean(r.value).toLowerCase();
          let rl = "";
          if (r.id) {{
            const lb = doc.querySelector(`label[for="${{r.id.replace(/"/g, '\\"')}}"]`);
            if (lb) rl = clean(lb.innerText || lb.textContent).toLowerCase();
          }}
          if (!rl) {{
            const wrap = r.closest("label");
            if (wrap) rl = clean(wrap.innerText || wrap.textContent).toLowerCase();
          }}
          return rv === targetLower || rl === targetLower || (targetLower && (rv.includes(targetLower) || rl.includes(targetLower)));
        }});
        if (!match) {{
          failed.push({{ selector: sel, reason: `no radio option matching '${{strVal}}'` }});
          continue;
        }}
        if (match.checked) {{
          alreadyMatched.push({{ selector: sel, value: strVal }});
        }} else {{
          match.scrollIntoView({{ block: "center" }});
          match.click();
          match.dispatchEvent(new Event("change", {{ bubbles: true }}));
          filled.push({{ selector: sel, value: match.value || strVal }});
        }}
        continue;
      }}

      if (kind === "select") {{
        const opts = Array.from(el.options || []);
        const targetLower = strVal.toLowerCase();
        const match = opts.find((o) => clean(o.value).toLowerCase() === targetLower)
          || opts.find((o) => clean(o.textContent).toLowerCase() === targetLower)
          || opts.find((o) => clean(o.textContent).toLowerCase().includes(targetLower) || clean(o.value).toLowerCase().includes(targetLower));
        if (!match) {{
          failed.push({{ selector: sel, reason: `no <select> option matching '${{strVal}}'` }});
          continue;
        }}
        if (el.value === match.value) {{
          alreadyMatched.push({{ selector: sel, value: clean(match.textContent || match.value) }});
        }} else {{
          setNativeValue(el, match.value);
          filled.push({{ selector: sel, value: clean(match.textContent || match.value) }});
        }}
        continue;
      }}

      if (kind === "combobox") {{
        const current = clean(el.value || el.textContent);
        if (current && current.toLowerCase() === strVal.toLowerCase()) {{
          alreadyMatched.push({{ selector: sel, value: current }});
          continue;
        }}
        el.scrollIntoView({{ block: "center" }});
        el.focus();
        el.click();
        if (tag === "input" || tag === "textarea") {{
          setNativeValue(el, strVal);
        }}
        await sleep(250);

        const ctrlId = el.getAttribute("aria-controls");
        const scope = (ctrlId && doc.getElementById(ctrlId)) || doc;
        const optCandidates = Array.from(scope.querySelectorAll('[role="option"], [role="listbox"] li, .combobox-option')).filter((o) => {{
          const st = window.getComputedStyle(o);
          return st && st.display !== "none" && st.visibility !== "hidden" && o.getClientRects().length > 0;
        }});
        const targetLower = strVal.toLowerCase();
        const chosen = optCandidates.find((o) => clean(o.innerText || o.textContent).toLowerCase() === targetLower)
          || optCandidates.find((o) => clean(o.innerText || o.textContent).toLowerCase().includes(targetLower));
        if (!chosen) {{
          failed.push({{ selector: sel, reason: "needs_manual_or_custom_click" }});
          continue;
        }}
        chosen.dispatchEvent(new MouseEvent("mousedown", {{ bubbles: true, cancelable: true }}));
        chosen.click();
        await sleep(100);
        filled.push({{ selector: sel, value: clean(chosen.innerText || chosen.textContent) }});
        continue;
      }}

      // Standard text/email/tel/url/date/textarea
      const existingVal = String(el.value || "");
      if (clean(existingVal) === strVal && strVal !== "") {{
        alreadyMatched.push({{ selector: sel, value: strVal }});
      }} else {{
        el.scrollIntoView({{ block: "center" }});
        el.focus();
        setNativeValue(el, String(rawVal == null ? "" : rawVal));
        filled.push({{ selector: sel, value: strVal.slice(0, 120) }});
      }}
    }} catch (err) {{
      failed.push({{ selector: sel, reason: String(err && err.message ? err.message : err) }});
    }}
  }}

  return {{ filled, already_matched: alreadyMatched, failed }};
}})()
""".strip()


def build_click_nav_js(button_text: str, selector: str | None = None) -> str:
    """Build an async JS IIFE that refuses terminal Submit buttons and clicks safe nav buttons."""
    text_json = json.dumps((button_text or "").strip())
    sel_json = json.dumps((selector or "").strip())
    return rf"""
(async () => {{
  const TARGET_TEXT = {text_json}.toLowerCase();
  const TARGET_SEL = {sel_json};
  const clean = (s) => (s || "").replace(/\s+/g, " ").trim();
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  const submitExact = /^(submit|submit application|send application|complete application|confirm\s*&\s*apply|finish\s*&\s*apply)$/i;
  const submitPhrase = /(submit application|send application|complete application|confirm\s*&\s*apply|finish\s*&\s*apply)/i;

  const isVisible = (el) => {{
    if (!el || el.disabled) return false;
    if ((el.getAttribute && el.getAttribute("aria-disabled")) === "true") return false;
    const st = window.getComputedStyle(el);
    if (!st || st.display === "none" || st.visibility === "hidden" || parseFloat(st.opacity || "1") === 0) return false;
    return el.getClientRects().length > 0;
  }};

  const labelOf = (el) => clean(el.innerText || el.textContent || el.value || el.getAttribute("aria-label"));

  const docs = [document];
  for (const frame of Array.from(document.querySelectorAll("iframe"))) {{
    try {{
      if (frame.contentDocument) docs.push(frame.contentDocument);
    }} catch (_) {{}}
  }}

  let target = null;
  if (TARGET_SEL) {{
    for (const doc of docs) {{
      try {{
        const el = doc.querySelector(TARGET_SEL);
        if (el && isVisible(el)) {{ target = el; break; }}
      }} catch (_) {{}}
    }}
  }}
  if (!target && TARGET_TEXT) {{
    for (const doc of docs) {{
      const candidates = Array.from(doc.querySelectorAll('button, input[type="submit"], input[type="button"], a[role="button"], [role="button"], a')).filter(isVisible);
      target = candidates.find((el) => labelOf(el).toLowerCase() === TARGET_TEXT)
        || candidates.find((el) => labelOf(el).toLowerCase().includes(TARGET_TEXT));
      if (target) break;
    }}
  }}

  if (!target) {{
    return {{ status: "not_found", text: TARGET_TEXT, url: location.href }};
  }}

  const txt = labelOf(target);
  const aria = clean(target.getAttribute("aria-label"));
  if (submitExact.test(txt) || submitPhrase.test(txt) || submitExact.test(aria) || submitPhrase.test(aria)) {{
    return {{ status: "blocked_terminal_submit", text: txt || aria, url: location.href }};
  }}

  target.scrollIntoView({{ block: "center" }});
  target.click();
  await sleep(350);

  let activeStage = "";
  const activeStep = document.querySelector('[aria-current="step"], .step-pill.active, [class*="step"][class*="active"]');
  if (activeStep) activeStage = clean(activeStep.innerText || activeStep.textContent).slice(0, 80);

  const visibleErrors = [];
  for (const el of Array.from(document.querySelectorAll('[role="alert"], .error, .field-error, .error-banner'))) {{
    if (!isVisible(el)) continue;
    const t = clean(el.innerText || el.textContent);
    if (t) visibleErrors.push(t.slice(0, 180));
  }}

  return {{
    status: "clicked",
    text: txt,
    url: location.href,
    active_stage: activeStage,
    visible_errors: Array.from(new Set(visibleErrors)).slice(0, 10),
  }};
}})()
""".strip()
