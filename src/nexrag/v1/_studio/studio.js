"use strict";
const form = document.querySelector("#search");
const status = document.querySelector("#status");
const evidence = document.querySelector("#evidence");
let pending;
form.addEventListener("submit", async event => {
  event.preventDefault();
  pending?.abort();
  const attempt = new AbortController();
  pending = attempt;
  status.textContent = "Searching…";
  evidence.textContent = "";
  try {
    const data = Object.fromEntries(new FormData(form));
    const response = await fetch("/retrieve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
      signal: attempt.signal
    });
    const result = await response.json();
    if (attempt !== pending) return;
    status.textContent = response.ok
      ? `${result.status === "ok" ? "Evidence found" : "No matching evidence"}. Trace ${result.trace_id}.`
      : result.error;
    if (response.ok) evidence.textContent = result.evidence.map(item => item.text).join("\n\n");
  } catch (error) {
    if (attempt === pending) status.textContent = "Studio could not complete the request.";
  }
});
document.querySelector("#clear").addEventListener("click", () => {
  pending?.abort();
  pending = undefined;
  form.elements.text.value = "";
  form.elements.query.value = "";
  status.textContent = "Cleared.";
  evidence.textContent = "";
  form.elements.text.focus();
});
document.querySelector("#export").addEventListener("click", () => {
  const profile = new Blob(["version: 1\naccess: public\n"], { type: "text/yaml" });
  const download = document.createElement("a");
  const url = URL.createObjectURL(profile);
  download.href = url;
  download.download = "nexrag-v1.yaml";
  download.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  status.textContent = "Exported the public profile.";
});
