"use strict";

const form = document.querySelector("#sample");
const city = document.querySelector("#city");
const evidence = document.querySelector("#evidence");
let published = "Paris";
let revision = 1;

function showEvidence() {
  evidence.classList.toggle("empty", city.value !== published);
  evidence.textContent = city.value === published
    ? `${published} trains leave daily. Timetable revision ${revision}.`
    : `No current evidence for ${city.value}.`;
}

form.addEventListener("submit", event => {
  event.preventDefault();
  showEvidence();
});

document.querySelector("#replace").addEventListener("click", () => {
  if (published !== "Berlin") {
    published = "Berlin";
    revision = 2;
  }
  showEvidence();
});

document.querySelector("#restore").addEventListener("click", () => {
  published = "Paris";
  revision = 1;
  city.value = "Paris";
  showEvidence();
});

showEvidence();

for (const block of document.querySelectorAll(".guide figure")) {
  const copy = document.createElement("button");
  copy.type = "button";
  copy.textContent = "Copy";
  copy.setAttribute("aria-live", "polite");
  const code = block.querySelector("code");
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(code.textContent);
      copy.textContent = "Copied";
    } catch {
      const selection = window.getSelection();
      selection.selectAllChildren(code);
      copy.textContent = "Use Ctrl/Cmd + C";
    }
    setTimeout(() => { copy.textContent = "Copy"; }, 2200);
  });
  block.querySelector("figcaption").append(copy);
}

const chapters = Array.from(document.querySelectorAll(".guide nav a"));
function highlightChapter() {
  const atEnd = window.innerHeight + window.scrollY >= document.body.scrollHeight - 2;
  const current = chapters.findLast(link =>
    atEnd || document.querySelector(link.hash).getBoundingClientRect().top <= 120
  ) || chapters[0];
  for (const link of chapters) {
    if (link === current) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}
window.addEventListener("scroll", highlightChapter, { passive: true });
highlightChapter();
