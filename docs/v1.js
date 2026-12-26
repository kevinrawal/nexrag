"use strict";

const form = document.querySelector("#sample");
const city = document.querySelector("#city");
const evidence = document.querySelector("#evidence");
let published = "Paris";
let revision = 1;

function showEvidence() {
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
