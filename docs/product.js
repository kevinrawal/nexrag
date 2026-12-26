(() => {
  const header = document.getElementById("site");
  header.innerHTML = `<nav aria-label="Main" class="wrap">
    <a class="wordmark" href="./"><span aria-hidden="true">●</span>NexRAG</a>
    <div id="sections">
      <a href="v1.html">Documentation</a>
      <a href="./#architecture">Architecture</a>
      <a href="./#examples">Examples</a>
      <a href="https://github.com/kevinrawal/nexrag">GitHub</a>
    </div>
    <button id="theme" aria-label="Toggle light and dark theme"><svg width="19" height="19" viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="8" fill="none" stroke="currentColor"/><path d="M10 2a8 8 0 0 0 0 16Z" fill="currentColor"/></svg></button>
    <button id="menu" aria-label="Navigation" aria-controls="sections" aria-expanded="false">☰</button>
  </nav>`;
  const menu = header.querySelector("#menu");
  function expand(open) {
    header.classList.toggle("expanded", open);
    menu.setAttribute("aria-expanded", String(open));
    if (open) header.querySelector("#sections a").focus();
  }
  menu.onclick = () => expand(!header.classList.contains("expanded"));
  document.addEventListener("click", e => {
    if (e.target !== menu) expand(false);
  });
  header.addEventListener("focusout", event => {
    if (event.relatedTarget && !header.contains(event.relatedTarget)) expand(false);
  });
  header.addEventListener("keydown", e => {
    if (e.key === "Escape") { expand(false); menu.focus(); }
  });
  const root = document.documentElement;
  try {
    root.dataset.theme = localStorage.getItem("nexrag-theme") === "light" ? "light" : "dark";
  } catch {}
  header.querySelector("#theme").onclick = () => {
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    try { localStorage.setItem("nexrag-theme", root.dataset.theme); } catch {}
  };
})();
