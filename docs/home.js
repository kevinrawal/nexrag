const stages = document.querySelectorAll(".steps button");
const snippet = document.querySelector("#snippet");
const copyCode = document.querySelector("#copy-code");

function renderStep(step) {
  stages.forEach((button, i) => button.setAttribute("aria-pressed", String(i === step)));
  const lines = [
    "from nexrag import NexRAG",
    "",
    "with NexRAG() as rag:",
    '    doc = rag.ingest("Returns within 30 days.",',
    '                     source="policy")',
  ];
  if (step >= 1) lines.push(
    '    doc = rag.update(',
    '        doc.document_id, "Returns within 45 days.",',
    '        expected_revision=doc.active_revision,',
    '    )'
  );
  if (step === 2) lines.push(
    '    rag.delete(doc.document_id,',
    '               expected_revision=doc.active_revision)'
  );
  lines.push('    hits = rag.retrieve("returns").evidence',
             '    print([hit.text for hit in hits])');
  // Only the fixed source above is highlighted.
  snippet.innerHTML = lines.join("\n").replace(/"[^"]*"|\b(from|import|with|as|for|in)\b|\b\w+(?=\()/g,
    (token, keyword) => `<span class="${keyword ? "kw" : token.startsWith('"') ? "str" : "fn"}">${token}</span>`);
  document.querySelector("samp").textContent = [
    "['Returns within 30 days.']", "['Returns within 45 days.']", "[]"
  ][step];
  copyCode.textContent = "Copy code";
}
stages.forEach((button, i) => button.onclick = () => renderStep(i));
renderStep(0);

async function copyText(value, target, initial) {
  try {
    await navigator.clipboard.writeText(value);
    target.textContent = "Copied";
  } catch {
    target.textContent = "Select text to copy";
  }
  setTimeout(() => { target.textContent = initial; }, 2200);
}
document.querySelector("#install").onclick = () =>
  copyText("pip install nexrag", document.querySelector("#feedback"), "");
copyCode.onclick = () => copyText(snippet.textContent, copyCode, "Copy code");
