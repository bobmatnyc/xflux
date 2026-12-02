/*
 * Infographic page client (no build step, offline-capable).
 *
 * Why: A no-build client for POST /v1/infographic. Submits a prompt+format,
 *      polls GET /v1/jobs/{id}, then fetches and displays the result. Mermaid is
 *      rendered CLIENT-SIDE via the locally-vendored /mermaid.min.js (NO CDN —
 *      works fully offline). Markdown is rendered to HTML with a small,
 *      escape-first renderer (the content is server-generated and passed through
 *      the server's nh3 sanitiser on the API side; escaping here is defence in
 *      depth). SVG is injected inline (server already stripped <script>). PNG is
 *      shown as an <img>.
 * What: On submit, POSTs {prompt, format, width?} to /v1/infographic, polls the
 *      job every ~1s until succeeded/failed, then GET /v1/jobs/{id}/result. A
 *      Download link points at the same result URL. A missing OPENROUTER_API_KEY
 *      surfaces as the job's error message (shown in the error banner).
 * Test: Exercised manually + via the offline API tests (server side). The
 *      mermaid global comes from the vendored bundle's `globalThis.mermaid`.
 */
'use strict';

(function () {
  const form = document.getElementById('infographic-form');
  const promptEl = document.getElementById('ig-prompt');
  const formatEl = document.getElementById('ig-format');
  const widthRow = document.getElementById('ig-width-row');
  const widthEl = document.getElementById('ig-width');
  const generateBtn = document.getElementById('ig-generate-btn');
  const statusEl = document.getElementById('ig-status');
  const errorEl = document.getElementById('ig-error');
  const resultEl = document.getElementById('ig-result');
  const outputEl = document.getElementById('ig-output');
  const downloadEl = document.getElementById('ig-download');

  const POLL_INTERVAL_MS = 1000;
  const POLL_TIMEOUT_MS = 180000;

  if (window.mermaid && typeof window.mermaid.initialize === 'function') {
    window.mermaid.initialize({ startOnLoad: false });
  }

  // Show/hide the PNG-only width row.
  function syncWidthRow() {
    widthRow.hidden = formatEl.value !== 'png';
  }
  formatEl.addEventListener('change', syncWidthRow);
  syncWidthRow();

  function setStatus(msg) {
    statusEl.textContent = msg;
    statusEl.hidden = !msg;
  }
  function setError(msg) {
    errorEl.textContent = msg || '';
    errorEl.hidden = !msg;
  }
  function escapeHtml(s) {
    return s
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
  }

  /*
   * Minimal, escape-first Markdown → HTML renderer.
   * Covers headings, bold/italic, inline code, unordered/ordered lists,
   * pipe tables, horizontal rules, and paragraphs — enough for the
   * infographic markdown structure. All text is HTML-escaped BEFORE any
   * markup is applied, so no source character can inject an element.
   */
  function renderMarkdown(md) {
    const lines = md.replace(/\r\n/g, '\n').split('\n');
    const out = [];
    let i = 0;
    const inline = (t) => escapeHtml(t)
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
      .replace(/\*([^*]+)\*/g, '<em>$1</em>');

    while (i < lines.length) {
      const line = lines[i];

      if (/^\s*$/.test(line)) { i++; continue; }

      // Horizontal rule
      if (/^\s*(-{3,}|\*{3,}|_{3,})\s*$/.test(line)) { out.push('<hr>'); i++; continue; }

      // Heading
      const h = line.match(/^(#{1,6})\s+(.*)$/);
      if (h) { const n = h[1].length; out.push(`<h${n}>${inline(h[2])}</h${n}>`); i++; continue; }

      // Table (header row followed by a --- separator row)
      if (/\|/.test(line) && i + 1 < lines.length && /^\s*\|?[\s:|-]+\|?\s*$/.test(lines[i + 1]) && /-/.test(lines[i + 1])) {
        const parseRow = (r) => r.replace(/^\s*\|/, '').replace(/\|\s*$/, '').split('|').map((c) => c.trim());
        const headers = parseRow(line);
        i += 2;
        const rows = [];
        while (i < lines.length && /\|/.test(lines[i]) && !/^\s*$/.test(lines[i])) {
          rows.push(parseRow(lines[i])); i++;
        }
        let t = '<table><thead><tr>' + headers.map((c) => `<th>${inline(c)}</th>`).join('') + '</tr></thead><tbody>';
        for (const row of rows) t += '<tr>' + row.map((c) => `<td>${inline(c)}</td>`).join('') + '</tr>';
        t += '</tbody></table>';
        out.push(t);
        continue;
      }

      // Unordered list
      if (/^\s*[-*+]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
          items.push(`<li>${inline(lines[i].replace(/^\s*[-*+]\s+/, ''))}</li>`); i++;
        }
        out.push(`<ul>${items.join('')}</ul>`);
        continue;
      }

      // Ordered list
      if (/^\s*\d+\.\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          items.push(`<li>${inline(lines[i].replace(/^\s*\d+\.\s+/, ''))}</li>`); i++;
        }
        out.push(`<ol>${items.join('')}</ol>`);
        continue;
      }

      // Paragraph (accumulate until a blank line)
      const para = [];
      while (i < lines.length && !/^\s*$/.test(lines[i]) && !/^(#{1,6})\s/.test(lines[i]) && !/^\s*[-*+]\s+/.test(lines[i])) {
        para.push(lines[i]); i++;
      }
      out.push(`<p>${inline(para.join(' '))}</p>`);
    }
    return out.join('\n');
  }

  async function renderResult(jobId, format) {
    const resultUrl = `/v1/jobs/${jobId}/result`;
    downloadEl.href = resultUrl;
    outputEl.innerHTML = '';

    if (format === 'png') {
      const img = document.createElement('img');
      img.src = resultUrl;
      img.alt = 'Generated infographic';
      img.className = 'ig-png';
      outputEl.appendChild(img);
      downloadEl.setAttribute('download', 'infographic.png');
    } else if (format === 'svg') {
      const resp = await fetch(resultUrl);
      const svgText = await resp.text();
      // Server already stripped <script>; inject inline for crisp scaling.
      const wrap = document.createElement('div');
      wrap.className = 'ig-svg';
      wrap.innerHTML = svgText;
      outputEl.appendChild(wrap);
      downloadEl.setAttribute('download', 'infographic.svg');
    } else if (format === 'mermaid') {
      const resp = await fetch(resultUrl);
      const src = await resp.text();
      downloadEl.setAttribute('download', 'infographic.mmd');
      if (window.mermaid && typeof window.mermaid.render === 'function') {
        try {
          const { svg } = await window.mermaid.render('ig-mermaid-' + Date.now(), src.trim());
          outputEl.innerHTML = `<div class="ig-svg">${svg}</div>`;
        } catch (err) {
          outputEl.innerHTML = `<pre class="ig-source">${escapeHtml(src)}</pre>`;
          setError('Could not render the Mermaid diagram: ' + err);
        }
      } else {
        outputEl.innerHTML = `<pre class="ig-source">${escapeHtml(src)}</pre>`;
      }
    } else {
      // markdown
      const resp = await fetch(resultUrl);
      const md = await resp.text();
      downloadEl.setAttribute('download', 'infographic.md');
      const rendered = document.createElement('div');
      rendered.className = 'ig-markdown';
      rendered.innerHTML = renderMarkdown(md);
      outputEl.appendChild(rendered);
    }
    resultEl.hidden = false;
  }

  async function pollJob(jobId, format) {
    const start = Date.now();
    while (Date.now() - start < POLL_TIMEOUT_MS) {
      const resp = await fetch(`/v1/jobs/${jobId}`);
      if (!resp.ok) { throw new Error(`Job status request failed (${resp.status})`); }
      const data = await resp.json();
      if (data.status === 'succeeded') { return data; }
      if (data.status === 'failed') { throw new Error(data.error || 'Infographic generation failed'); }
      setStatus(`Working… (${data.status})`);
      await new Promise((r) => setTimeout(r, POLL_INTERVAL_MS));
    }
    throw new Error('Timed out waiting for the infographic job');
  }

  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    setError('');
    resultEl.hidden = true;

    const prompt = (promptEl.value || '').trim();
    const format = formatEl.value;
    if (prompt.length < 3) { setError('Please enter a prompt (at least 3 characters).'); return; }

    const body = { prompt, format };
    if (format === 'png' && widthEl.value) { body.width = parseInt(widthEl.value, 10); }

    generateBtn.disabled = true;
    setStatus('Submitting…');
    try {
      const resp = await fetch('/v1/infographic', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      if (!resp.ok) {
        let detail = `Request failed (${resp.status})`;
        try { const e = await resp.json(); detail = e.detail || e.error || detail; } catch (_) { /* ignore */ }
        throw new Error(detail);
      }
      const { job_id } = await resp.json();
      setStatus('Generating…');
      await pollJob(job_id, format);
      setStatus('');
      await renderResult(job_id, format);
    } catch (err) {
      setStatus('');
      setError(String(err.message || err));
    } finally {
      generateBtn.disabled = false;
    }
  });
})();
