'use strict';

window.TRACER_PROJECT_LINKS = {
  arxiv: 'https://arxiv.org/abs/2612.35525'
};

function arxivAbstract(value) {
  const match = value.trim().match(/^(?:arxiv:\s*|https:\/\/arxiv\.org\/(?:abs|pdf)\/)?(\d{2}(?:0[1-9]|1[0-2])\.\d{5}(?:v[1-9]\d*)?)(?:\.pdf|\/)?$/i);
  return match ? 'https://arxiv.org/abs/' + match[1].toLowerCase() : '';
}

const paperUrl = arxivAbstract(window.TRACER_PROJECT_LINKS.arxiv);
const skipEmptyLink = event => event.preventDefault();
for (const link of document.querySelectorAll('a[data-project-link]')) {
  const key = link.dataset.projectLink;
  if (key === 'arxiv') {
    if (paperUrl) {
      link.href = paperUrl;
    } else {
      link.removeAttribute('target');
      link.setAttribute('aria-disabled', 'true');
      link.tabIndex = -1;
      link.addEventListener('click', skipEmptyLink);
      link.addEventListener('auxclick', skipEmptyLink);
    }
    continue;
  }
  const value = window.TRACER_PROJECT_LINKS[key]?.trim();
  if (!value) continue;
  try {
    const url = new URL(value);
    if (url.protocol === 'https:') link.href = url.href;
  } catch {
    continue;
  }
}
