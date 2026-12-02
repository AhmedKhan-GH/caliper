// Scripts that every Caliper page shares.
//
// site.css zooms the shared product header on screens wider than 1440 px. The header places an open menu panel
// at its button with screen pixels from getBoundingClientRect, but inside the zoomed header a pixel offset is
// zoomed again. This converts the panel's offset and height limit back into the header's own pixels.
customElements.whenDefined('sternbild-product-header').then(() => {
  const proto = customElements.get('sternbild-product-header').prototype;
  const place = proto._positionPanel;
  if (typeof place !== 'function') return;
  proto._positionPanel = function positionPanel(index) {
    place.call(this, index);
    const zoom = this.currentCSSZoom || 1;
    const panel = this.groups && this.groups[index] && this.groups[index].panel;
    if (!panel || Math.abs(zoom - 1) < 0.001) return;
    const left = parseFloat(panel.style.left);
    if (Number.isFinite(left)) panel.style.left = `${Math.round(left / zoom)}px`;
    const maxHeight = parseFloat(panel.style.maxHeight);
    if (Number.isFinite(maxHeight)) panel.style.maxHeight = `${Math.floor(maxHeight / zoom)}px`;
  };
});

// Copy buttons beside install commands on the home and offerings pages.
function bindCopyButtons() {
  document.querySelectorAll('[data-copy]').forEach((button) => {
    if (button.dataset.copyBound) return;
    button.dataset.copyBound = '1';
    let timer = 0;
    button.addEventListener('click', async () => {
      const code = button.parentElement && button.parentElement.querySelector('code');
      if (!code) return;
      try {
        await navigator.clipboard.writeText(code.textContent.trim());
        button.textContent = 'Copied';
      } catch {
        const range = document.createRange();
        range.selectNodeContents(code);
        const sel = getSelection();
        if (sel) {
          sel.removeAllRanges();
          sel.addRange(range);
        }
        button.textContent = 'Selected';
      }
      clearTimeout(timer);
      timer = setTimeout(() => { button.textContent = 'Copy'; }, 1600);
    });
  });
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', bindCopyButtons, { once: true });
} else {
  bindCopyButtons();
}
