// Code block behaviour: copy and the flag card. The rules are in design/code-blocks.md.
(() => {
  const EDGE = 12, INSET = 16, OPEN_DELAY = 90, CLOSE_DELAY = 140;

  /* Copy */
  document.addEventListener('click', async e => {
    const button = e.target.closest('.code-copy');
    if (!button) return;
    const text = button.closest('.code-window').querySelector('pre:not(.code-gutter) code').textContent;
    try { await navigator.clipboard.writeText(text); }
    catch {
      const area = document.createElement('textarea');
      area.value = text; area.style.cssText = 'position:fixed;opacity:0';
      document.body.append(area); area.select(); document.execCommand('copy'); area.remove();
      button.focus();
    }
    button.classList.add('copied'); button.setAttribute('aria-label', 'Copied');
    clearTimeout(button.timer);
    button.timer = setTimeout(() => { button.classList.remove('copied'); button.setAttribute('aria-label', 'Copy code'); }, 1500);
  });

  /* The flag card */
  let active = null, pinned = false, openTimer, closeTimer, pointer = '';
  if (!document.querySelector('.code-flag')) return;

  const card = document.createElement('div'), body = document.createElement('div');
  card.className = 'flag-card'; body.className = 'flag-card-body';
  // Screen readers already get the same text from aria-describedby.
  card.setAttribute('aria-hidden', 'true');
  card.append(body);
  document.body.append(card);

  // The card opens above the flag, or below when there is no room above. Its text starts where the flag starts,
  // so moving down a list of flags moves the card straight down.
  function place(flag) {
    // Wrapped text leaves a box at its maximum width, so fit the card to its longest line.
    body.style.width = '';
    const text = document.createRange();
    text.selectNodeContents(body.firstChild);
    body.style.width = Math.ceil(text.getBoundingClientRect().width) + 2 * INSET + 1 + 'px';
    const rects = flag.getClientRects(), first = rects[0], last = rects[rects.length - 1];
    const side = first.top - body.offsetHeight - 6 >= EDGE ? 'above' : 'below';
    const rect = side === 'above' ? first : last;
    const y = side === 'above' ? rect.top : rect.bottom;
    const room = document.documentElement.clientWidth - body.offsetWidth - EDGE;
    const x = Math.max(EDGE, Math.min(rect.left + 3 - INSET, room));
    card.dataset.side = side;
    card.style.transform = `translate(${Math.round(x + scrollX)}px, ${Math.round(y + scrollY)}px)`;
  }

  function open(flag) {
    clearTimeout(openTimer); clearTimeout(closeTimer); closeTimer = null;
    if (active === flag) return;
    clear();
    active = flag;
    flag.classList.add('is-open');
    body.replaceChildren(document.getElementById(flag.getAttribute('aria-describedby')).firstElementChild.cloneNode(true));
    place(flag);
    card.classList.add('is-shown');
  }
  function clear() {
    active?.classList.remove('is-open');
    active = null; pinned = false;
    card.classList.remove('is-pinned');
  }
  function close() {
    clearTimeout(openTimer); clearTimeout(closeTimer); closeTimer = null;
    clear();
    card.classList.remove('is-shown');
  }

  // Mouse: a short delay keeps the card quiet when the pointer only crosses the code. Scrolling also
  // sends pointer moves, but the pointer is still at the same place on the screen, so they open nothing.
  document.addEventListener('pointermove', e => {
    if (e.pointerType !== 'mouse' || e.buttons || pinned) return;
    const at = `${e.screenX},${e.screenY}`, moved = at !== pointer;
    pointer = at;
    const flag = e.target.closest?.('.code-flag');
    if (flag) {
      clearTimeout(closeTimer); closeTimer = null;
      if (!moved || flag === active || flag === open.next) return;
      clearTimeout(openTimer); open.next = flag;
      openTimer = setTimeout(() => { open.next = null; open(flag); }, active ? 0 : OPEN_DELAY);
      return;
    }
    clearTimeout(openTimer); open.next = null;
    if (!active) return;
    // The card ignores the pointer unless it is pinned, so it never blocks the flags underneath it.
    closeTimer ??= setTimeout(() => { closeTimer = null; close(); }, CLOSE_DELAY);
  });
  document.documentElement.addEventListener('pointerleave', () => { clearTimeout(openTimer); open.next = null; if (!pinned) close(); });

  // Click or tap keeps the card open. A drag that selects code does not count as a click.
  document.addEventListener('click', e => {
    const flag = e.target.closest('.code-flag');
    if (!flag) { if (!card.contains(e.target)) close(); return; }
    if (String(getSelection())) return;
    if (flag === active && pinned) return close();
    open(flag); pinned = true; card.classList.add('is-pinned');
  });

  // Keyboard: Tab reaches a block once, arrows move between its flags, Escape closes.
  document.addEventListener('focusin', e => {
    if (e.target.matches('.code-flag:focus-visible')) open(e.target);
  });
  document.addEventListener('focusout', e => { if (e.target === active && !pinned) close(); });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') return close();
    const flag = e.target.closest?.('.code-flag');
    if (!flag) return;
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); active === flag ? close() : open(flag); return; }
    const pre = flag.closest('pre');
    if (!pre) return;
    const flags = [...pre.querySelectorAll('.code-flag')], at = flags.indexOf(flag);
    const to = { ArrowDown: at + 1, ArrowRight: at + 1, ArrowUp: at - 1, ArrowLeft: at - 1, Home: 0, End: flags.length - 1 }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    const next = flags[Math.max(0, Math.min(to, flags.length - 1))];
    flag.tabIndex = -1; next.tabIndex = 0; next.focus();
  });
  // Scrolling a wide block sideways would leave the card behind.
  document.addEventListener('scroll', e => { if (active && e.target !== document && e.target.contains(active)) close(); }, { capture: true, passive: true });
  addEventListener('resize', () => { close(); card.style.transform = ''; });
})();
