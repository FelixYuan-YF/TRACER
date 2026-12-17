'use strict';
(() => {
  const root = document.documentElement;
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const roomy = matchMedia('(min-width: 900px) and (min-height: 650px)');
  const handheld = matchMedia('(max-width: 700px)');
  const header = document.querySelector('.site-header');
  const menuButton = document.querySelector('.nav-toggle');
  const navigation = document.querySelector('#site-navigation');
  const home = document.querySelector('#home');
  const method = document.querySelector('#method');
  const intro = home.querySelector('.hero-intro');
  const statement = home.querySelector('.hero-statement');
  const copies = [...method.querySelectorAll('[data-method-step]')];
  const phases = [...method.querySelectorAll('.scene-phase')];
  const diagram = method.querySelector('.calibration-scene');
  const flowParts = [...diagram.querySelectorAll('[data-flow-step]')].map(element => ({
    element,
    phase: Number(element.closest('[data-phase]').dataset.phase),
    step: Number(element.dataset.flowStep),
    edge: element.dataset.flowKind === 'edge',
    paths: [...element.querySelectorAll('[data-flow-path]')]
  }));
  const stageButtons = [...method.querySelectorAll('[data-method-go]')];
  const navLinks = [...document.querySelectorAll('.nav-links a')];
  const chapters = [...document.querySelectorAll('section.chapter[id]')];
  const targets = [.12, .50, .89];
  let heroAnimated = false;
  let methodAnimated = false;
  let fitNeeded = true;
  let rootFontSize = 0;
  let geometry = [];
  let homeRange, methodRange, naturalHeroRange;
  let frame = 0;
  let measureNeeded = true;
  let activeStep = -1;
  let naturalStep = 0;
  let resetMethodStep = true;
  let stageFrame = 0;
  let stageTransition = null;
  let stageVisuals = copies.map(() => ({ copy: 0, y: 0, phase: 0, reveal: 0 }));
  let stageProgress = 0;
  let flowVisuals = flowParts.map(() => ({ opacity: 1, y: 0, reveal: 1 }));
  let methodInView = false;
  let methodPrimed = false;
  let stageNavigation = null;
  let navigationTimer = 0;

  function setMenu(open) {
    header.dataset.menuOpen = String(open);
    menuButton.setAttribute('aria-expanded', String(open));
    menuButton.setAttribute('aria-label', open ? 'Close navigation' : 'Open navigation');
  }
  menuButton.addEventListener('click', () => setMenu(menuButton.getAttribute('aria-expanded') !== 'true'));
  navigation.addEventListener('click', event => { if (event.target.closest('a')) setMenu(false); });
  document.addEventListener('click', event => { if (!header.contains(event.target)) setMenu(false); });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && menuButton.getAttribute('aria-expanded') === 'true') {
      setMenu(false);
      menuButton.focus();
    }
  });

  const clamp = n => Math.max(0, Math.min(1, n));
  const ramp = (a, b, p) => {
    const t = clamp((p - a) / (b - a));
    return t * t * (3 - 2 * t);
  };
  const set = (element, key, value) => element.style.setProperty(key, value);
  const rangeFor = (element, header) => {
    const box = element.getBoundingClientRect();
    return { start: box.top + scrollY - header, length: Math.max(1, box.height - (innerHeight - header)) };
  };
  const progress = range => clamp((scrollY - range.start) / range.length);

  function sizeDiagram() {
    const compact = diagram.clientWidth < 520;
    diagram.classList.toggle('is-compact', compact);
    diagram.setAttribute('viewBox', compact ? '0 0 400 440' : '0 0 800 520');
    diagram.setAttribute('width', compact ? '400' : '800');
    diagram.setAttribute('height', compact ? '440' : '520');
  }

  function buildMobileMethod() {
    const flow = document.createElement('div');
    flow.className = 'method-mobile-flow';
    copies.forEach((source, step) => {
      const article = document.createElement('article');
      article.className = 'method-mobile-step';
      const copy = source.cloneNode(true);
      copy.className = 'method-mobile-copy method-step-copy';
      copy.removeAttribute('id');
      copy.removeAttribute('data-method-step');
      const titleId = `mobile-method-title-${step}`;
      copy.querySelector('h3').id = titleId;
      copy.querySelector('.step-kicker').prepend(`0${step + 1} / `);
      article.setAttribute('aria-labelledby', titleId);

      const svg = diagram.cloneNode(true);
      const svgId = `mobile-method-scene-${step}`;
      svg.id = svgId;
      svg.classList.add('is-compact');
      svg.setAttribute('viewBox', '0 0 400 440');
      svg.setAttribute('width', '400');
      svg.setAttribute('height', '440');
      svg.querySelectorAll('.scene-desktop').forEach(element => element.remove());
      svg.querySelectorAll('.scene-phase').forEach(element => {
        if (Number(element.dataset.phase) !== step) element.remove();
        else {
          element.removeAttribute('data-phase');
          element.style.opacity = '1';
          set(element, '--phase-reveal', '1');
        }
      });
      const ids = new Map([...svg.querySelectorAll('[id]')].map(element => [element.id, `${svgId}-${element.id}`]));
      // Each cloned SVG needs its own IDs for references and aria labels.
      svg.querySelectorAll('[id]').forEach(element => { element.id = ids.get(element.id); });
      [svg, ...svg.querySelectorAll('*')].forEach(element => {
        [...element.attributes].forEach(attribute => {
          let value = attribute.value;
          if (attribute.name === 'aria-labelledby') value = value.split(' ').map(id => ids.get(id) || id).join(' ');
          else if (value.startsWith('#') && ids.has(value.slice(1))) value = `#${ids.get(value.slice(1))}`;
          else value = value.replace(/url\(#([^)]*)\)/g, (match, id) => ids.has(id) ? `url(#${ids.get(id)})` : match);
          if (value !== attribute.value) element.setAttribute(attribute.name, value);
        });
      });
      const style = svg.querySelector('style');
      style.textContent = style.textContent.replace(/\.calibration-scene/g, `#${svgId}`)
        .replace(/url\(#([^)]*)\)/g, (match, id) => ids.has(id) ? `url(#${ids.get(id)})` : match);
      svg.querySelector('title').textContent = `${copy.querySelector('.step-kicker').textContent}: ${copy.querySelector('h3').textContent}`;
      svg.querySelector('desc').textContent = copy.querySelector('p').textContent;
      const art = document.createElement('div');
      art.className = 'method-art';
      art.append(svg);
      article.append(copy, art);
      flow.append(article);
    });
    method.querySelector('.method-layout').append(flow);
    method.classList.add('has-mobile-method');
  }

  function markStage(step) {
    activeStep = step;
    method.dataset.activeStep = String(step);
    stageButtons.forEach((button, i) => {
      button.setAttribute('aria-pressed', String(i === step));
      if (i === step) button.setAttribute('aria-current', 'step');
      else button.removeAttribute('aria-current');
    });
  }

  function drawDiagram(weights) {
    phases.forEach(element => {
      const weight = weights[Number(element.dataset.phase)];
      element.style.opacity = weight.toFixed(4);
      element.style.transform = '';
      set(element, '--phase-reveal', weight.toFixed(4));
    });
    paintFlow(flowParts.map(() => ({ opacity: 1, y: 0, reveal: 1 })));
  }

  function cancelStageEffects() {
    cancelAnimationFrame(stageFrame);
    stageFrame = 0;
    stageTransition = null;
  }

  function paintMethodStage(visuals, progress) {
    stageVisuals = visuals;
    stageProgress = progress;
    copies.forEach((element, i) => {
      element.style.opacity = visuals[i].copy.toFixed(4);
      element.style.transform = visuals[i].y ? `translateY(${visuals[i].y.toFixed(2)}px)` : '';
    });
    phases.forEach(element => {
      const visual = visuals[Number(element.dataset.phase)];
      element.style.opacity = visual.phase.toFixed(4);
      element.style.transform = '';
      set(element, '--phase-reveal', visual.reveal.toFixed(4));
    });
    set(method, '--method-progress', String(progress));
  }

  function settledStage(step) {
    return copies.map((_, i) => ({ copy: +(i === step), y: 0, phase: +(i === step), reveal: +(i === step) }));
  }

  function paintFlow(visuals) {
    flowVisuals = visuals;
    flowParts.forEach((part, i) => {
      const visual = visuals[i];
      part.element.style.opacity = visual.opacity.toFixed(4);
      part.element.style.transform = visual.y ? `translateY(${visual.y.toFixed(2)}px)` : '';
      part.paths.forEach(path => {
        path.style.strokeDashoffset = (1 - visual.reveal).toFixed(4);
        // SVG markers follow the path endpoint, even during a dash animation.
        path.style.markerEnd = visual.reveal < .999 ? 'none' : '';
      });
    });
  }

  function animateMethodStage(now) {
    stageFrame = 0;
    if (!stageTransition) return;
    const { from, flowFrom, step, direction, started, progress, duration } = stageTransition;
    const elapsed = now - started;
    if (elapsed >= duration) {
      paintMethodStage(settledStage(step), step / 2);
      paintFlow(flowParts.map(() => ({ opacity: 1, y: 0, reveal: 1 })));
      stageTransition = null;
      return;
    }
    const mix = (a, b, t) => a + (b - a) * t;
    paintMethodStage(from.map((visual, i) => {
      const incoming = i === step;
      // Interpolate from the current opacity if scrolling reverses direction.
      const copyT = ramp(incoming && visual.copy < .001 ? 100 : 0, incoming ? 600 : 240, elapsed);
      const phaseT = ramp(0, incoming ? 240 : 280, elapsed);
      return {
        copy: mix(visual.copy, +incoming, copyT),
        y: mix(visual.y, incoming ? 0 : -10 * direction, copyT),
        phase: mix(visual.phase, +incoming, phaseT),
        reveal: 1
      };
    }), mix(progress, step / 2, ramp(0, duration, elapsed)));
    paintFlow(flowFrom.map((visual, i) => {
      const part = flowParts[i];
      if (part.phase !== step) return visual;
      const delay = visual.opacity > .001 ? 0 : 120 + part.step * 180;
      const nodeDelay = delay + (part.edge || part.step === 0 ? 0 : 120);
      const appear = ramp(nodeDelay, nodeDelay + (part.edge ? 100 : 260), elapsed);
      return {
        opacity: mix(visual.opacity, 1, appear),
        y: mix(visual.y, 0, appear),
        reveal: mix(visual.reveal, 1, ramp(delay, delay + 280, elapsed))
      };
    }));
    stageFrame = requestAnimationFrame(animateMethodStage);
  }

  function fitNaturalMethod() {
    // Reserve space for the tallest step to avoid layout shifts.
    method.classList.remove('method-selectable');
    copies.forEach(element => { element.hidden = false; });
    const height = Math.max(...copies.map(element => element.offsetHeight));
    set(method, '--method-copy-height', `${height}px`);
    method.classList.add('method-selectable');
  }

  function showNaturalStage(step) {
    copies.forEach((element, i) => {
      element.hidden = i !== step;
      element.dataset.selected = String(i === step);
      element.style.opacity = '';
      element.style.transform = '';
      element.setAttribute('aria-hidden', String(i !== step));
      element.inert = i !== step;
    });
    drawDiagram([0, 1, 2].map(i => i === step ? 1 : 0));
    markStage(step);
  }

  function showMethodStage(step, animate = false, replay = false) {
    const previous = activeStep;
    if (animate && step === previous && !replay) return;
    cancelStageEffects();
    copies.forEach((element, i) => {
      element.setAttribute('aria-hidden', String(i !== step));
      element.inert = i !== step;
    });
    markStage(step);
    naturalStep = step;
    if (!animate || previous < 0 || motion.matches) {
      paintMethodStage(settledStage(step), step / 2);
      paintFlow(flowParts.map(() => ({ opacity: 1, y: 0, reveal: 1 })));
      return;
    }
    const direction = Math.sign(step - previous);
    const from = stageVisuals.map((visual, i) => ({
      ...visual, y: i === step && visual.copy < .001 ? 10 * direction : visual.y
    }));
    const restartFlow = replay || from[step].phase < .001;
    const flowFrom = flowVisuals.map((visual, i) => flowParts[i].phase === step && restartFlow
      ? { opacity: 0, y: flowParts[i].edge ? 0 : 6, reveal: 0 }
      : { ...visual });
    const lastStep = Math.max(0, ...flowParts.filter(part => part.phase === step).map(part => part.step));
    stageTransition = { from, flowFrom, step, direction, started: performance.now(), progress: stageProgress, duration: 520 + lastStep * 180 };
    paintMethodStage(from, stageProgress);
    paintFlow(flowFrom);
    stageFrame = requestAnimationFrame(animateMethodStage);
  }

  function stepAt(p) {
    if (resetMethodStep || activeStep < 0) return p < .32 ? 0 : p < .70 ? 1 : 2;
    let step = activeStep;
    // Separate thresholds prevent flicker at a stage boundary.
    while (step < 2 && p >= [.34, .72][step]) step++;
    while (step > 0 && p <= [.30, .68][step - 1]) step--;
    return step;
  }

  function clearStageNavigation() {
    clearTimeout(navigationTimer);
    stageNavigation = null;
  }

  function finishStageNavigation() {
    if (!stageNavigation) return;
    clearStageNavigation();
    schedule();
  }

  function fitStories(header) {
    const allowed = roomy.matches && !motion.matches;
    method.classList.remove('method-selectable');
    copies.forEach(element => { element.hidden = false; });
    set(root, '--story-top', `${header}px`);
    home.classList.toggle('story-animated', allowed);
    method.classList.toggle('story-animated', allowed);
    heroAnimated = methodAnimated = allowed;
    sizeDiagram();
    if (allowed) {
      const available = home.querySelector('.hero-pin').clientHeight;
      const top = Math.max(available * .49, intro.offsetHeight + 24);
      const ratio = 16 / 9;
      const width = document.documentElement.clientWidth;
      const height = Math.min(available - top - 34, width * .88 / ratio);
      const startWidth = Math.min(width * .90, height * ratio * 2.4);
      const endHeight = Math.min(available - 32, (width - 32) / ratio);
      heroAnimated = height >= 180;
      set(home, '--hero-start-top', `${top}px`);
      set(home, '--hero-start-height', `${height}px`);
      set(home, '--hero-start-width', `${startWidth}px`);
      set(home, '--hero-end-top', `${(available - endHeight) / 2}px`);
      set(home, '--hero-end-height', `${endHeight}px`);
      set(home, '--hero-end-width', `${endHeight * ratio}px`);
      home.classList.toggle('story-animated', heroAnimated);

      const layout = method.querySelector('.method-layout');
      const style = getComputedStyle(layout);
      const needed = method.querySelector('.method-heading').offsetHeight
        + method.querySelector('.method-copy-stack').offsetHeight
        + method.querySelector('.method-progress').offsetHeight
        + parseFloat(style.paddingTop) + parseFloat(style.paddingBottom)
        + 2 * parseFloat(style.rowGap);
      methodAnimated = needed <= method.querySelector('.method-pin').clientHeight;
      method.classList.toggle('story-animated', methodAnimated);
    }
    root.classList.toggle('cinematic', heroAnimated || methodAnimated);
    if (!heroAnimated) {
      intro.inert = false;
      statement.removeAttribute('aria-hidden');
    }
    if (!methodAnimated) {
      cancelStageEffects();
      sizeDiagram();
      fitNaturalMethod();
      showNaturalStage(naturalStep);
    }
    rootFontSize = parseFloat(getComputedStyle(root).fontSize);
    resetMethodStep = true;
    fitNeeded = false;
  }

  function measure() {
    const header = document.querySelector('.site-header').getBoundingClientRect().height;
    if (fitNeeded) fitStories(header);
    homeRange = rangeFor(home, header);
    const mediaTop = home.querySelector('.hero-film').getBoundingClientRect().top + scrollY;
    const available = innerHeight - header;
    const focusStart = Math.max(0, mediaTop - header - available * .65);
    const focusEnd = Math.max(focusStart + Math.min(180, innerHeight * .24), mediaTop - header - available * .18);
    naturalHeroRange = { start: focusStart, length: focusEnd - focusStart };
    methodRange = rangeFor(method, header);
    geometry = chapters.map(element => ({ id: element.id, top: element.getBoundingClientRect().top + scrollY }));
    measureNeeded = false;
  }

  function draw() {
    frame = 0;
    if (measureNeeded) measure();
    if (heroAnimated) {
      const h = progress(homeRange);
      const expand = ramp(.22, .65, h);
      const copyOpacity = 1 - ramp(.03, .20, h);
      const statementOpacity = ramp(.66, .82, h);
      set(home, '--hero-expand', expand.toFixed(4));
      set(home, '--hero-focus', (1 - expand).toFixed(4));
      set(home, '--hero-copy-opacity', copyOpacity.toFixed(4));
      set(home, '--hero-copy-y', `${(-48 * (1 - copyOpacity)).toFixed(2)}px`);
      set(home, '--hero-statement-opacity', statementOpacity.toFixed(4));
      set(home, '--hero-statement-y', `${(35 * (1 - statementOpacity)).toFixed(2)}px`);
      intro.inert = copyOpacity < .05;
      statement.setAttribute('aria-hidden', String(statementOpacity < .05));

    } else {
      set(home, '--hero-focus', motion.matches ? '0' : (1 - ramp(0, 1, progress(naturalHeroRange))).toFixed(4));
    }
    if (methodAnimated) {
      const p = progress(methodRange);
      const start = methodRange.start;
      const end = start + methodRange.length;
      if (scrollY < start - innerHeight || scrollY > end + innerHeight * .5) methodInView = false;
      const entryStart = start - innerHeight * .6;
      const entering = !methodInView && scrollY >= entryStart && scrollY <= end + 2;
      if (entering) methodInView = true;
      if (stageNavigation && Math.abs(scrollY - stageNavigation.top) < 2) clearStageNavigation();
      const step = stageNavigation?.step ?? stepAt(p);
      if (resetMethodStep || activeStep !== step) {
        showMethodStage(step, !resetMethodStep && p > 0 && p < 1);
      } else if (entering && step === 0 && !stageTransition && !stageNavigation) {
        showMethodStage(step, true, true);
      }
      if (!methodInView && scrollY < entryStart && !stageTransition && !stageNavigation && (!methodPrimed || resetMethodStep)) {
        paintFlow(flowVisuals.map((visual, i) => flowParts[i].phase === 0
          ? { opacity: 0, y: flowParts[i].edge ? 0 : 6, reveal: 0 } : visual));
        methodPrimed = true;
      }
      if (methodInView) methodPrimed = false;
      resetMethodStep = false;
    }

    const readingLine = scrollY + innerHeight * .4;
    let current = geometry[0]?.id;
    for (const section of geometry) if (section.top <= readingLine) current = section.id;
    navLinks.forEach(link => {
      if (link.hash === `#${current}`) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
  }

  function schedule(remeasure = false) {
    measureNeeded ||= remeasure;
    if (!frame) frame = requestAnimationFrame(draw);
  }

  function configure() {
    clearStageNavigation();
    cancelStageEffects();
    fitNeeded = true;
    schedule(true);
  }

  stageButtons.forEach((button, i) => button.addEventListener('click', () => {
    if (methodAnimated) {
      measure();
      const top = methodRange.start + methodRange.length * targets[i];
      clearStageNavigation();
      stageNavigation = { step: i, top };
      showMethodStage(i, true);
      resetMethodStep = false;
      navigationTimer = setTimeout(finishStageNavigation, 1600);
      window.scrollTo({ top, behavior: 'smooth' });
    } else {
      naturalStep = i;
      showNaturalStage(i);
    }
  }));

  const reveals = [...document.querySelectorAll('.highlights > div, .section-heading, .comparison-player, .result-summary, .model-strip, .efficiency-layout > div, .paper-content')];
  const revealObserver = new IntersectionObserver(entries => {
    entries.forEach(entry => {
      if (!entry.isIntersecting) return;
      entry.target.classList.add('is-visible');
      revealObserver.unobserve(entry.target);
    });
  }, { threshold: .08, rootMargin: '0px 0px -24px 0px' });
  reveals.forEach(element => {
    element.classList.add('reveal');
    if (motion.matches) element.classList.add('is-visible');
    else revealObserver.observe(element);
  });

  buildMobileMethod();
  root.classList.add('story-ready');
  configure();
  window.addEventListener('scroll', () => {
    schedule();
    if (stageNavigation) {
      clearTimeout(navigationTimer);
      navigationTimer = setTimeout(finishStageNavigation, 180);
    }
  }, { passive: true });
  window.addEventListener('scrollend', finishStageNavigation);
  window.addEventListener('wheel', finishStageNavigation, { passive: true });
  window.addEventListener('touchstart', finishStageNavigation, { passive: true });
  window.addEventListener('pointerdown', finishStageNavigation, { passive: true });
  window.addEventListener('keydown', event => {
    if (['ArrowDown', 'ArrowUp', 'PageDown', 'PageUp', 'Home', 'End', ' '].includes(event.key)) finishStageNavigation();
  });
  window.addEventListener('resize', configure, { passive: true });
  window.addEventListener('pageshow', configure);
  roomy.addEventListener('change', configure);
  handheld.addEventListener('change', () => { setMenu(false); configure(); });
  motion.addEventListener('change', () => {
    if (motion.matches) reveals.forEach(element => element.classList.add('is-visible'));
    configure();
  });
  if ('ResizeObserver' in window) {
    const resize = new ResizeObserver(() => {
      if (parseFloat(getComputedStyle(root).fontSize) !== rootFontSize) fitNeeded = true;
      schedule(true);
    });
    chapters.forEach(element => resize.observe(element));
    resize.observe(document.querySelector('.highlights-section'));
    resize.observe(document.querySelector('main'));
  }
  document.fonts.ready.then(configure);
})();
