// The outline, chapter and term animations share their transcript with Search.
(() => {
  'use strict';
  const ink = '#f2f9fc', sky = '#83bcff', mint = '#60e7d8', gold = '#ffcd77';
  const pen = document.createElement('canvas').getContext('2d');
  const family = '"Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif';
  const stamp = s => Math.floor(s/60) + ':' + String(Math.floor(s)%60).padStart(2,'0');
  function svg(parent, tag, attrs) {
    const element = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
    parent.append(element);
    return element;
  }
  const line = (parent, x1, y1, x2, y2, stroke = '#446d81', width = 1.5, style = '') =>
    svg(parent, 'line', {x1, y1, x2, y2, stroke, 'stroke-width':width, class:style});
  const dot = (parent, cx, cy, r, fill, stroke = 'none', width = 1) =>
    svg(parent, 'circle', {cx, cy, r, fill, stroke, 'stroke-width':width});

  // Fit each block as a whole. Balance short labels and keep punctuation with the previous line.
  function block(group, text, x, y, width, height, size, color, bold = false, anchor = 'start') {
    const weight = bold ? 700 : 400;
    const lines = [];
    const label = anchor === 'middle';
    const scale = label ? 1.18 : 1.42;
    for (; size >= 10; size--) {
      pen.font = weight + ' ' + size + 'px ' + family;
      lines.length = 0;
      const length = s => pen.measureText(s).width;
      for (let part of text.split('\n')) {
        part = part.trim();
        const balance = label && length(part) > width ? length(part) / Math.ceil(length(part)/width) + size*.55 : width;
        const limit = Math.min(width, balance);
        while (part && length(part) > width) {
          let n = 1;
          while (n < part.length && length(part.slice(0,n+1)) <= limit) n++;
          if (/[，。？！、）”】；：]/.test(part[n])) {
            if (length(part.slice(0,n+1)) <= width) n++;
            else n = Math.max(1,n-1);
          }
          if (n > 2 && /[（“【]/.test(part[n-1])) n--;
          if (/[a-zA-Z0-9]/.test(part[n-1]) && /[a-zA-Z0-9]/.test(part[n])) {
            const word = part.slice(0,n).search(/[a-zA-Z0-9]+$/);
            if (word > 0) n = word;
          }
          lines.push(part.slice(0,n).trim());
          part = part.slice(n).trim();
        }
        if (part) lines.push(part);
      }
      if (lines.length * size * scale <= height) break;
    }
    lines.forEach((s,i) => {
      const baseline = y + (i - (lines.length-1)/2) * size * scale + .34 * size;
      svg(group,'text',{x,y:baseline,fill:color,'font-size':size,'font-weight':weight,
        'text-anchor':anchor}).textContent = s;
    });
  }

  function graph(scene, clip, compact) {
    const kind = {s:'学科', c:'章节', t:'概念'}[clip.key[0]];
    if (!compact) {
      block(scene,clip.series,50,46,820,60,23,mint,true);
      block(scene,kind+'图谱　 '+clip.page+' / '+clip.pages,1102,46,210,60,21,'#bcd1df',false,'end');
      line(scene,50,86,1102,86);
      line(scene,620,127,620,565);
    }
    const points = clip.nodes.map((id,i) => {
      const a = i*2*Math.PI/clip.nodes.length;
      const x = 306 + 201*Math.sin(a), y = 327 - 193*Math.cos(a);
      const ray = line(scene,306,327,x,y);
      return {x,y,ray,id,index:clip.frames.findIndex(frame => frame[0] === id)};
    });
    const halo = dot(scene,306,327,77,'none',gold,2);
    dot(scene,306,327,72,'#082638','#32b6b6',1.8);
    block(scene,clip.title,306,327,126,100,compact ? 22 : 19,mint,true,'middle');
    for (const point of points) {
      const {x,y,index} = point;
      const label = point.label = svg(scene,'g',{class:'motion-label'});
      dot(label,x,y,12,'#081f31');
      point.marker = dot(label,x,y,7,sky);
      // Adjacent labels in a nine-node ring have 137 px of clearance at the bottom.
      const bottom = y > 472 && points.length >= 8;
      block(label,clip.frames[index][2],x,y+(compact ? 43 : 39),bottom ? 130 : 148,
        compact ? 64 : bottom ? 55 : 60,compact ? 21 : 17,'currentColor',true,'middle');
    }
    return active => {
      halo.setAttribute('opacity',active ? 0 : 1);
      for (const {id,ray,label,marker} of points) {
        const on = active === id;
        ray.setAttribute('stroke',on ? gold : '#446d81');
        ray.setAttribute('stroke-width',on ? 2.8 : 1.4);
        ray.setAttribute('class',on ? 'motion-ray' : '');
        label.classList.toggle('is-focus',on);
        marker.setAttribute('fill',on ? ink : (clip.key[0] === 't' ? sky : mint));
        marker.setAttribute('stroke',on ? gold : 'none');
        marker.setAttribute('stroke-width',on ? 5 : 0);
      }
    };
  }

  function arrow(g,x,y,dx,dy) {
    const head = svg(g,'g',{transform:'translate('+x+' '+y+') rotate('+Math.atan2(dy,dx)*180/Math.PI+')'});
    const n = Math.hypot(dx,dy);
    line(head,0,0,n-4,0,gold,3);
    svg(head,'path',{d:'M'+n+' 0 l -9 -5 v10 Z',fill:gold});
  }
  function illustrate(g, example, phases, compact) {
    const levels = !phases && example[0] === '能级';
    const caption = (s,x) => block(g,s,x,compact && levels ? 429 : 377,132,34,compact ? 20 : 18,ink,false,'middle');
    if (phases) {
      ['0','a','2a','3a'].forEach((s,i) => {
        const x = 732 + 102*i, a = Math.PI*i/2;
        dot(g,x,298,40,'none','#478392',2);
        arrow(g,x,298,40*Math.cos(a),-40*Math.sin(a));
        caption(s,x);
      });
    } else if (levels) {
      [1,2,15].forEach((n,i) => {
        const x = 750 + 136*i;
        for (let j=1;j<=n;j++) {
          const y = 297 + (compact ? 105 : 58)*Math.cos(Math.PI*j/(n+1));
          line(g,x-35,y,x+35,y,i === 2 ? mint : gold,compact ? 2.6 : 1.5);
        }
        caption(n+' 个原子',x);
      });
    } else if (example[0] === '受力') {
      [1,-1].forEach((sign,i) => {
        const x = 778 + 214*i;
        line(g,x-80,239,x-80,349);
        line(g,x-80,349,x+80,349);
        block(g,'E',x-99,247,20,27,16,ink);
        block(g,'R',x+85,349,20,27,16,ink);
        const y = z => 295 + sign*(42-85*(z/73)**2);
        svg(g,'path',{d:'M'+(x-73)+' '+y(-73)+' Q'+x+' '+(295+127*sign)+' '+(x+73)+' '+y(73),
          stroke:mint,fill:'none','stroke-width':3});
        for (const z of [-41,41]) arrow(g,x+z,y(z),-sign*Math.sign(z)*29,0);
        caption(i ? '极大值' : '极小值',x);
      });
    } else {
      const w = 434/example.length;
      example.forEach((item,i) => {
        const x = 666 + (i+.5)*w;
        const [label,value] = item.split(',');
        if (i) line(g,x-w/2,266,x-w/2,352);
        block(g,label,x,285,w-12,43,21,ink,false,'middle');
        block(g,value,x,335,w-12,51,25,mint,true,'middle');
      });
    }
  }
  function frame(group,clip,index,highlight,compact,chart) {
    const [node,tag,title] = clip.frames[index];
    const text = clip.cues[index][2];
    const diagram = tag === '例子' || tag === '跨原胞的相位';
    highlight(diagram ? clip.frames[index-1][0] : node);
    group.replaceChildren();
    chart.setAttribute('display',compact && diagram ? 'none' : 'inline');
    // In a narrow column the existing HTML caption carries the explanation.
    // Use a fixed-size canvas so a change of cue never moves the controls.
    if (compact && !diagram) return;
    if (compact) {
      block(group,title,308,161,568,85,29,gold,true,'middle');
      const art = svg(group,'g',{transform:'translate(308 365) scale(1.26) translate(-885 -297)'});
      illustrate(art,clip.example,tag === '跨原胞的相位',true);
      return;
    }
    const panel = svg(group,'g',{class:'motion-panel'});
    if (diagram) {
      block(panel,tag,667,133,436,48,21,mint,true);
      block(panel,title,667,194,438,73,29,gold,true);
      illustrate(panel,clip.example,tag === '跨原胞的相位');
      block(panel,text,667,499,440,196,23,ink);
    } else if (!tag && text.includes('\n')) {
      const cut = text.indexOf('\n');
      block(panel,title,667,161,438,100,32,gold,true);
      block(panel,text.slice(0,cut),667,318,440,210,25,ink);
      line(panel,667,437,1104,437);
      block(panel,text.slice(cut+1),667,516,440,140,24,mint);
    } else {
      if (tag) block(panel,tag,667,151,440,59,21,mint,true);
      block(panel,title,667,tag ? 234 : 183,440,103,32,gold,true);
      block(panel,text,667,tag ? 431 : 403,440,tag ? 278 : 324,25,ink);
    }
  }

  function create(clip, start, onCue) {
    const root = document.createElement('div');
    root.className = 'lesson-motion';
    root.tabIndex = 0;
    root.setAttribute('role','group');
    root.setAttribute('aria-label',clip.title + ' · 动画讲解，空格播放或暂停，左右键快进或快退');
    const scene = svg(root,'svg',{viewBox:'0 0 1152 605','aria-hidden':'true','font-family':family});
    const chart = svg(scene,'g',{});
    let compact, highlight, drawn = -1;
    const panel = svg(scene,'g',{});
    // A portrait screen has room below the diagram for a readable transcript.
    const portrait = matchMedia('(orientation: portrait)');
    const transcript = document.createElement('div');
    transcript.className = 'motion-reading';
    const title = document.createElement('strong');
    const body = document.createElement('div');
    transcript.append(title,body);
    root.append(transcript);
    const bar = document.createElement('div');
    bar.className = 'motion-controls';
    root.append(bar);
    function control(name, label, value) {
      const element = document.createElement(name);
      if (label) element.setAttribute('aria-label',label);
      if (name === 'button') element.type = 'button';
      if (value) element.textContent = value;
      bar.append(element);
      return element;
    }
    const toggle = control('button','播放');
    const timer = control('span');
    const range = control('input','播放进度');
    range.type = 'range';
    range.min = 0;
    range.max = clip.duration;
    range.step = '0.1';
    const rate = control('button','播放速度','1×');
    const full = control('button','全屏','⛶');
    let position = 0, current = -1, ticker = 0, last = 0, speed = 1;
    function seek(time) {
      last = performance.now();
      position = Math.max(0,Math.min(time,clip.duration));
      const i = clip.cues.findLastIndex(([at]) => at <= position);
      if (i !== current) {
        current = i;
        sizeChanged();
        onCue(i);
      }
      range.value = position;
      const clock = stamp(position)+' / '+stamp(clip.duration);
      if (timer.textContent !== clock) {
        timer.textContent = clock;
        range.setAttribute('aria-valuetext',clock);
      }
      if (position >= clip.duration) pause();
    }
    function pause() {
      clearInterval(ticker);
      ticker = 0;
      root.classList.remove('is-running');
      toggle.textContent = '▶';
      toggle.setAttribute('aria-label',position >= clip.duration ? '重播' : '播放');
    }
    function play() {
      if (ticker) return;
      if (position >= clip.duration) seek(0);
      toggle.textContent = 'Ⅱ';
      toggle.setAttribute('aria-label','暂停');
      root.classList.add('is-running');
      last = performance.now();
      ticker = setInterval(() => seek(position+(performance.now()-last)*speed/1000),150);
    }
    range.oninput = () => seek(Number(range.value));
    toggle.onclick = scene.onclick = () => ticker ? pause() : play();
    rate.onclick = () => {
      speed = speed === 2 ? .75 : speed+.25;
      rate.textContent = speed+'×';
      rate.setAttribute('aria-label','播放速度 '+speed+' 倍');
    };
    function sizeChanged() {
      const expanded = document.fullscreenElement === root || root.classList.contains('expanded');
      full.setAttribute('aria-label',expanded ? '退出全屏' : '全屏');
      const stacked = expanded && portrait.matches;
      const small = stacked || (!expanded && root.clientWidth > 0 && root.clientWidth < 760);
      const [,tag,heading] = clip.frames[current];
      root.classList.toggle('is-stacked',stacked);
      if (small !== compact) {
        compact = small;
        root.classList.toggle('is-diagram',compact);
        scene.setAttribute('viewBox', compact ? '0 100 617 498' : '0 0 1152 605');
        chart.replaceChildren();
        highlight = graph(chart,clip,compact);
        drawn = -1;
      }
      if (current !== drawn) {
        frame(panel,clip,current,highlight,compact,chart);
        drawn = current;
      }
      if (stacked && body.textContent !== clip.cues[current][2]) {
        title.textContent = tag === '例子' || tag === '跨原胞的相位' ? '' : heading;
        body.textContent = clip.cues[current][2];
        transcript.scrollTop = 0;
      }
    }
    full.onclick = async () => {
      if (document.fullscreenElement === root) return document.exitFullscreen();
      if (!portrait.matches && !root.classList.contains('expanded') && root.requestFullscreen) {
        try { await root.requestFullscreen(); return; } catch { /* In-page fallback on mobile. */ }
      }
      root.classList.toggle('expanded');
      sizeChanged();
    };
    root.onkeydown = event => {
      if (event.key === 'Escape') { root.classList.remove('expanded'); sizeChanged(); }
      if (event.target === range || event.target.tagName === 'BUTTON') return;
      if (event.key === ' ') toggle.onclick();
      else if (event.key === 'ArrowRight') seek(position+5);
      else if (event.key === 'ArrowLeft') seek(position-5);
      else return;
      event.preventDefault();
    };
    portrait.addEventListener('change',sizeChanged);
    document.addEventListener('fullscreenchange',sizeChanged);
    pause();
    seek(start);
    const resize = typeof ResizeObserver === 'function' ? new ResizeObserver(sizeChanged) : null;
    resize?.observe(root);
    return {element:root,seek,play,time:() => position,destroy() {
      pause();
      resize?.disconnect();
      portrait.removeEventListener('change',sizeChanged);
      document.removeEventListener('fullscreenchange',sizeChanged);
    }};
  }
  window.LessonMotion = {create};
})();
