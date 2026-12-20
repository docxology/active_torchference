(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const {runs, episodes, environment} = JSON.parse($('data').textContent);
  const palette = ['#1762bb','#b04024','#00816f','#804bb5','#b16d00','#a32f72','#3f5868'];
  const fmt = n => n == null ? 'Ended' : String(+n.toPrecision(5));
  const chart = $('chart'), legend = $('legend'), slider = $('step'), metric = $('metric'), episode = $('episode');
  const visible = new Set(runs.map(r=>r.seed));
  const rows = runs.map(({seed,traces},i) => {
    const starts = [];
    traces.timesteps.forEach((t,j)=>{ if(t === 0) starts.push(j); });
    starts.push(traces.timesteps.length);
    const button = document.createElement('button');
    button.style.setProperty('--seed', palette[i%palette.length]);
    button.onclick = () => {
      if (visible.has(seed)) {
        if (visible.size === 1) return;
        visible.delete(seed);
      } else visible.add(seed);
      draw();
    };
    legend.appendChild(button);
    return {seed, traces, starts, button, color:palette[i%palette.length]};
  });
  for(let i=0; i<episodes; i++) episode.add(new Option(i+1,i));
  const notes = {
    distance_to_goal:environment==='oscillator' ? 'Euclidean distance to the moving target.' :
      environment==='grid' ? 'Manhattan distance to the grid goal.' : 'Euclidean distance to the goal.',
    vfe:'Variational free energy immediately before the last belief update of each step.',
    efe:'Expected free energy recorded by the agent at each decision.'
  };
  function slices() {
    const ep = +episode.value;
    return rows.map(row=>({
      ...row, points:row.traces[metric.value].slice(row.starts[ep],row.starts[ep+1])
    }));
  }
  let plot;
  function draw(reset=false) {
    const series = slices();
    const width = Math.max(230,chart.clientWidth), height = chart.clientHeight;
    const left = 69, right = width-20, top = 18, bottom = height-33;
    let count = 0, min = Infinity, max = -Infinity;
    for(const {seed,points} of series) {
      if (!visible.has(seed)) continue;
      count = Math.max(count,points.length);
      for (const value of points) {
        min = Math.min(min,value);
        max = Math.max(max,value);
      }
    }
    if(min===max) {
      const pad = Math.max(.01,Math.abs(min)*.04);
      min-=pad; max+=pad;
    }
    const x = i => count===1 ? (left+right)/2 : left + (right-left)*i/(count-1);
    const y = value => top+(bottom-top)*((max-value)/(max-min));
    slider.max = count;
    slider.disabled = count===1;
    if (reset || +slider.value > count) slider.value = count;
    plot = {series,x,y,top,bottom,left,right,count};
    let svg = '';
    for (let i=0;i<=4;i++) {
      const v = min + (max-min)*i/4;
      svg += `<line x1="${left}" x2="${right}" y1="${y(v)}" y2="${y(v)}" stroke="#e0e6ee"/>
        <text x="${left-10}" y="${y(v)+4}" text-anchor="end">${+v.toPrecision(4)}</text>`;
    }
    // Keep both endpoints and prefer evenly spaced, readable integer ticks.
    const gap = Math.max(1, (count-1)/Math.max(1,Math.floor((right-left)/58)));
    const scale = Math.pow(10,Math.floor(Math.log10(gap)));
    const stride = [1,2,5,10].find(unit=>unit*scale>=gap)*scale;
    const ticks = new Set([0]);
    for(let step=stride;step<count;step+=stride) {
      if(step-1>=gap && count-step>=gap) ticks.add(step-1);
    }
    ticks.add(count-1);
    for(const j of ticks) {
      svg += `<text x="${x(j)}" y="${bottom+24}" text-anchor="middle">${j+1}</text>`;
    }
    for(const {seed,color,points} of series) {
      if(!visible.has(seed))continue;
      const line = points.map((v,i)=>x(i).toFixed(2)+','+y(v).toFixed(2)).join(' ');
      svg += `<polyline points="${line}" stroke="${color}" stroke-width="2.2" stroke-linejoin="round" fill="none"/>
        <circle cx="${x(points.length-1)}" cy="${y(points.at(-1))}" r="4" fill="${color}"/>`;
    }
    chart.innerHTML = svg+'<g id="marker"></g>';
    $('definition').textContent = notes[metric.value] +
      ' Select seeds to hide or show them. A dot marks the last observed step. Shorter traces stop without padding.';
    cursor();
  }
  function cursor() {
    const {series,x,y,top,bottom} = plot;
    const i = +slider.value-1, results = [];
    $('index').textContent = i+1;
    let dots = `<line x1="${x(i)}" x2="${x(i)}" y1="${top}" y2="${bottom}" stroke="#546375" stroke-dasharray="3,3"/>`;
    for (const {seed,points,button,color} of series) {
      const active = visible.has(seed), value = points[i];
      button.setAttribute('aria-pressed',active);
      button.setAttribute('aria-disabled',active && visible.size===1);
      button.textContent = 'Seed '+seed+'  ·  '+(active?fmt(value):'Hidden');
      if (!active) continue;
      results.push(button.textContent);
      if (value != null) dots += `<circle fill="${color}" stroke="white" stroke-width="2"
        cx="${x(i)}" cy="${y(value)}" r="5.5"/>`;
    }
    $('marker').innerHTML = dots;
    $('values').textContent = 'Step '+(i+1)+'. '+results.join(', ');
  }
  chart.addEventListener('pointermove',e=>{
    if(e.pointerType==='mouse') point(e);
  });
  chart.addEventListener('click',point);
  function point(e) {
    const {left,right,count} = plot;
    slider.value = 1+Math.round((e.clientX-chart.getBoundingClientRect().left-left)/(right-left)*(count-1));
    cursor();
  }
  slider.oninput=cursor;
  metric.onchange=()=>draw();
  episode.onchange=()=>draw(true);
  $('all').onclick=()=>{for (const row of rows) visible.add(row.seed); draw();};
  $('csv').onclick=()=>{
    const keys=['seed','total_steps','distance_mean','terminal_distance_mean','vfe_mean','efe_mean','goal_rate'];
    const csv = [keys.join(','),...runs.map(run=>keys.map(k=>run[k]).join(','))].join('\r\n')+'\r\n';
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));
    a.download = 'study-seeds.csv';
    a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  };
  document.querySelector('.interactive').hidden = $('csv').hidden = false;
  draw(true);
  new ResizeObserver(()=>draw()).observe(chart);
})();
