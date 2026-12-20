(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const {pairs,metrics,episodes} = JSON.parse($('data').textContent);
  const available = Object.keys(metrics).filter(key => metrics[key]);
  const metric = $('metric'), order = $('order'), episode = $('episode');
  const plot = $('plot'), trace = $('trace'), step = $('step');
  const fmt = value => value == null ? 'Ended' : String(+value.toPrecision(5));
  const signed = value => value > 0 ? '+'+fmt(value) : fmt(value);
  const notes = {
    terminal_distance_mean:'Each episode contributes its final distance once, even if it stopped early.',
    distance_mean:'Mean over all recorded steps within each seed. Longer episodes carry more weight.',
    total_steps:'Number of transitions across all episodes for each seed.',
    goal_rate:'Fraction of episodes reaching the goal, from 0 to 1. Timeouts alone do not count.',
    vfe_mean:'Mean of the last pre-update variational free energy recorded at each step.',
    efe_mean:'Mean expected free energy recorded across all decisions.'
  };
  const leftColor='#145ba8', rightColor='#bd4d20';
  let selected, chart;
  for(const key of available) metric.add(new Option(metrics[key].label,key));
  metric.value='terminal_distance_mean';
  for(let i=0;i<episodes;i++) episode.add(new Option(i+1,i));

  function sorted() {
    const change = i => pairs[i].deltas[metric.value];
    const score = {seed:i=>i, signed:change, magnitude:i=>-Math.abs(change(i))}[order.value];
    return pairs.map((_,i)=>i).sort((a,b)=>score(a)-score(b));
  }

  function seedList() {
    const m = metrics[metric.value], {delta} = m;
    const scale = Math.max(Math.abs(delta.min),Math.abs(delta.max)) || 1;
    $('seeds').innerHTML = sorted().map(i=>{
      const pair = pairs[i], diff = pair.deltas[metric.value];
      const half = diff / scale * 50;
      return `<button class="seed" data-i="${i}" aria-pressed="${i===selected}">
        <span>${pair.seed}</span><span class="bar"><i style="width:${Math.abs(half)}%;left:${50+Math.min(0,half)}%;background:${half<0?leftColor:rightColor}"></i></span>
        <span>${signed(diff)}</span></button>`;
    }).join('');
    $('signs').innerHTML = `<span>${delta.negative} negative</span><span>${delta.zero} unchanged</span><span>${delta.positive} positive</span>`;
  }

  function sensitivity() {
    const m = metrics[metric.value], without = m.without;
    const lo = without.reduce((a,b)=>Math.min(a,b)), hi = without.reduce((a,b)=>Math.max(a,b));
    const scale = Math.max(Math.abs(lo),Math.abs(hi)) || 1;
    const x = v => lo===hi ? 50 : 4+92*((v/scale-lo/scale)/(hi/scale-lo/scale));
    const points = without.map((v,i) =>
      `<circle cx="${x(v)}%" cy="21" r="4" fill="#8aa6bb"><title>Omit ${pairs[i].seed} · ${signed(v)}</title></circle>`);
    $('without').innerHTML = `<svg role="img" aria-label="Mean changes range from ${signed(lo)} to ${signed(hi)}">
      <line x1="4%" x2="96%" y1="21" y2="21" stroke="#aebdca"/>${points.join('')}
      <circle cx="${x(without[selected])}%" cy="21" r="7" stroke="white" stroke-width="2" fill="#123c76"/></svg>
      <div class="line"><span>${signed(lo)}</span><span>${signed(hi)}</span></div>
      <p>Without seed ${pairs[selected].seed}, mean change is <strong>${signed(without[selected])}</strong>.</p>`;
  }

  function summary(reset) {
    const m = metrics[metric.value], d = m.delta;
    const cards = [['Mean change',signed(d.mean),'Right − left'],['Left',fmt(m.left),'Mean across seeds'],
      ['Right',fmt(m.right),'Mean across seeds'],['Median change',signed(m.median),'SD of changes · '+fmt(d.std)]];
    $('cards').innerHTML = cards.map(([title,v,note]) =>
      `<article><span>${title}</span><strong>${v}</strong><small>${note}</small></article>`).join('');
    $('meaning').textContent = notes[metric.value];
    if(reset) {
      selected = sorted()[0];
      trace.value = {vfe_mean:'vfe',efe_mean:'efe'}[metric.value] || 'distance_to_goal';
    }
    seedList();
    detail(reset);
  }

  function detail(reset) {
    const p = pairs[selected], key = metric.value;
    $('selection').textContent = 'Seed '+p.seed;
    $('values').innerHTML = `<span>Left<b class="left">${fmt(p.left[key])}</b></span>
      <span>Right<b class="right">${fmt(p.right[key])}</b></span>
      <span>Change<b>${signed(p.deltas[key])}</b></span>`;
    sensitivity();
    draw(reset);
  }

  function segment(run) {
    const {traces} = run, ep = +episode.value;
    const start = [];
    traces.timesteps.forEach((t,i)=>{ if(!t) start.push(i); });
    return traces[trace.value].slice(start[ep],start[ep+1]);
  }

  function draw(reset=false) {
    const pair=pairs[selected], a=segment(pair.left), b=segment(pair.right);
    const count=Math.max(a.length,b.length), l=65, r=Math.max(l+80,plot.clientWidth-14);
    const top=16, bottom=plot.clientHeight-30;
    step.max=count;
    step.disabled=count===1;
    if(reset || +step.value>count) step.value=count;
    const x=i=>count===1?(l+r)/2:l+i*(r-l)/(count-1);
    let min=Infinity,max=-Infinity;
    for(const data of [a,b]) for(const v of data) { min=Math.min(min,v); max=Math.max(max,v); }
    const y=v=>min===max?(top+bottom)/2:top+(bottom-top)*(max-v)/(max-min);
    let svg='';
    for(let i=0;i<(min===max?1:5);i++){
      const v = min+(max-min)*i/4;
      svg+=`<line x1="${l}" x2="${r}" y1="${y(v)}" y2="${y(v)}" stroke="#dae4ec"/>
        <text x="${l-9}" y="${y(v)+4}" text-anchor="end">${+v.toPrecision(4)}</text>`;
    }
    const ticks=Math.min(count,Math.max(2,Math.floor((r-l)/55)));
    for(let i=0;i<ticks;i++) {
      const j=ticks===1?0:Math.round(i*(count-1)/(ticks-1));
      svg+=`<text x="${x(j)}" y="${bottom+23}" text-anchor="middle">${j+1}</text>`;
    }
    for(const [points,color,line] of [[a,leftColor,'none'],[b,rightColor,'6 4']]){
      const coords=points.map((v,i)=>x(i).toFixed(2)+','+y(v).toFixed(2)).join(' ');
      svg+=`<polyline points="${coords}" fill="none" stroke="${color}" stroke-width="2.4" stroke-dasharray="${line}"/>
        <circle cx="${x(points.length-1)}" cy="${y(points.at(-1))}" r="4" fill="${color}"/>`;
    }
    plot.innerHTML=svg+'<g id="focus"></g>';
    chart={a,b,x,y,l,r,count,top,bottom};
    scrub();
  }
  function scrub() {
    const {a,b,x,y,top,bottom}=chart, i=+step.value-1;
    let cursor=`<line x1="${x(i)}" y1="${top}" x2="${x(i)}" y2="${bottom}" stroke="#627d96" stroke-dasharray="3 3"/>`;
    for(const [v,color] of [[a[i],leftColor],[b[i],rightColor]]) {
      if(v!=null)cursor+=`<circle cx="${x(i)}" cy="${y(v)}" fill="${color}" r="5" stroke="white" stroke-width="1.5"/>`;
    }
    $('focus').innerHTML=cursor;
    $('stepNo').textContent=i+1;
    const diff = a[i]!=null&&b[i]!=null ? signed(b[i]-a[i]) : 'No pair';
    $('cursor').innerHTML=`<span class="left">Left ${fmt(a[i])}</span><span class="right">Right ${fmt(b[i])}</span><span>Δ ${diff}</span>`;
  }
  function point(e) {
    const {r,l,count}=chart;
    step.value=1+Math.round((e.clientX-plot.getBoundingClientRect().left-l)*(count-1)/(r-l));
    scrub();
  }
  $('seeds').onclick=e=>{
    const button=e.target.closest('button[data-i]');
    if(!button)return;
    selected=+button.dataset.i;
    for(const b of $('seeds').children) b.setAttribute('aria-pressed',b===button);
    detail(true);
  };
  $('csv').onclick=()=>{
    const fields=available.flatMap(k=>['left_'+k,'right_'+k,'delta_'+k,'mean_without_seed_'+k]);
    const data=pairs.map((p,i)=>[p.seed,...available.flatMap(k=>
      [p.left[k],p.right[k],p.deltas[k],metrics[k].without[i]])]);
    const content=[['seed',...fields],...data].map(row=>row.join(',')).join('\r\n')+'\r\n';
    const link=document.createElement('a');
    link.download='paired-seeds.csv';
    link.href=URL.createObjectURL(new Blob([content],{type:'text/csv;charset=utf-8'}));
    link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  };
  plot.onpointermove=e=>{if(e.pointerType==='mouse')point(e);};
  plot.onclick=point;
  step.oninput=scrub;
  metric.onchange=()=>summary(true);
  order.onchange=seedList;
  episode.onchange=()=>draw(true);
  trace.onchange=()=>draw();
  $('interactive').hidden=false;
  summary(true);
  new ResizeObserver(()=>draw()).observe(plot);
})();
