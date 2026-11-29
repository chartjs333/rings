const el = id => document.getElementById(id);
const canvas = el('view'), slider = el('time'), button = el('play');
let yaw = 0, pitch = 0, zoom = 1, playing = false, serial = 0, pending = false;
let render = () => {}, lastTime = 0, carry = 0;
async function request(path) {
  const response = await fetch(path);
  if (!response.ok) throw Error('Ошибка чтения: ' + path);
  return response;
}

async function start() {
  const info = await (await request('/info')).json();
  const coords = new Float32Array(await (await request('/positions')).arrayBuffer());
  const gl = canvas.getContext('webgl', {antialias:true});
  if (!gl) throw Error('Браузеру требуется WebGL.');
  const program = gl.createProgram();
  function shader(type, source) {
    const s = gl.createShader(type);
    gl.shaderSource(s, source); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s));
    gl.attachShader(program,s);
  }
  shader(gl.VERTEX_SHADER, `attribute vec3 pos; attribute float amp;
    uniform vec2 angle, aspect; uniform float scale, factor, floorAmp; uniform mediump float lit;
    varying mediump float strength;
    void main(){
      float x=cos(angle.x)*pos.x+sin(angle.x)*pos.z;
      float z=-sin(angle.x)*pos.x+cos(angle.x)*pos.z;
      float y=cos(angle.y)*pos.y-sin(angle.y)*z;
      float depth=sin(angle.y)*pos.y+cos(angle.y)*z;
      gl_Position=vec4(vec2(x,y)*aspect*scale/(1.0-depth*0.16),depth*0.2,1.);
      strength=clamp(amp/(amp+floorAmp),0.,1.);
      gl_PointSize=factor*mix(1.2,3.5+strength*3.,lit);
    }`);
  shader(gl.FRAGMENT_SHADER, `precision mediump float; uniform float lit; varying mediump float strength;
    void main(){if(distance(gl_PointCoord,vec2(.5))>.5)discard;
      gl_FragColor=lit<.5?vec4(.28,.53,.64,.18):vec4(mix(vec3(.52,.20,.035),vec3(1.,.96,.62),strength),1.);}`);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  const u = name => gl.getUniformLocation(program,name);
  const pos = gl.getAttribLocation(program,'pos'), amp = gl.getAttribLocation(program,'amp');
  const bg = gl.createBuffer(), fg = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER,bg); gl.bufferData(gl.ARRAY_BUFFER,coords,gl.STATIC_DRAW);
  gl.enableVertexAttribArray(pos); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
  gl.uniform1f(u('floorAmp'),Math.max(info.threshold,0.000001)*4);
  let count = 0;
  render = () => {
    const d = Math.min(devicePixelRatio,2), w = Math.max(1,Math.round(canvas.clientWidth*d)), h = Math.max(1,Math.round(canvas.clientHeight*d));
    if (canvas.width!==w || canvas.height!==h) {canvas.width=w; canvas.height=h;}
    gl.viewport(0,0,w,h); gl.clearColor(.027,.054,.075,1); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform2f(u('angle'),yaw,pitch); gl.uniform2f(u('aspect'),Math.min(1,h/w),Math.min(1,w/h));
    gl.uniform1f(u('scale'),zoom*.82); gl.uniform1f(u('factor'),d);
    gl.bindBuffer(gl.ARRAY_BUFFER,bg); gl.vertexAttribPointer(pos,3,gl.FLOAT,false,0,0);
    gl.disableVertexAttribArray(amp); gl.vertexAttrib1f(amp,0); gl.uniform1f(u('lit'),0);
    gl.drawArrays(gl.POINTS,0,coords.length/3);
    if (count) {
      gl.bindBuffer(gl.ARRAY_BUFFER,fg); gl.vertexAttribPointer(pos,3,gl.FLOAT,false,16,0);
      gl.enableVertexAttribArray(amp); gl.vertexAttribPointer(amp,1,gl.FLOAT,false,16,12);
      gl.uniform1f(u('lit'),1); gl.drawArrays(gl.POINTS,0,count);
    }
  };
  for (const name of info.channels) el('channel').add(new Option(name));
  el('recording').textContent=info.recording; slider.max=info.samples;
  el('legend').textContent=info.amplitude?'Янтарные точки — активные нейроны. Чем выше амплитуда, тем ярче точка.':'Янтарные точки — выше порога. В этой записи сохранены только переключения.';
  let generation=0;
  function pause(){generation++;playing=false;button.textContent='▶ Пуск';}
  async function frame() {
    const ticket=++serial, t=Number(slider.value), c=el('channel').selectedIndex;
    const data=new Float32Array(await (await request('/frame?c='+c+'&t='+t)).arrayBuffer());
    if(ticket!==serial)return;
    count=data.length/4; gl.bindBuffer(gl.ARRAY_BUFFER,fg); gl.bufferData(gl.ARRAY_BUFFER,data,gl.DYNAMIC_DRAW);
    el('clock').textContent=t+' / '+info.samples+' мс';
    el('status').textContent='Активных нейронов: '+count.toLocaleString('ru-RU');
    render();
  }
  function error(e){pause();el('status').textContent=e.message;}
  async function tick(now,token){
    if(!playing || token!==generation)return;
    carry+=(now-lastTime)*Number(el('speed').value); lastTime=now;
    const advance=Math.floor(carry);
    if(advance && !pending){
      carry-=advance; slider.value=Math.min(info.samples,Number(slider.value)+advance);
      pending=true;
      try{await frame();}catch(e){error(e);}finally{pending=false;}
      if(token===generation && Number(slider.value)>=info.samples)pause();
    }
    if(playing && token===generation)requestAnimationFrame(now=>tick(now,token));
  }

  button.onclick=()=>{if(playing){pause();return;} if(Number(slider.value)>=info.samples)slider.value=0;
    playing=true;button.textContent='Ⅱ Пауза';lastTime=performance.now();carry=0;
    const token=++generation; requestAnimationFrame(now=>tick(now,token));};
  slider.oninput=el('channel').onchange=()=>{pause();frame().catch(error);};
  let pointer;
  canvas.onpointerdown=e=>{pointer=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);};
  canvas.onpointermove=e=>{if(pointer){yaw+=(e.clientX-pointer[0])*.008;pitch+=(e.clientY-pointer[1])*.008;pointer=[e.clientX,e.clientY];render();}};
  canvas.onlostpointercapture=()=>{pointer=null;};
  canvas.onwheel=e=>{e.preventDefault();zoom=Math.max(.2,Math.min(12,zoom*Math.exp(-e.deltaY*.001)));render();};
  el('reset').onclick=()=>{yaw=pitch=0;zoom=1;render();};
  new ResizeObserver(render).observe(canvas);await frame();button.disabled=false;
}
start().catch(e=>{el('status').textContent=e.message;});
