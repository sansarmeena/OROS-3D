// Real airborne LiDAR tile (swisstopo, Graubünden). Eight bytes per point: x, y, z in 2 mm steps, then shade + 256 * ground.
class TileScene{
  constructor(canvas,buf,opt={}){
    this.cv=canvas; const gl=this.gl=canvas.getContext('webgl2',{antialias:true,alpha:true,premultipliedAlpha:true,preserveDrawingBuffer:!!opt.keep}); if(!gl) throw Error('no webgl2');
    this.u=new Uint16Array(buf); this.n=this.u.length/4;
    const sh=(t,s)=>{const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);if(!gl.getShaderParameter(o,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(o));return o;};
    const p=this.p=gl.createProgram();
    gl.attachShader(p,sh(gl.VERTEX_SHADER,`#version 300 es
precision highp float; precision highp int;
in uvec4 a; uniform vec2 uView,uAt; uniform float uYaw,uEl,uSc,uSlice,uKeep,uLift,uDay,uPx,uN,uIn; out vec3 vC; out float vA;
void main(){
  vec3 q=vec3(a.xyz)/500.; float sh=float(a.w&255u)/255.; bool g=a.w>255u; float r=float(gl_VertexID)/uN; float rr=fract(r*977.13);
  float off=step(1.001,abs(q.x-110.)); vA=1.;
  float cut=smoothstep(rr*.6,rr*.6+.4,uSlice)*off; q.z-=cut*cut*46.; vA*=1.-cut;
  float gone=smoothstep(0.,.035,r-uKeep)*step(uKeep,.9999); vA*=1.-gone;
  float lift=g?0.:smoothstep(rr*.5,rr*.5+.5,uLift); q.z+=lift*lift*55.; vA*=1.-lift;
  float inn=smoothstep(rr*.6,rr*.6+.4,uIn); q.z+=(1.-inn)*(1.-inn)*70.; vA*=inn;
  q-=vec3(60.,60.,40.); float c=cos(uYaw),s=sin(uYaw); float xr=q.x*c-q.y*s, h=q.x*s+q.y*c, d=-xr;
  float up=q.z*cos(uEl)+d*sin(uEl), far=d*cos(uEl)-q.z*sin(uEl);
  vec2 px=uAt+vec2(h,up)*uSc; gl_Position=vec4(px/uView*2.-1.,far/260.,1.);
  gl_PointSize=vA<.02?0.:uPx*(g?1.12:1.)*(.4+.6*vA); if(vA<.02) gl_Position=vec4(2.,2.,2.,1.);
  vec3 ng=mix(vec3(.55,.17,.20),mix(vec3(.96,.47,.22),vec3(1.,.84,.60),smoothstep(.5,1.,sh)),smoothstep(0.,.6,sh)), nt=mix(vec3(.13,.26,.55),vec3(.58,.80,1.),sh);
  vec3 dg=vec3(.722,.271,.059), dt=mix(vec3(.36,.47,.68),vec3(.55,.66,.85),sh);
  float fog=smoothstep(-90.,110.,far)*.42*(1.-uDay);
  vC=mix(mix(g?ng:nt,vec3(.07,.149,.31),fog),g?dg:dt,uDay);
}`));
    gl.attachShader(p,sh(gl.FRAGMENT_SHADER,`#version 300 es
precision highp float; in vec3 vC; in float vA; out vec4 o; void main(){ vec2 c=gl_PointCoord-.5; if(dot(c,c)>.25) discard; o=vec4(vC*vA,vA); }`));
    gl.linkProgram(p); if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(p)); gl.useProgram(p);
    gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER,this.u,gl.STATIC_DRAW);
    const l=gl.getAttribLocation(p,'a'); gl.enableVertexAttribArray(l); gl.vertexAttribIPointer(l,4,gl.UNSIGNED_SHORT,0,0);
    gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA); this.loc={};
    this.sl=[]; for(let i=0;i<this.n;i++) if(Math.abs(this.u[i*4]/500-110)<=1) this.sl.push([i/this.n,this.u[i*4+1]/500,this.u[i*4+3]>255]);
    this.sl.sort((a,b)=>a[1]-b[1]);
  }
  count(keep){ let g=0,t=0,p=0,gap=0; for(const [r,s,G] of this.sl) if(r<keep){ if(G){g++;gap=Math.max(gap,s-p);p=s;} else t++; } return {g,t,gap:Math.max(gap,120-p)}; }
  // o: w,h,dpr, at:[x,y from bottom], sc px per metre, yaw, el, slice, keep, lift, day, in, px
  render(o){ const gl=this.gl,W=Math.round(o.w*o.dpr),H=Math.round(o.h*o.dpr); if(this.cv.width!==W||this.cv.height!==H){this.cv.width=W;this.cv.height=H;}
    gl.viewport(0,0,W,H); gl.clearColor(0,0,0,0); gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    const f=(k,...v)=>{const l=this.loc[k]??=gl.getUniformLocation(this.p,k); gl['uniform'+v.length+'f'](l,...v);};
    f('uView',o.w,o.h);f('uAt',...o.at);f('uYaw',o.yaw);f('uEl',o.el);f('uSc',o.sc);f('uSlice',o.slice);f('uKeep',o.keep);f('uLift',o.lift);f('uDay',o.day);f('uN',this.n);f('uIn',o.in??1);f('uPx',(o.px??Math.max(1.5,o.sc*.3))*o.dpr);
    gl.drawArrays(gl.POINTS,0,Math.min(this.n,Math.ceil(this.n*Math.min(1,o.keep+.04)))); }
}
const ease=(a,b,v)=>{v=Math.min(1,Math.max(0,(v-a)/(b-a)));return v*v*(3-2*v);}, mix=(a,b,t)=>a+(b-a)*t;
