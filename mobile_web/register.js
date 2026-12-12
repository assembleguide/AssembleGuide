// 현장 few-shot 등록 (server/register.py, 트러블슈팅 56). 홈 화면에 등록된 블록 목록 + '블록 등록' 화면.
// 등록 화면은 자기 카메라를 따로 켜고, 판정 스트림과 같은 9:16 가운데 크롭(1080x1920)으로 서버에 보낸다.
(function(root){
  'use strict';
  const DEVICE='phone_live';
  const $=id=>document.getElementById(id);
  const api=root.AssemblyAPI;
  let stream=null;
  function url(path,params){
    const q=new URLSearchParams(Object.assign({device:DEVICE},params||{}));
    const key=new URLSearchParams(location.search||'').get('key');
    if(key!==null)q.set('key',key);
    return `${path}?${q}`;
  }
  function say(text,bad){const s=$('regStatus');s.textContent=text;s.style.color=bad?'#ff8a80':'';}
  async function call(method,path,params,body){
    const r=await fetch(url(path,params),{method,body,headers:body?{'Content-Type':'image/jpeg'}:{}});
    let j={};try{j=await r.json();}catch(e){}
    if(!r.ok)throw Error(j.detail||`서버 오류 ${r.status}`);
    return j;
  }
  function snap(){
    const v=$('regVideo');
    if(!stream||!v.videoWidth)throw Error('먼저 카메라를 켜 주세요.');
    const r=api.crop(v.videoWidth,v.videoHeight),c=document.createElement('canvas');
    c.width=api.WIDTH;c.height=api.HEIGHT;
    c.getContext('2d').drawImage(v,r.sx,r.sy,r.sw,r.sh,0,0,api.WIDTH,api.HEIGHT);
    return new Promise((ok,no)=>c.toBlob(b=>b?ok(b):no(Error('JPEG 인코딩 실패')),'image/jpeg',0.9));
  }
  function tag(role){return role==='new'?' (새 블록)':role==='live'?' (앱에서 추가)':'';}
  function listHtml(j){
    return j.blocks.map(b=>`<div><b>${b.id}</b>${tag(b.role)} · ${b.active}${b.live?` · 현장 ${b.live}장`:''}</div>`).join('');
  }
  async function refresh(){
    try{
      const j=await call('GET','/register/status');
      $('homeRegList').innerHTML=listHtml(j);
      $('regList').innerHTML=listHtml(j)+`<div>현장 사진 ${j.min_shots}장 이상이면 그 사진(최근 ${j.shots}장)으로 등록</div>`;
      const sel=$('regBlock'),cur=sel.value;
      sel.innerHTML='';
      for(const b of j.blocks){const o=document.createElement('option');o.value=b.id;o.textContent=b.id+tag(b.role);sel.appendChild(o);}
      if(cur&&j.blocks.some(b=>b.id===cur))sel.value=cur;
      $('regShot').disabled=!(j.empty_ready&&stream);
    }catch(e){const t='등록 목록을 못 불러옴: '+e.message;$('homeRegList').textContent=t;$('regList').textContent=t;}
  }
  function stopCamera(){if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;$('regVideo').srcObject=null;$('regEmpty').disabled=true;$('regShot').disabled=true;}
  async function startCamera(){
    stopCamera();say('카메라 연결 중…');
    if(!isSecureContext||!navigator.mediaDevices?.getUserMedia)throw Error('카메라는 HTTPS 또는 localhost 접속이 필요합니다.');
    stream=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:'environment'},width:{ideal:1080},height:{ideal:1920},aspectRatio:{ideal:9/16}}});
    const v=$('regVideo');v.srcObject=stream;await v.play();
    $('regEmpty').disabled=false;say('판을 비우고 ① 빈 판 찍기');
  }
  function open(){$('gallery').hidden=true;$('regScreen').hidden=false;window.scrollTo(0,0);refresh();}
  function close(){stopCamera();$('regScreen').hidden=true;$('gallery').hidden=false;say('');$('regPreview').hidden=true;refresh();}
  async function busy(btn,fn){btn.disabled=true;try{await fn();}catch(e){say(e.message,true);}finally{btn.disabled=false;refresh();}}
  function init(){
    if(!$('regScreen'))return;
    $('openRegister').onclick=open;
    $('regBack').onclick=close;
    $('regCamera').onclick=()=>busy($('regCamera'),startCamera);
    $('regEmpty').onclick=()=>busy($('regEmpty'),async()=>{say('빈 판 찍는 중…');const j=await call('POST','/register/empty',{},await snap());say(j.message);});
    $('regShot').onclick=()=>busy($('regShot'),async()=>{const b=$('regBlock').value;say(`${b} 찍는 중…`);const j=await call('POST','/register/shot',{block:b},await snap());say(j.message);const im=$('regPreview');if(j.preview){im.src=j.preview;im.hidden=false;}});
    $('regAdd').onclick=()=>busy($('regAdd'),async()=>{const id=$('regNewId').value.trim().toUpperCase().replace('X','x');if(!id)throw Error('새 블록 ID 를 써 주세요 (예 R2x3S)');const j=await call('POST','/register/block',{block:id});$('regNewId').value='';await refresh();$('regBlock').value=id;say(j.message);});
    $('regClear').onclick=()=>busy($('regClear'),async()=>{const b=$('regBlock').value;if(!confirm(`${b} 현장 사진을 모두 지울까요?`))return;const j=await call('POST','/register/clear',{block:b});say(`${b} 현장 사진 ${j.removed}장 지움`+(j.block_removed?' · 앱에서 추가한 블록도 지움':''));});
    root.addEventListener('pagehide',stopCamera);
    refresh();
  }
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',init);else init();
})(window);
