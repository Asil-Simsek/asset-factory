"use strict";
let productionStyle = null;
let token = "", selected = null, version = null, offset = 0, active = false, toastTimer;
const $ = selector => document.querySelector(selector);
function node(tag, text, className) { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (className) e.className = className; return e; }
function notice(text, error=false) { const e = $("#message"); e.textContent = text; e.className = "visible" + (error ? " error" : ""); clearTimeout(toastTimer); toastTimer = setTimeout(() => e.className="", 9000); }
async function api(path, body) {
  const options = body === undefined ? {} : {method:"POST", headers:{"Content-Type":"application/json", "X-Factory-Token":token}, body:JSON.stringify(body)};
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
  return data;
}
function formSpec() {
  const data = Object.fromEntries(new FormData($("#job-form")));
  for (const key of ["seed","resolution","steps","guidance","key_tolerance","key_feather","lora_scale","reference_scale","denoise_strength","max_prompt_chunks"]) data[key]=Number(data[key]);
  data.lora_id = data.lora_id || null;
  if (productionStyle) {
    Object.assign(data,{style:productionStyle.style,lora_id:productionStyle.lora_id,lora_scale:productionStyle.lora_scale,
      reference_mode:"none",reference_id:null,content_reference_id:null,...(productionStyle.inference_settings||{})});
    return data;
  }
  data.reference_id = data.reference_mode === "none" ? null : ($("#reference-list").value || null);
  if (data.reference_mode !== "none" && !data.reference_id) throw new Error("Once stil / birincil referansi yukle veya sec.");
  data.content_reference_id = data.reference_mode === "style_and_shape"
    ? ($("#content-same").checked ? data.reference_id : ($("#content-reference-list").value || null)) : null;
  if (data.reference_mode === "style_and_shape" && !data.content_reference_id)
    throw new Error("Ayri taslak sec veya ayni gorseli stil ve taslak olarak kullan kutusunu isaretle.");
  return data;
}
const labels = {queued:"Kuyrukta",running:"Üretim",ready_for_review:"Onay bekliyor",qa_failed:"QA başarısız",approved:"Onaylandı",rejected:"Reddedildi",failed:"Hata",cancelled:"İptal"};
async function refresh() {
  if (active) return; active = true;
  try {
    const [health, jobs] = await Promise.all([api("/api/health"), api(`/api/jobs?limit=30&offset=${offset}`)]);
    $("#health").textContent = `${health.backend.toUpperCase()} / ${health.worker_state}`;
    $("#counts").textContent = Object.entries(health.counts).map(([k,v]) => `${labels[k]||k}: ${v}`).join("  |  ") || "Kuyruk boş.";
    const banner = $("#banner"); banner.className = "notice" + (health.backend === "demo" ? " demo" : "");
    banner.textContent = health.backend === "demo" ? "DEMO: AI çalışmıyor; geometrik test görseli üretilir. Üretim onayı ve export kapalıdır." : "SDXL / Yerel GPU. Model, ilk iş sırasında doğrulanıp yüklenir. Otomatik sonuç onayı yok.";
    if (health.worker_error) banner.textContent += ` Son hata: ${health.worker_error}`;
    if (health.backend === "sdxl" && !health.model_registered) banner.textContent += " Model eksik: prepare-model komutunu calistir.";
    $("#reference-model-status").textContent = health.reference_model_registered
      ? "IP-Adapter dosyalari kayitli. Ilk stil isinde dogrulanip yuklenir."
      : "Stil modu icin bir kez: python -m asset_factory prepare-reference-model --accept-model-license. img2img ek model istemez.";
    const list = $("#jobs"); list.replaceChildren();
    for (const job of jobs) {
      const button = node("button", undefined, "job" + (job.id === selected ? " selected" : ""));
      if (job.result) { const img=node("img", undefined,"thumb"); img.src=`/api/jobs/${job.id}/image/128`; img.alt="Onizleme"; button.append(img); }
      const text=node("div"); text.append(node("span", `${job.spec.asset_id} / ${labels[job.status]||job.status}`,"title"));
      text.append(node("span", `${job.id.slice(0,8)} | deneme ${job.attempts} | %${job.progress}`,"meta")); button.append(text);
      button.onclick=()=>select(job.id); list.append(button);
    }
    $("#newer").disabled = offset === 0; $("#older").disabled = jobs.length < 30;
    if (selected) { const job=await api(`/api/jobs/${selected}`); if (version !== job.updated_at) renderDetail(job); }
  } catch (error) { notice(error.message,true); } finally { active=false; }
}
async function select(id) { selected=id; version=null; try { renderDetail(await api(`/api/jobs/${id}`)); } catch(error) { notice(error.message,true); } }
function button(text, onClick, primary=false) { const e=node("button",text,primary?"primary":""); e.type="button"; e.onclick=onClick; return e; }
function renderDetail(job) {
  version=job.updated_at; const panel=$("#detail"); panel.replaceChildren();
  panel.append(node("h2",job.spec.asset_id)); panel.append(node("p",`${labels[job.status]||job.status} | ${job.id}`,"info"));
  if (job.error) panel.append(node("p",job.error,"issue"));
  if (job.result) {
    const previews=node("div",undefined,"preview-row");
    for (const [name,label] of [["raw","Ham gorsel"],["master",job.spec.output_kind && job.spec.output_kind !== "transparent_prop" ? "Arka planli / 512 x 512" : "Seffaf / 512 x 512"]]) {
      const column=node("div"); column.append(node("div",label,"preview-label"));
      const box=node("div",undefined,"preview"), image=node("img"); image.src=`/api/jobs/${job.id}/image/${name}`; image.alt=label; box.append(image); column.append(box); previews.append(column);
    }
    panel.append(previews);
    const downloads=node("div",undefined,"diagnostics");
    for(const [label,path,name] of [["Ham PNG",`/api/jobs/${job.id}/image/raw`,`${job.spec.asset_id}_raw.png`],["Manifest JSON",`/api/jobs/${job.id}/manifest`,`${job.spec.asset_id}_manifest.json`]]) {
      const link=node("a",label,"linkbutton");link.href=path;link.download=name;downloads.append(link);
    }
    panel.append(downloads);
    panel.append(node("p",`Süre: ${job.result.elapsed_seconds}s | QA: ${job.result.qa.passed?"geçti":"başarısız"} | ${job.result.qa.issues.join(", ") || "Teknik engel bulunamadı; insan kontrolü gerekli."}`,"info"));
  }
  const actions=node("div",undefined,"row");
  actions.append(button("Formu bu işle doldur",()=> { fillForm(job.spec); notice("Form dolduruldu. Seed veya ayarlari degistirip yeni is olusturabilirsin."); }));
  if(job.status === "queued") actions.append(button("İptal",async()=> { try { await api(`/api/jobs/${job.id}/cancel`,{}); await refresh(); } catch(e){notice(e.message,true);} }));
  if(job.status === "approved") { const link=node("a","Onaylı paketi indir","linkbutton"); link.href=`/api/jobs/${job.id}/export`; actions.append(link); }
  panel.append(actions);
  if (["ready_for_review","qa_failed"].includes(job.status)) {
    const form=node("form",undefined,"review-area");
    const who=node("label","Kontrol eden"), input=node("input"); input.required=true; input.minLength=2; input.maxLength=80; who.append(input); form.append(who);
    const checks=[];
    for (const label of ["Kenarlar, renk, obje ve boyutları görsel olarak kontrol ettim.","Kaynak/lisansları ve marka-telif benzerliği riskini kontrol ettim."]) { const e=node("label",undefined,"check"), check=node("input"); check.type="checkbox"; e.append(check,node("span",label)); checks.push(check); form.append(e); }
    const styleWrap=node("label",undefined,"check"), styleCheck=node("input");
    styleCheck.type="checkbox";
    styleWrap.append(styleCheck,node("span","Hedef cizim stilini kontrol ettim: kontur, malzeme, golge ve form uyumlu."));
    form.append(styleWrap);
    const notes=node("textarea"); notes.placeholder="İnceleme notu"; notes.maxLength=1000; form.append(notes);
    const approve=node("button","Onayla","primary"); approve.type="submit";
    approve.disabled=job.status !== "ready_for_review" || !job.result.provenance.production_eligible;
    form.append(approve,button("Reddet",()=>sendReview("rejected")));
    async function sendReview(decision) {
      if(!form.reportValidity()) return;
      try { await api(`/api/jobs/${job.id}/review`,{decision,reviewer:input.value,technical_checked:checks[0].checked,rights_checked:checks[1].checked,style_checked:styleCheck.checked,notes:notes.value}); notice("İnceleme kaydedildi."); await refresh(); } catch(error){notice(error.message,true);}
    }
    form.onsubmit=event=>{event.preventDefault();sendReview("approved");}; panel.append(form);
  }
  if (job.status === "approved" && (!job.spec.output_kind || job.spec.output_kind === "transparent_prop")) {
    const area=node("div",undefined,"review-area"); area.append(node("h2","Renk varyantı")); area.append(node("p","Tek renkli prop içindir; bütün objeyi boyar, bölge maskesi kullanmaz.","muted small"));
    const color=node("input"); color.type="color"; color.value="#4776d9"; area.append(color);
    area.append(button("Bu onaylı objeden varyant üret",async()=> {
      try { const spec={...job.spec,asset_id:`${job.spec.asset_id.slice(0,50)}_${color.value.slice(1)}`,renderer:"recolor",source_job_id:job.id,target_color:color.value,lora_id:null,reference_mode:"none",reference_id:null,content_reference_id:null}; const data=await api("/api/jobs",spec); notice(`Varyant kuyrukta: ${data.job_id}`); offset=0; await refresh(); } catch(error){notice(error.message,true);}
    })); panel.append(area);
  }
  const details=node("details"), summary=node("summary","Metadata / olay kaydı"), pre=node("pre",JSON.stringify(job,null,2)); details.append(summary,pre); panel.append(details);
}
$("#job-form").onsubmit=async event=>{ event.preventDefault(); try { const data=await api("/api/jobs",formSpec()); notice(`Kuyruğa eklendi: ${data.job_id}`); offset=0; await refresh(); } catch(error){notice(error.message,true);} };
$("#plan").onclick=async()=>{try{const spec=formSpec();const data=await api("/api/plans/color-sorting",{game_id:spec.game_id,style:spec.style,seed:spec.seed,theme:spec.theme,palette:spec.palette,negative_prompt:spec.negative_prompt});notice(`${data.job_ids.length} is eklendi. Jelly master onayindan sonra renk varyantlarini olustur.`);offset=0;await refresh();}catch(error){notice(error.message,true);}};
$("#refresh").onclick=refresh; $("#newer").onclick=()=>{offset=Math.max(0,offset-30);refresh();}; $("#older").onclick=()=>{offset+=30;refresh();};
(async()=>{try{token=(await api("/api/session")).token;const config=await api("/api/config");productionStyle=config.production_style;await refreshReferences();for(const lora of config.loras){const option=node("option",lora.id);option.value=lora.id;$("#loras").append(option);}applyProductionStyle();await refresh();setInterval(refresh,2500);}catch(error){notice(error.message,true);}})();

const profileKeys = ["style","theme","palette","negative_prompt","output_kind","background","reference_id","reference_mode","reference_scale","denoise_strength","reference_fit","lora_id","lora_scale","content_reference_id","content_reference_fit","reference_routing","prompt_encoding"];
function fillForm(spec) {
  const defaults={theme:"",palette:"",negative_prompt:"",output_kind:"transparent_prop",reference_id:null,reference_mode:"none",reference_scale:0.65,denoise_strength:0.65,reference_fit:"pad",max_prompt_chunks:8,content_reference_id:null,content_reference_fit:"pad",reference_routing:"style_only",prompt_encoding:"auto"};
  const form=$("#job-form"), values={...defaults,...spec};
  for (const [key,value] of Object.entries(values)) if(form.elements.namedItem(key)) form.elements.namedItem(key).value=value ?? "";
  ensureReferenceOption(values.reference_id,"#reference-list");
  ensureReferenceOption(values.content_reference_id,"#content-reference-list");
  $("#reference-list").value=values.reference_id || "";
  $("#content-reference-list").value=values.content_reference_id || "";
  $("#content-same").checked=values.reference_mode === "style_and_shape" && !!values.reference_id && values.reference_id === values.content_reference_id;
  showReference(); updateHints(); updateReferenceHints(); applyProductionStyle();
}
function ensureReferenceOption(id, selector="#reference-list") {
  if(!id) return;
  const select=$(selector);
  if(!Array.from(select.options).some(o=>o.value===id)) {const option=node("option",id);option.value=id;select.append(option);}
}
async function refreshReferences(selectedId,role="style") {
  const items=await api("/api/references");
  for(const [selector,listRole] of [["#reference-list","style"],["#content-reference-list","content"]]) {
    const select=$(selector), previous=selectedId !== undefined && role===listRole ? selectedId : select.value;
    select.replaceChildren();const empty=node("option","Referans sec");empty.value="";select.append(empty);
    for(const item of items) {const option=node("option",`${item.filename} / ${item.id.slice(0,8)}`);option.value=item.id;select.append(option);}
    ensureReferenceOption(previous,selector);select.value=previous || "";
  }
  showReference();
}
function showReference() {
  const contentId=$("#content-same").checked ? $("#reference-list").value : $("#content-reference-list").value;
  for(const [boxId,id] of [["#reference-preview",$("#reference-list").value],["#content-reference-preview",contentId]]) {
    const box=$(boxId);box.replaceChildren();
    if(id){const image=node("img");image.src=`/api/references/${id}/image`;image.alt="Yerel referans";box.append(image);}
  }
}
function updateReferenceHints() {
  const mode=$("#reference-mode").value, combined=mode==="style_and_shape";
  $("#content-reference-area").hidden=!combined;
  $("#content-reference-list").disabled=$("#content-same").checked;
  $("#primary-reference-label").textContent=mode==="img2img" ? "Taslak / kompozisyon referansi" : "Stil referansi";
  const hints={none:"Yalnizca metin ve stil tarifi kullanilir. Referanslar uretime girmez.",style:"Baska bir obje uretmek icin bu modla basla. Referans yine de kendi icerigini tasiyabilir.",img2img:"Secilen gorsel baslangic tuvalidir. Dusuk degisim miktari kaynak objeyi korur; stil aktarimi tek basina degildir.",style_and_shape:"Taslak image, stil ip_adapter_image olarak AYNI uretime verilir. Ayni sandigin varyanti icin ayni gorsel secilebilir. Sandiktan kilic uretmek icin dusuk degisimli ayni taslagi kullanma."};
  $("#reference-mode-hint").textContent=hints[mode];showReference();
}
function applyMobileSettings() {
  const form=$("#job-form");
  for(const [key,value] of Object.entries({style:"mobile_casual_prop_v1",output_kind:"transparent_prop",resolution:1024,steps:32,guidance:6.5,denoise_strength:0.30,reference_scale:0.65,prompt_encoding:"auto",background:"white"})) form.elements.namedItem(key).value=value;
  updateHints();updateReferenceHints();
}
$("#apply-mobile").onclick=()=>{applyMobileSettings();notice("Mobil prop ayarlari uygulandi. Obje metni ve referanslar degistirilmedi.");};
$("#chest-variant").onclick=()=>{
  applyMobileSettings();const form=$("#job-form");
  form.elements.namedItem("subject").value="one wooden treasure chest, teal bands, magenta straps, golden padlock, slightly open lid";
  form.elements.namedItem("theme").value="";form.elements.namedItem("palette").value="";form.elements.namedItem("negative_prompt").value="";
  form.elements.namedItem("asset_id").value="chest_variant_01";
  $("#reference-mode").value="style_and_shape";$("#reference-routing").value="full";$("#content-same").checked=true;
  updateHints();updateReferenceHints();notice("Sandik varyanti: kullanma hakkin olan sandik gorselini stil referansi olarak sec. Ayni gorsel taslak da olacak.");
};
$("#new-subject").onclick=()=>{
  applyMobileSettings();$("#reference-mode").value="style";$("#reference-routing").value="style_only";$("#content-same").checked=false;
  updateReferenceHints();notice("Yalniz stil modu secildi. Ayrintili prompta yeni objeyi yaz; eski sandik taslagi kullanilmayacak.");
};
$("#reference-mode").addEventListener("change",updateReferenceHints);
$("#content-same").addEventListener("change",updateReferenceHints);
$("#content-reference-list").addEventListener("change",showReference);
function updateHints() {
  $("#subject-count").textContent=`${$("#subject").value.length} / 6000 karakter. Token limiti farklidir; tema ve otomatik stil metni de hesaba katilir.`;
  const prop=$("#output-kind").value === "transparent_prop";
  $("#output-hint").textContent=prop ? "Duz arka plan silinir. Kontur ve maske icin ham gorseli mutlaka kontrol et." : "Arka plan korunur. Bu ciktiya seffaf prop maskelemesi veya otomatik kenar boslugu uygulanmaz.";
}
$("#subject").addEventListener("input",updateHints);
$("#output-kind").addEventListener("change",updateHints);
$("#reference-list").addEventListener("change",showReference);
$("#preview-prompt").onclick=async()=>{
  try {const data=await api("/api/prompts/preview",formSpec());$("#prompt-preview").open=true;$("#prompt-preview-text").textContent=JSON.stringify(data,null,2);notice(data.encoding.available ? (data.encoding.method === "sdxl-native" ? "Standart SDXL: prompt kesilmeden sigiyor." : `${data.encoding.chunks} parca kullanilacak. Kisa metinle Native karsilastirmasi yapabilirsin.`) : data.encoding.reason);}
  catch(error) {notice(error.message,true);}
};
$("#save-profile").onclick=async()=>{
  try {const spec=formSpec(), profile=Object.fromEntries(profileKeys.map(key=>[key,spec[key]]));await api(`/api/profiles/${encodeURIComponent(spec.game_id)}`,profile);notice("Bu oyunun stil / tema / referans profili diske kaydedildi.");}
  catch(error){notice(error.message,true);}
};
$("#load-profile").onclick=async()=>{
  try {const game=$("#job-form").elements.namedItem("game_id").value;const data=await api(`/api/profiles/${encodeURIComponent(game)}`);fillForm({...Object.fromEntries(new FormData($("#job-form"))),...data.profile});notice("Stil profili forma uygulandi. Obje promptu degistirilmedi.");}
  catch(error){notice(error.message,true);}
};
function readFile(file) {return new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(String(reader.result).split(",")[1]);reader.onerror=()=>reject(new Error("Dosya okunamadi"));reader.readAsDataURL(file);});}
$("#upload-reference").onclick=async()=>{
  const button=$("#upload-reference");
  try {
    const file=$("#reference-file").files[0];
    if(!file) throw new Error("Bir gorsel dosyasi sec.");
    if(file.size>8*1024*1024) throw new Error("Dosya en fazla 8 MiB olabilir.");
    const source=$("#reference-source").value.trim(), license=$("#reference-license").value.trim();
    if(source.length<3 || license.length<2 || !$("#reference-rights").checked) throw new Error("Kaynak, lisans ve kullanim hakki onayi gerekli.");
    button.disabled=true;
    const item=await api("/api/references",{filename:file.name,image_base64:await readFile(file),source,license,rights_confirmed:true});
    const role=$("#upload-role").value;
    await refreshReferences(item.id,role);
    if(role === "content") {$("#reference-mode").value="style_and_shape";$("#content-same").checked=false;}
    else if($("#reference-mode").value === "none") $("#reference-mode").value="style";
    updateReferenceHints();
    notice("Referans yerel diske kaydedildi. Kullanilacak modu kontrol et.");
  } catch(error) {notice(error.message,true);} finally {button.disabled=false;}
};
updateHints();

updateReferenceHints();

function applyProductionStyle() {
  if (!productionStyle) {
    $("#style-lock-hint").textContent=" | Egitilmis stil henuz aktif degil.";
    return;
  }
  const fields=$("#job-form").elements;
  for(const [key,value] of Object.entries({style:productionStyle.style,lora_id:productionStyle.lora_id,
    lora_scale:productionStyle.lora_scale,reference_mode:"none",...(productionStyle.inference_settings||{})})) {
    const input=fields.namedItem(key);if(input){input.value=value;input.disabled=true;}
  }
  for(const id of ["#apply-mobile","#chest-variant","#new-subject"]) $(id).disabled=true;
  $("#style-lock-hint").textContent=` | STIL KILITLI: ${productionStyle.lora_id}. Her asset icin ayrica stil onayi gerekir.`;
}
