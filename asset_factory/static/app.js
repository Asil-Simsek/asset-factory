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
  if (data.reference_mode !== "none" && !data.reference_id) throw new Error("Upload or choose a style / primary reference first.");
  data.content_reference_id = data.reference_mode === "style_and_shape"
    ? ($("#content-same").checked ? data.reference_id : ($("#content-reference-list").value || null)) : null;
  if (data.reference_mode === "style_and_shape" && !data.content_reference_id)
    throw new Error("Choose a separate sketch, or tick the box to use the same image as style and sketch.");
  return data;
}
const labels = {queued:"Queued",running:"Generating",ready_for_review:"Awaiting review",qa_failed:"QA failed",approved:"Approved",rejected:"Rejected",failed:"Failed",cancelled:"Cancelled"};
async function refresh() {
  if (active) return; active = true;
  try {
    const [health, jobs] = await Promise.all([api("/api/health"), api(`/api/jobs?limit=30&offset=${offset}`)]);
    $("#health").textContent = `${health.backend.toUpperCase()} / ${health.worker_state}`;
    $("#counts").textContent = Object.entries(health.counts).map(([k,v]) => `${labels[k]||k}: ${v}`).join("  |  ") || "Queue is empty.";
    const banner = $("#banner"); banner.className = "notice" + (health.backend === "demo" ? " demo" : "");
    banner.textContent = health.backend === "demo" ? "DEMO: no AI is running; a geometric test image is generated. Production approval and export are disabled." : "SDXL / local GPU. The model is verified and loaded on the first job. Results are never auto-approved.";
    if (health.worker_error) banner.textContent += ` Last error: ${health.worker_error}`;
    if (health.backend === "sdxl" && !health.model_registered) banner.textContent += " Model missing: run the prepare-model command.";
    $("#reference-model-status").textContent = health.reference_model_registered
      ? "IP-Adapter files are registered. They are verified and loaded on the first style job."
      : "Run once to enable style mode: python -m asset_factory prepare-reference-model --accept-model-license. img2img needs no extra model.";
    const list = $("#jobs"); list.replaceChildren();
    for (const job of jobs) {
      const button = node("button", undefined, "job" + (job.id === selected ? " selected" : ""));
      if (job.result) { const img=node("img", undefined,"thumb"); img.src=`/api/jobs/${job.id}/image/128`; img.alt="Preview"; button.append(img); }
      const text=node("div"); text.append(node("span", `${job.spec.asset_id} / ${labels[job.status]||job.status}`,"title"));
      text.append(node("span", `${job.id.slice(0,8)} | attempt ${job.attempts} | ${job.progress}%`,"meta")); button.append(text);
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
    for (const [name,label] of [["raw","Raw image"],["master",job.spec.output_kind && job.spec.output_kind !== "transparent_prop" ? "With background / 512 x 512" : "Transparent / 512 x 512"]]) {
      const column=node("div"); column.append(node("div",label,"preview-label"));
      const box=node("div",undefined,"preview"), image=node("img"); image.src=`/api/jobs/${job.id}/image/${name}`; image.alt=label; box.append(image); column.append(box); previews.append(column);
    }
    panel.append(previews);
    const downloads=node("div",undefined,"diagnostics");
    for(const [label,path,name] of [["Raw PNG",`/api/jobs/${job.id}/image/raw`,`${job.spec.asset_id}_raw.png`],["Manifest JSON",`/api/jobs/${job.id}/manifest`,`${job.spec.asset_id}_manifest.json`]]) {
      const link=node("a",label,"linkbutton");link.href=path;link.download=name;downloads.append(link);
    }
    panel.append(downloads);
    panel.append(node("p",`Time: ${job.result.elapsed_seconds}s | QA: ${job.result.qa.passed?"passed":"failed"} | ${job.result.qa.issues.join(", ") || "No technical blockers found; human review required."}`,"info"));
  }
  const actions=node("div",undefined,"row");
  actions.append(button("Fill form from this job",()=> { fillForm(job.spec); notice("Form filled. Change the seed or settings to create a new job."); }));
  if(job.status === "queued") actions.append(button("Cancel",async()=> { try { await api(`/api/jobs/${job.id}/cancel`,{}); await refresh(); } catch(e){notice(e.message,true);} }));
  if(job.status === "approved") { const link=node("a","Download approved package","linkbutton"); link.href=`/api/jobs/${job.id}/export`; actions.append(link); }
  panel.append(actions);
  if (["ready_for_review","qa_failed"].includes(job.status)) {
    const form=node("form",undefined,"review-area");
    const who=node("label","Reviewer"), input=node("input"); input.required=true; input.minLength=2; input.maxLength=80; who.append(input); form.append(who);
    const checks=[];
    for (const label of ["I visually checked edges, color, object and sizes.","I checked sources/licenses and the risk of brand or copyright similarity."]) { const e=node("label",undefined,"check"), check=node("input"); check.type="checkbox"; e.append(check,node("span",label)); checks.push(check); form.append(e); }
    const styleWrap=node("label",undefined,"check"), styleCheck=node("input");
    styleCheck.type="checkbox";
    styleWrap.append(styleCheck,node("span","I checked the target art style: outline, material, shading and shape match."));
    form.append(styleWrap);
    const notes=node("textarea"); notes.placeholder="Review notes"; notes.maxLength=1000; form.append(notes);
    const approve=node("button","Approve","primary"); approve.type="submit";
    approve.disabled=job.status !== "ready_for_review" || !job.result.provenance.production_eligible;
    form.append(approve,button("Reject",()=>sendReview("rejected")));
    async function sendReview(decision) {
      if(!form.reportValidity()) return;
      try { await api(`/api/jobs/${job.id}/review`,{decision,reviewer:input.value,technical_checked:checks[0].checked,rights_checked:checks[1].checked,style_checked:styleCheck.checked,notes:notes.value}); notice("Review saved."); await refresh(); } catch(error){notice(error.message,true);}
    }
    form.onsubmit=event=>{event.preventDefault();sendReview("approved");}; panel.append(form);
  }
  if (job.status === "approved" && (!job.spec.output_kind || job.spec.output_kind === "transparent_prop")) {
    const area=node("div",undefined,"review-area"); area.append(node("h2","Color variant")); area.append(node("p","For single-color props; tints the whole object, no region mask.","muted small"));
    const color=node("input"); color.type="color"; color.value="#4776d9"; area.append(color);
    area.append(button("Create variant from this approved object",async()=> {
      try { const spec={...job.spec,asset_id:`${job.spec.asset_id.slice(0,50)}_${color.value.slice(1)}`,renderer:"recolor",source_job_id:job.id,target_color:color.value,lora_id:null,reference_mode:"none",reference_id:null,content_reference_id:null}; const data=await api("/api/jobs",spec); notice(`Variant queued: ${data.job_id}`); offset=0; await refresh(); } catch(error){notice(error.message,true);}
    })); panel.append(area);
  }
  const details=node("details"), summary=node("summary","Metadata / event log"), pre=node("pre",JSON.stringify(job,null,2)); details.append(summary,pre); panel.append(details);
}
$("#job-form").onsubmit=async event=>{ event.preventDefault(); try { const data=await api("/api/jobs",formSpec()); notice(`Added to queue: ${data.job_id}`); offset=0; await refresh(); } catch(error){notice(error.message,true);} };
$("#plan").onclick=async()=>{try{const spec=formSpec();const data=await api("/api/plans/color-sorting",{game_id:spec.game_id,style:spec.style,seed:spec.seed,theme:spec.theme,palette:spec.palette,negative_prompt:spec.negative_prompt});notice(`${data.job_ids.length} jobs added. Create color variants after approving jelly_master.`);offset=0;await refresh();}catch(error){notice(error.message,true);}};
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
    select.replaceChildren();const empty=node("option","Choose a reference");empty.value="";select.append(empty);
    for(const item of items) {const option=node("option",`${item.filename} / ${item.id.slice(0,8)}`);option.value=item.id;select.append(option);}
    ensureReferenceOption(previous,selector);select.value=previous || "";
  }
  showReference();
}
function showReference() {
  const contentId=$("#content-same").checked ? $("#reference-list").value : $("#content-reference-list").value;
  for(const [boxId,id] of [["#reference-preview",$("#reference-list").value],["#content-reference-preview",contentId]]) {
    const box=$(boxId);box.replaceChildren();
    if(id){const image=node("img");image.src=`/api/references/${id}/image`;image.alt="Local reference";box.append(image);}
  }
}
function updateReferenceHints() {
  const mode=$("#reference-mode").value, combined=mode==="style_and_shape";
  $("#content-reference-area").hidden=!combined;
  $("#content-reference-list").disabled=$("#content-same").checked;
  $("#primary-reference-label").textContent=mode==="img2img" ? "Sketch / composition reference" : "Style reference";
  const hints={none:"Only the text and style recipe are used. References are ignored.",style:"Start with this mode to generate a different object. The reference may still carry its own content.",img2img:"The chosen image is the starting canvas. A low change amount keeps the source object; this is not style transfer on its own.",style_and_shape:"The sketch is passed as image and the style as ip_adapter_image in the SAME generation. Pick the same picture for a variant of the same chest. To turn a chest into a sword, do not reuse that sketch with a low change amount."};
  $("#reference-mode-hint").textContent=hints[mode];showReference();
}
function applyMobileSettings() {
  const form=$("#job-form");
  for(const [key,value] of Object.entries({style:"mobile_casual_prop_v1",output_kind:"transparent_prop",resolution:1024,steps:32,guidance:6.5,denoise_strength:0.30,reference_scale:0.65,prompt_encoding:"auto",background:"white"})) form.elements.namedItem(key).value=value;
  updateHints();updateReferenceHints();
}
$("#apply-mobile").onclick=()=>{applyMobileSettings();notice("Mobile prop settings applied. Object text and references were not changed.");};
$("#chest-variant").onclick=()=>{
  applyMobileSettings();const form=$("#job-form");
  form.elements.namedItem("subject").value="one wooden treasure chest, teal bands, magenta straps, golden padlock, slightly open lid";
  form.elements.namedItem("theme").value="";form.elements.namedItem("palette").value="";form.elements.namedItem("negative_prompt").value="";
  form.elements.namedItem("asset_id").value="chest_variant_01";
  $("#reference-mode").value="style_and_shape";$("#reference-routing").value="full";$("#content-same").checked=true;
  updateHints();updateReferenceHints();notice("Chest variant: choose a chest image you have the right to use as the style reference. It is also used as the sketch.");
};
$("#new-subject").onclick=()=>{
  applyMobileSettings();$("#reference-mode").value="style";$("#reference-routing").value="style_only";$("#content-same").checked=false;
  updateReferenceHints();notice("Style-only mode selected. Describe the new object in the detailed prompt; the old chest sketch will not be used.");
};
$("#reference-mode").addEventListener("change",updateReferenceHints);
$("#content-same").addEventListener("change",updateReferenceHints);
$("#content-reference-list").addEventListener("change",showReference);
function updateHints() {
  $("#subject-count").textContent=`${$("#subject").value.length} / 6000 characters. The token limit is separate; theme and automatic style text count too.`;
  const prop=$("#output-kind").value === "transparent_prop";
  $("#output-hint").textContent=prop ? "The flat background is removed. Always check the raw image for outline and mask errors." : "The background is kept. No transparency masking or automatic margin is applied to this output.";
}
$("#subject").addEventListener("input",updateHints);
$("#output-kind").addEventListener("change",updateHints);
$("#reference-list").addEventListener("change",showReference);
$("#preview-prompt").onclick=async()=>{
  try {const data=await api("/api/prompts/preview",formSpec());$("#prompt-preview").open=true;$("#prompt-preview-text").textContent=JSON.stringify(data,null,2);notice(data.encoding.available ? (data.encoding.method === "sdxl-native" ? "Standard SDXL: the prompt fits without truncation." : `${data.encoding.chunks} chunks will be used. Try a short prompt in Native mode to compare.`) : data.encoding.reason);}
  catch(error) {notice(error.message,true);}
};
$("#save-profile").onclick=async()=>{
  try {const spec=formSpec(), profile=Object.fromEntries(profileKeys.map(key=>[key,spec[key]]));await api(`/api/profiles/${encodeURIComponent(spec.game_id)}`,profile);notice("Style / theme / reference profile for this game saved to disk.");}
  catch(error){notice(error.message,true);}
};
$("#load-profile").onclick=async()=>{
  try {const game=$("#job-form").elements.namedItem("game_id").value;const data=await api(`/api/profiles/${encodeURIComponent(game)}`);fillForm({...Object.fromEntries(new FormData($("#job-form"))),...data.profile});notice("Style profile applied to the form. The object prompt was not changed.");}
  catch(error){notice(error.message,true);}
};
function readFile(file) {return new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(String(reader.result).split(",")[1]);reader.onerror=()=>reject(new Error("Could not read file"));reader.readAsDataURL(file);});}
$("#upload-reference").onclick=async()=>{
  const button=$("#upload-reference");
  try {
    const file=$("#reference-file").files[0];
    if(!file) throw new Error("Choose an image file.");
    if(file.size>8*1024*1024) throw new Error("File must be 8 MiB or smaller.");
    const source=$("#reference-source").value.trim(), license=$("#reference-license").value.trim();
    if(source.length<3 || license.length<2 || !$("#reference-rights").checked) throw new Error("Source, license and usage-right confirmation are required.");
    button.disabled=true;
    const item=await api("/api/references",{filename:file.name,image_base64:await readFile(file),source,license,rights_confirmed:true});
    const role=$("#upload-role").value;
    await refreshReferences(item.id,role);
    if(role === "content") {$("#reference-mode").value="style_and_shape";$("#content-same").checked=false;}
    else if($("#reference-mode").value === "none") $("#reference-mode").value="style";
    updateReferenceHints();
    notice("Reference saved locally. Check which mode will use it.");
  } catch(error) {notice(error.message,true);} finally {button.disabled=false;}
};
updateHints();

updateReferenceHints();

function applyProductionStyle() {
  if (!productionStyle) {
    $("#style-lock-hint").textContent=" | No trained style is active yet.";
    return;
  }
  const fields=$("#job-form").elements;
  for(const [key,value] of Object.entries({style:productionStyle.style,lora_id:productionStyle.lora_id,
    lora_scale:productionStyle.lora_scale,reference_mode:"none",...(productionStyle.inference_settings||{})})) {
    const input=fields.namedItem(key);if(input){input.value=value;input.disabled=true;}
  }
  for(const id of ["#apply-mobile","#chest-variant","#new-subject"]) $(id).disabled=true;
  $("#style-lock-hint").textContent=` | STYLE LOCKED: ${productionStyle.lora_id}. Each asset still needs its own style approval.`;
}
