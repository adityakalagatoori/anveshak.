"""
Anveshak Round 1 — Web Dashboard
Run: python app.py  then open http://localhost:5000 in Chrome
"""
import subprocess
import sys
import threading
import os
import json
from pathlib import Path
from flask import Flask, Response, jsonify, render_template_string, request, stream_with_context

app = Flask(__name__)
BASE = Path(__file__).parent

# ── live log store ────────────────────────────────────────────────────────────
job_logs: dict[str, list[str]] = {}
job_status: dict[str, str] = {}   # "running" | "done" | "error"
job_lock = threading.Lock()

HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Anveshak R1 — Dashboard</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet"/>
<style>
  :root{
    --bg:#0d0f1a;--surface:#151826;--card:#1b1f35;--border:#252a45;
    --accent:#6c63ff;--accent2:#00d4ff;--green:#00e5a0;--red:#ff4f6e;
    --yellow:#ffd060;--text:#e8eaf6;--muted:#7b82a8;--mono:'JetBrains Mono',monospace;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:var(--bg);color:var(--text);font-family:'Inter',sans-serif;min-height:100vh}

  /* ── header ── */
  header{
    background:linear-gradient(135deg,#1a1040 0%,#0d1b40 50%,#0a1a2e 100%);
    padding:28px 40px;border-bottom:1px solid var(--border);
    display:flex;align-items:center;gap:18px;position:sticky;top:0;z-index:100;
    backdrop-filter:blur(12px);
  }
  .logo{width:48px;height:48px;border-radius:14px;
    background:linear-gradient(135deg,var(--accent),var(--accent2));
    display:flex;align-items:center;justify-content:center;font-size:24px;
    box-shadow:0 0 24px rgba(108,99,255,.5);}
  header h1{font-size:1.5rem;font-weight:800;
    background:linear-gradient(90deg,#fff,var(--accent2));
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;}
  header p{font-size:.82rem;color:var(--muted);margin-top:2px}
  .badge{margin-left:auto;padding:5px 14px;border-radius:999px;font-size:.72rem;font-weight:600;
    background:rgba(0,229,160,.12);color:var(--green);border:1px solid rgba(0,229,160,.3)}

  /* ── layout ── */
  .container{max-width:1200px;margin:0 auto;padding:36px 24px;display:grid;
    grid-template-columns:1fr 1fr;gap:24px}
  @media(max-width:800px){.container{grid-template-columns:1fr}}
  .full{grid-column:1/-1}

  /* ── card ── */
  .card{background:var(--card);border:1px solid var(--border);border-radius:16px;padding:24px;
    transition:border-color .2s,box-shadow .2s;}
  .card:hover{border-color:rgba(108,99,255,.4);box-shadow:0 0 32px rgba(108,99,255,.08)}
  .card-header{display:flex;align-items:center;gap:12px;margin-bottom:18px}
  .card-icon{width:40px;height:40px;border-radius:10px;display:flex;align-items:center;
    justify-content:center;font-size:18px;flex-shrink:0}
  .card-title{font-size:1rem;font-weight:700}
  .card-sub{font-size:.78rem;color:var(--muted);margin-top:2px}

  /* ── step badge ── */
  .step-num{background:linear-gradient(135deg,var(--accent),var(--accent2));
    color:#fff;width:26px;height:26px;border-radius:8px;display:flex;
    align-items:center;justify-content:center;font-size:.72rem;font-weight:800;flex-shrink:0}

  /* ── form fields ── */
  label{display:block;font-size:.75rem;font-weight:600;color:var(--muted);
    text-transform:uppercase;letter-spacing:.06em;margin-bottom:6px;margin-top:14px}
  label:first-of-type{margin-top:0}
  input[type=text],select{width:100%;padding:10px 14px;background:#111422;
    border:1px solid var(--border);border-radius:9px;color:var(--text);
    font-family:var(--mono);font-size:.82rem;outline:none;transition:border-color .2s}
  input[type=text]:focus,select:focus{border-color:var(--accent)}
  .help{font-size:.72rem;color:var(--muted);margin-top:5px}

  /* ── buttons ── */
  .btn{display:inline-flex;align-items:center;gap:8px;padding:11px 22px;
    border-radius:10px;font-size:.85rem;font-weight:600;cursor:pointer;
    border:none;transition:all .2s;margin-top:16px}
  .btn-primary{background:linear-gradient(135deg,var(--accent),#8b6cff);color:#fff;
    box-shadow:0 4px 20px rgba(108,99,255,.35)}
  .btn-primary:hover{transform:translateY(-2px);box-shadow:0 6px 28px rgba(108,99,255,.5)}
  .btn-primary:active{transform:translateY(0)}
  .btn-secondary{background:rgba(255,255,255,.06);color:var(--text);
    border:1px solid var(--border)}
  .btn-secondary:hover{background:rgba(255,255,255,.1)}
  .btn:disabled{opacity:.45;cursor:not-allowed;transform:none!important}
  .btn-green{background:linear-gradient(135deg,#00b37a,var(--green));color:#001a12;
    box-shadow:0 4px 20px rgba(0,229,160,.3)}
  .btn-green:hover{box-shadow:0 6px 28px rgba(0,229,160,.45);transform:translateY(-2px)}

  /* ── status pill ── */
  .pill{display:inline-flex;align-items:center;gap:5px;padding:3px 10px;
    border-radius:999px;font-size:.7rem;font-weight:600}
  .pill-idle{background:rgba(123,130,168,.12);color:var(--muted)}
  .pill-running{background:rgba(0,212,255,.12);color:var(--accent2);
    animation:pulse 1.4s ease-in-out infinite}
  .pill-done{background:rgba(0,229,160,.12);color:var(--green)}
  .pill-error{background:rgba(255,79,110,.12);color:var(--red)}
  @keyframes pulse{0%,100%{opacity:1}50%{opacity:.5}}

  /* ── terminal ── */
  .terminal{background:#080b14;border:1px solid #1e2340;border-radius:12px;
    padding:16px;margin-top:16px;min-height:120px;max-height:340px;overflow-y:auto;
    font-family:var(--mono);font-size:.78rem;line-height:1.65;position:relative}
  .terminal:empty::after{content:'▸ Output will appear here...';color:#2d3357}
  .t-out{color:#c8d0f0}
  .t-err{color:#ff7a94}
  .t-sys{color:var(--accent2)}
  .t-ok{color:var(--green)}

  /* ── scrollbar ── */
  .terminal::-webkit-scrollbar{width:5px}
  .terminal::-webkit-scrollbar-track{background:transparent}
  .terminal::-webkit-scrollbar-thumb{background:#2a2f52;border-radius:999px}

  /* ── progress bar ── */
  .progress-wrap{background:#111422;border-radius:999px;height:5px;margin-top:12px;overflow:hidden}
  .progress-bar{height:100%;border-radius:999px;background:linear-gradient(90deg,var(--accent),var(--accent2));
    width:0%;transition:width .4s;animation:shimmer 2s linear infinite}
  @keyframes shimmer{0%{filter:brightness(1)}50%{filter:brightness(1.3)}100%{filter:brightness(1)}}

  /* ── links ── */
  .file-link{color:var(--accent2);text-decoration:none;font-family:var(--mono);font-size:.78rem;
    padding:3px 8px;background:rgba(0,212,255,.07);border-radius:5px;display:inline-block;
    margin:3px 4px 3px 0;transition:background .15s}
  .file-link:hover{background:rgba(0,212,255,.18)}

  /* ── divider ── */
  .divider{height:1px;background:var(--border);margin:6px 0}

  /* ── metrics grid ── */
  .metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:12px}
  .metric{background:#111422;border:1px solid var(--border);border-radius:10px;
    padding:14px;text-align:center}
  .metric-val{font-size:1.4rem;font-weight:800;
    background:linear-gradient(135deg,var(--accent),var(--accent2));
    -webkit-background-clip:text;-webkit-text-fill-color:transparent}
  .metric-lbl{font-size:.7rem;color:var(--muted);margin-top:4px;text-transform:uppercase;
    letter-spacing:.05em}

  /* spinner */
  .spin{display:inline-block;width:14px;height:14px;border:2px solid rgba(255,255,255,.2);
    border-top-color:#fff;border-radius:50%;animation:spin .7s linear infinite}
  @keyframes spin{to{transform:rotate(360deg)}}
</style>
</head>
<body>

<header>
  <div class="logo">🛰️</div>
  <div>
    <h1>Anveshak Round 1 — OWOD Dashboard</h1>
    <p>Open World Object Detection · Remote Sensing · CPU / GPU</p>
  </div>
  <div class="badge">🟢 Server Running</div>
</header>

<div class="container">

  <!-- ── STEP 1: Generate Dummy Data ── -->
  <div class="card">
    <div class="card-header">
      <div class="step-num">1</div>
      <div class="card-icon" style="background:rgba(255,208,96,.1)">📦</div>
      <div>
        <div class="card-title">Generate Dummy Data</div>
        <div class="card-sub">Creates 20 synthetic images + annotations for local testing</div>
      </div>
      <span class="pill pill-idle" id="s1-pill">Idle</span>
    </div>
    <div class="help">Only needed if you don't have the real Anveshak dataset.</div>
    <button class="btn btn-secondary" onclick="runJob('gen_data',this,'s1-pill','t1')" id="b1">
      ▶ &nbsp;Generate Data
    </button>
    <div class="terminal" id="t1"></div>
  </div>

  <!-- ── STEP 2: Explore Dataset ── -->
  <div class="card">
    <div class="card-header">
      <div class="step-num">2</div>
      <div class="card-icon" style="background:rgba(0,212,255,.1)">🔍</div>
      <div>
        <div class="card-title">Explore Dataset</div>
        <div class="card-sub">Print stats: image count, class distribution, bbox sizes</div>
      </div>
      <span class="pill pill-idle" id="s2-pill">Idle</span>
    </div>
    <label>Images Directory</label>
    <input type="text" id="e-imgs" value="dummy_data/images" placeholder="path/to/images"/>
    <label>Annotations CSV</label>
    <input type="text" id="e-csv" value="dummy_data/train_annotations.csv" placeholder="path/to/ann.csv"/>
    <label>Classes File</label>
    <input type="text" id="e-cls" value="dummy_data/classes.txt" placeholder="path/to/classes.txt"/>
    <button class="btn btn-secondary" onclick="runExplore(this,'s2-pill','t2')">
      🔎 &nbsp;Explore
    </button>
    <div class="terminal" id="t2"></div>
  </div>

  <!-- ── STEP 3: Train ── -->
  <div class="card full">
    <div class="card-header">
      <div class="step-num">3</div>
      <div class="card-icon" style="background:rgba(108,99,255,.12)">🏋️</div>
      <div>
        <div class="card-title">Train Model</div>
        <div class="card-sub">Set A (40 classes) or Set B incremental fine-tuning</div>
      </div>
      <span class="pill pill-idle" id="s3-pill">Idle</span>
    </div>

    <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:16px">
      <div>
        <label>Config</label>
        <select id="t-cfg">
          <option value="round1_local_test.yaml">round1_local_test.yaml  (3 epochs – quick test)</option>
          <option value="round1_set_a.yaml">round1_set_a.yaml  (80 epochs – Set A)</option>
          <option value="round1_set_b.yaml">round1_set_b.yaml  (35 epochs – Set B incremental)</option>
        </select>
      </div>
      <div>
        <label>Images Directory</label>
        <input type="text" id="t-imgs" value="dummy_data/images"/>
      </div>
      <div>
        <label>Annotations CSV</label>
        <input type="text" id="t-csv" value="dummy_data/train_annotations.csv"/>
      </div>
      <div>
        <label>Classes File</label>
        <input type="text" id="t-cls" value="dummy_data/classes.txt"/>
      </div>
    </div>

    <div class="progress-wrap" id="train-prog-wrap" style="display:none">
      <div class="progress-bar" id="train-prog"></div>
    </div>

    <button class="btn btn-primary" onclick="runTrain(this,'s3-pill','t3','train-prog','train-prog-wrap')">
      🚀 &nbsp;Start Training
    </button>
    <div class="terminal" id="t3"></div>
  </div>

  <!-- ── STEP 4: Inference ── -->
  <div class="card full">
    <div class="card-header">
      <div class="step-num">4</div>
      <div class="card-icon" style="background:rgba(0,229,160,.1)">🔭</div>
      <div>
        <div class="card-title">Run Inference</div>
        <div class="card-sub">Generate predictions CSV from trained checkpoint</div>
      </div>
      <span class="pill pill-idle" id="s4-pill">Idle</span>
    </div>

    <div style="display:grid;grid-template-columns:1fr 1fr 1fr 1fr;gap:16px">
      <div>
        <label>Config</label>
        <select id="i-cfg">
          <option value="round1_local_test.yaml">round1_local_test.yaml</option>
          <option value="round1_set_a.yaml">round1_set_a.yaml</option>
          <option value="round1_set_b.yaml">round1_set_b.yaml</option>
        </select>
      </div>
      <div>
        <label>Checkpoint (.pt)</label>
        <input type="text" id="i-ckpt" value="outputs/checkpoints/local_test_ckpt.pt"/>
      </div>
      <div>
        <label>Images Directory</label>
        <input type="text" id="i-imgs" value="dummy_data/images"/>
      </div>
      <div>
        <label>Output CSV</label>
        <input type="text" id="i-out" value="outputs/preds/local_test_preds.csv"/>
      </div>
    </div>

    <button class="btn btn-green" onclick="runInfer(this,'s4-pill','t4')">
      ⚡ &nbsp;Run Inference
    </button>
    <div class="terminal" id="t4"></div>
  </div>

  <!-- ── Output Files ── -->
  <div class="card full">
    <div class="card-header">
      <div class="card-icon" style="background:rgba(255,80,110,.1)">📁</div>
      <div>
        <div class="card-title">Output Files</div>
        <div class="card-sub">Files generated by training &amp; inference</div>
      </div>
      <button class="btn btn-secondary" style="margin-top:0;margin-left:auto;padding:7px 16px;font-size:.78rem"
              onclick="refreshFiles()">↻ Refresh</button>
    </div>
    <div id="file-list" style="margin-top:4px">
      <span style="color:var(--muted);font-size:.82rem">Click Refresh to list outputs…</span>
    </div>
  </div>

</div><!-- /container -->

<script>
// ── helpers ─────────────────────────────────────────────────────────────────
function setPill(id,state){
  const el=document.getElementById(id);
  el.className='pill pill-'+state;
  el.textContent=state==='running'?'⏳ Running':state==='done'?'✅ Done':state==='error'?'❌ Error':'Idle';
}

function appendLog(tid, text, cls='t-out'){
  const t=document.getElementById(tid);
  const span=document.createElement('span');
  span.className=cls;
  span.textContent=text+'\n';
  t.appendChild(span);
  t.scrollTop=t.scrollHeight;
}

function clearLog(tid){ document.getElementById(tid).innerHTML=''; }

function stream(url, payload, termId, pillId, btn, progressId, progressWrapId){
  clearLog(termId);
  setPill(pillId,'running');
  btn.disabled=true;
  if(progressWrapId){ document.getElementById(progressWrapId).style.display='block'; }

  const src=new EventSource(url+'?'+new URLSearchParams(payload));
  let prog=0;
  src.onmessage=e=>{
    const d=JSON.parse(e.data);
    if(d.type==='out') appendLog(termId,d.line,'t-out');
    else if(d.type==='err') appendLog(termId,d.line,'t-err');
    else if(d.type==='sys') appendLog(termId,d.line,'t-sys');
    else if(d.type==='done'){
      src.close();
      setPill(pillId, d.ok?'done':'error');
      btn.disabled=false;
      appendLog(termId, d.ok?'✅ Completed successfully!':'❌ Finished with errors.', d.ok?'t-ok':'t-err');
      if(progressId){ document.getElementById(progressId).style.width='100%'; }
    }
    if(progressId && d.line){
      prog=Math.min(prog+2,95);
      document.getElementById(progressId).style.width=prog+'%';
    }
  };
  src.onerror=()=>{
    src.close(); setPill(pillId,'error'); btn.disabled=false;
    appendLog(termId,'Connection error','t-err');
  };
}

// ── run helpers ──────────────────────────────────────────────────────────────
function runJob(job, btn, pill, term){
  stream('/run_stream',{job},term,pill,btn,null,null);
}

function runExplore(btn,pill,term){
  stream('/run_stream',{
    job:'explore',
    imgs:document.getElementById('e-imgs').value,
    csv_:document.getElementById('e-csv').value,
    cls:document.getElementById('e-cls').value,
  },term,pill,btn,null,null);
}

function runTrain(btn,pill,term,prog,progWrap){
  stream('/run_stream',{
    job:'train',
    cfg:document.getElementById('t-cfg').value,
    imgs:document.getElementById('t-imgs').value,
    csv_:document.getElementById('t-csv').value,
    cls:document.getElementById('t-cls').value,
  },term,pill,btn,prog,progWrap);
}

function runInfer(btn,pill,term){
  stream('/run_stream',{
    job:'infer',
    cfg:document.getElementById('i-cfg').value,
    ckpt:document.getElementById('i-ckpt').value,
    imgs:document.getElementById('i-imgs').value,
    out:document.getElementById('i-out').value,
  },term,pill,btn,null,null);
}

function refreshFiles(){
  fetch('/files').then(r=>r.json()).then(files=>{
    const el=document.getElementById('file-list');
    if(!files.length){el.innerHTML='<span style="color:var(--muted);font-size:.82rem">No output files found yet. Run training first.</span>';return;}
    el.innerHTML=files.map(f=>`
      <a class="file-link" href="/open?path=${encodeURIComponent(f.path)}" target="_blank">
        ${f.icon} ${f.name}
        <span style="color:var(--muted);font-size:.7rem">(${f.size})</span>
      </a>`).join('');
  });
}
</script>
</body>
</html>
"""

# ── routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(HTML)


def _stream_proc(cmd, cwd=None):
    """Run a subprocess and yield SSE lines."""
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, cwd=cwd or BASE,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    for line in iter(proc.stdout.readline, ""):
        line = line.rstrip("\n\r")
        if line:
            yield f"data: {json.dumps({'type':'out','line':line})}\n\n"
    proc.wait()
    ok = proc.returncode == 0
    yield f"data: {json.dumps({'type':'done','ok':ok,'line':''})}\n\n"


@app.route("/run_stream")
def run_stream():
    job  = request.args.get("job", "")
    imgs = request.args.get("imgs", "")
    csv_ = request.args.get("csv_", "")
    cls  = request.args.get("cls", "")
    cfg  = request.args.get("cfg", "")
    ckpt = request.args.get("ckpt", "")
    out  = request.args.get("out", "")

    PY = sys.executable

    if job == "gen_data":
        cmd = [PY, "generate_dummy_data.py"]
    elif job == "explore":
        cmd = [PY, "explore_dataset.py",
               "--images-dir", imgs, "--annotations-csv", csv_, "--classes-file", cls]
    elif job == "train":
        cmd = [PY, "train_round1.py",
               "--config", cfg, "--classes-file", cls,
               "--images-dir", imgs, "--annotations-csv", csv_]
    elif job == "infer":
        cmd = [PY, "infer_and_verify.py",
               "--config", cfg, "--checkpoint", ckpt,
               "--images-dir", imgs, "--out-csv", out]
    else:
        def err():
            yield f"data: {json.dumps({'type':'err','line':'Unknown job'})}\n\n"
            yield f"data: {json.dumps({'type':'done','ok':False,'line':''})}\n\n"
        return Response(stream_with_context(err()), mimetype="text/event-stream")

    return Response(stream_with_context(_stream_proc(cmd)), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/files")
def list_files():
    dirs = [BASE / "outputs/checkpoints", BASE / "outputs/preds", BASE / "dummy_data"]
    result = []
    for d in dirs:
        if d.exists():
            for f in sorted(d.iterdir()):
                if f.is_file():
                    size = f.stat().st_size
                    size_str = f"{size/1024:.1f} KB" if size < 1_000_000 else f"{size/1_000_000:.1f} MB"
                    icon = "📦" if f.suffix == ".pt" else "📋" if f.suffix == ".csv" else "🖼️" if f.suffix in (".jpg",".png") else "📄"
                    result.append({"name": f.name, "path": str(f), "size": size_str, "icon": icon})
    return jsonify(result)


@app.route("/open")
def open_file():
    path = request.args.get("path", "")
    return f"<pre style='font-family:monospace;padding:20px;background:#111;color:#eee'>{Path(path).read_text(encoding='utf-8', errors='replace') if Path(path).exists() else 'File not found'}</pre>"


if __name__ == "__main__":
    import webbrowser
    import io, sys
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    print("\n" + "="*55)
    print("  Anveshak Dashboard starting...")
    print("  Open in Chrome: http://localhost:5000")
    print("="*55 + "\n")
    threading.Timer(1.5, lambda: webbrowser.open("http://localhost:5000")).start()
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
