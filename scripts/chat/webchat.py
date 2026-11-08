"""Tailnet web chat + OpenAI API proxy for the Ohara SFT model (stdlib only).

Serves a chat UI at http://<tailscale-ip>:8080/ and proxies /v1/* to the model server
(localhost:8000, kubectl port-forward to worker-17). Binds to the Tailscale address only.

    python3 webchat.py --host 100.113.61.85 --port 8080
"""
import argparse
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

UPSTREAM = ("127.0.0.1", 8000)

PAGE = r"""<!doctype html><html lang="en" class="h-full"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ohara chat</title>
<script src="https://cdn.tailwindcss.com?plugins=typography"></script>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<script>tailwind.config={darkMode:'media'}</script>
<style>.prose pre{white-space:pre-wrap}.cursor:after{content:"▍";animation:b 1s steps(1) infinite;opacity:.6}@keyframes b{50%{opacity:0}}</style>
</head>
<body class="h-full bg-zinc-50 text-zinc-900 dark:bg-zinc-950 dark:text-zinc-100">
<div class="flex h-full flex-col">
 <header class="sticky top-0 z-10 border-b border-zinc-200 bg-white/80 backdrop-blur dark:border-zinc-800 dark:bg-zinc-900/80">
  <div class="mx-auto flex max-w-3xl flex-wrap items-center gap-3 px-4 py-3">
   <div class="mr-auto">
    <div class="font-semibold">Ohara-D28-A1B</div>
    <div class="text-xs text-zinc-500">SFT · 24B MoE, ~1B active · <span id="status">checking…</span></div>
   </div>
   <label class="text-sm text-zinc-500">Thinking
    <select id="eff" class="ml-1 rounded-lg border border-zinc-300 bg-transparent px-2 py-1 text-sm dark:border-zinc-700">
     <option>off</option><option>low</option><option selected>medium</option><option>high</option></select></label>
   <label class="text-sm text-zinc-500">Max tokens
    <input id="mt" type="number" value="16384" min="256" max="32768" step="1024"
     class="ml-1 w-24 rounded-lg border border-zinc-300 bg-transparent px-2 py-1 text-sm dark:border-zinc-700"></label>
   <button id="reset" class="rounded-lg border border-zinc-300 px-3 py-1 text-sm hover:bg-zinc-100 dark:border-zinc-700 dark:hover:bg-zinc-800">New chat</button>
  </div>
 </header>
 <main id="log" class="flex-1 overflow-y-auto">
  <div id="msgs" class="mx-auto max-w-3xl space-y-6 px-4 py-6">
   <div id="empty" class="pt-24 text-center text-zinc-400">
    <div class="text-2xl font-semibold text-zinc-500">Ask Ohara anything</div>
    <div class="mt-2 text-sm">Thinking mode shows the model's reasoning live. Shift+Enter for a new line.</div>
   </div>
  </div>
 </main>
 <footer class="border-t border-zinc-200 bg-white dark:border-zinc-800 dark:bg-zinc-900">
  <form id="f" class="mx-auto flex max-w-3xl items-end gap-2 px-4 py-3">
   <textarea id="q" rows="1" placeholder="Message Ohara…"
    class="max-h-48 flex-1 resize-none rounded-xl border border-zinc-300 bg-transparent px-3 py-2 outline-none focus:border-zinc-500 dark:border-zinc-700"></textarea>
   <button id="send" class="rounded-xl bg-zinc-900 px-4 py-2 text-sm font-medium text-white hover:bg-zinc-700 disabled:opacity-40 dark:bg-zinc-100 dark:text-zinc-900">Send</button>
   <button id="stop" type="button" class="hidden rounded-xl border border-red-400 px-4 py-2 text-sm text-red-500">Stop</button>
  </form>
 </footer>
</div>
<script>
const $=id=>document.getElementById(id), log=$("log"), msgs=$("msgs"), q=$("q");
let hist=[], ctrl=null;
fetch("/v1/models").then(r=>r.json()).then(j=>{$("status").textContent="online · ctx "+(j.data[0].max_model_len||"?")}).catch(()=>{$("status").textContent="offline"});
const md=t=>{try{return marked.parse(t,{breaks:true})}catch{return t.replace(/[&<]/g,c=>({"&":"&amp;","<":"&lt;"})[c])}};
const bottom=()=>{log.scrollTop=log.scrollHeight};
q.addEventListener("input",()=>{q.style.height="auto";q.style.height=Math.min(q.scrollHeight,192)+"px"});
q.addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();$("f").requestSubmit()}});
$("reset").onclick=()=>{if(ctrl)ctrl.abort();hist=[];msgs.innerHTML="";};
$("stop").onclick=()=>{if(ctrl)ctrl.abort()};
function bubble(role){
 $("empty")?.remove();
 const w=document.createElement("div");
 if(role==="user"){w.className="flex justify-end";w.innerHTML='<div class="max-w-[85%] whitespace-pre-wrap rounded-2xl bg-zinc-900 px-4 py-2 text-white dark:bg-zinc-100 dark:text-zinc-900"></div>';}
 else{w.className="space-y-2";w.innerHTML=
  '<details class="think hidden rounded-xl border border-zinc-200 bg-zinc-100/60 px-3 py-2 text-sm dark:border-zinc-800 dark:bg-zinc-900" open>'+
  '<summary class="cursor-pointer select-none text-zinc-500">Thinking…</summary>'+
  '<div class="tt mt-2 whitespace-pre-wrap text-zinc-500"></div></details>'+
  '<div class="ans prose prose-zinc max-w-none dark:prose-invert"></div>'+
  '<div class="meta text-xs text-zinc-400"></div>';}
 msgs.appendChild(w);bottom();return w;}
$("f").onsubmit=async e=>{
 e.preventDefault();const text=q.value.trim();if(!text||ctrl)return;q.value="";q.style.height="auto";
 bubble("user").firstChild.textContent=text;hist.push({role:"user",content:text});
 const eff=$("eff").value, think=eff!=="off", b=bubble("assistant");
 const det=b.querySelector(".think"), sum=det.querySelector("summary"), tt=det.querySelector(".tt"), ans=b.querySelector(".ans"), meta=b.querySelector(".meta");
 if(think)det.classList.remove("hidden");
 ans.classList.add("cursor");
 let content="", reasoning="", t0=performance.now(), tFirst=null, usage=null;
 ctrl=new AbortController();$("send").classList.add("hidden");$("stop").classList.remove("hidden");
 try{
  const r=await fetch("/v1/chat/completions",{method:"POST",signal:ctrl.signal,headers:{"Content-Type":"application/json"},
   body:JSON.stringify({model:"ohara-d28-a1b-sft",messages:hist,stream:true,reasoning:eff,presence_penalty:1.0,
    temperature:think?0.6:0.7,top_p:think?0.95:0.8,max_tokens:+$("mt").value})});
  const rd=r.body.getReader(), dec=new TextDecoder(); let buf="";
  for(;;){const {value,done}=await rd.read(); if(done)break; buf+=dec.decode(value,{stream:true});
   let i; while((i=buf.indexOf("\n"))>=0){const line=buf.slice(0,i).trim(); buf=buf.slice(i+1);
    if(!line.startsWith("data:"))continue; const data=line.slice(5).trim(); if(data==="[DONE]")continue;
    let j; try{j=JSON.parse(data)}catch{continue}
    if(j.usage)usage=j.usage; const c=(j.choices||[])[0]; if(!c)continue; const d=c.delta||{};
    if(d.reasoning_content){tFirst??=performance.now(); reasoning+=d.reasoning_content; tt.textContent=reasoning;}
    if(d.content){tFirst??=performance.now(); if(!content&&think){det.open=false;}
     content+=d.content; ans.innerHTML=md(content);}
    if(think)sum.textContent=content?"Thought for "+((performance.now()-t0)/1000).toFixed(1)+"s":"Thinking… "+reasoning.length+" chars";
    bottom();}}
 }catch(err){ if(err.name!=="AbortError") ans.innerHTML+='<p class="text-red-500">[error: '+err+']</p>'; else ans.innerHTML+='<p class="text-zinc-400">[stopped]</p>';}
 ans.classList.remove("cursor"); ctrl=null; $("send").classList.remove("hidden"); $("stop").classList.add("hidden");
 const secs=(performance.now()-t0)/1000;
 if(usage){const tok=usage.completion_tokens; meta.textContent=tok+" tokens ("+(usage.completion_tokens_details?.reasoning_tokens||0)+" thinking) · "+secs.toFixed(1)+"s · "+(tok/Math.max(secs-((tFirst||t0)-t0)/1000,0.01)).toFixed(0)+" tok/s";}
 else meta.textContent=secs.toFixed(1)+"s";
 hist.push({role:"assistant",content});};
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _proxy(self, method):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0)) if method == "POST" else None
        conn = http.client.HTTPConnection(*UPSTREAM, timeout=1800)
        conn.request(method, self.path, body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        self.send_response(resp.status)
        self.send_header("Content-Type", resp.getheader("Content-Type", "application/json"))
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        try:
            while True:
                chunk = resp.read1(65536)
                if not chunk:
                    break
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # browser stopped/closed: drop the upstream connection
        finally:
            conn.close()

    def do_GET(self):
        if self.path.startswith("/v1/") or self.path == "/health":
            return self._proxy("GET")
        index = Path(__file__).with_name("index.html")
        page = index.read_bytes() if index.exists() else PAGE.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(page)))
        self.end_headers()
        self.wfile.write(page)

    def do_POST(self):
        if self.path.startswith("/v1/"):
            return self._proxy("POST")
        self.send_error(404)

    def do_OPTIONS(self):
        self.send_response(204)
        for k, v in (("Access-Control-Allow-Origin", "*"), ("Access-Control-Allow-Headers", "*"),
                     ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"), ("Content-Length", "0")):
            self.send_header(k, v)
        self.end_headers()


class Server(ThreadingHTTPServer):
    daemon_threads = True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="100.113.61.85")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    print(f"webchat on http://{args.host}:{args.port}/ -> {UPSTREAM}", flush=True)
    Server((args.host, args.port), Handler).serve_forever()
