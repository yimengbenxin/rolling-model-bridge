import os from 'node:os';
const runtime = process.env.DSH_RUNTIME_DIR || (os.homedir() + '/.local/share/dsh-runtime');
const load = path => import(runtime + '/node_modules/@deepseek-ai/' + path);
const { LlmAdapter, LlmError, attributionHeaders } = await load('dsh-llm/lib/index.js');
const { default: z } = await load('schemastery/lib/index.mjs');
export const [name, inject] = ['dsh-bridge-llm', ['llm']];
export const Config = z.object({authToken:z.string().default(''), contextWindow:z.number().default(0),
  baseUrl:z.string().default('http://127.0.0.1:8000'), defaultMaxTokens:z.number().default(4096)});
const human = m => m.role === 'user' && !m.is_runtime_context && (!m.source?.kind || m.source.kind === 'user');
function wire(messages, outcomes, calls = new Map()) {
  return messages.map(m => {
    const text = (Array.isArray(m.content) ? m.content : [{type:'text', text:m.content}]).map(b => {
      if (b.type !== 'tool-call') return b.type === 'text' ? b.text : '';
      let args = b.arguments || {};
      try { if (typeof args === 'string') args = JSON.parse(args) } catch { args = {} }
      calls.set(b.id, { name: b.name, path: args?.file_path || args?.path });
      const params = Object.entries(args || {}).map(([k,v]) =>
        `<parameter=${k}>\n${typeof v === 'string' ? v : JSON.stringify(v)}\n</parameter>`);
      return `<tool_call>\n<function=${b.name}>\n${params.join('\n')}\n</function>\n</tool_call>`;
    }).filter(Boolean).join('\n');
    if (m.role === 'tool') {
      const meta = calls.get(m.toolCallId);
      outcomes.push({ name: meta?.name || 'tool', path: meta?.path || text.match(/<path>([^<]+)/)?.[1] || '',
        ok: !m.isError, summary: text.slice(0, 300) });
      const body = m.isError && !/^Error/.test(text.trimStart()) ? 'Error: ' + (text || 'tool failed') : text;
      return {role:'user', speaker_ref:'tool', content:`<tool_response>\n${body}\n</tool_response>`};
    }
    const role = {system:'system', developer:'system', assistant:m.is_runtime_context?'user':'assistant'}[m.role];
    return {role:role ?? 'user', content:text, msg_id:m.id || m.messageId, timestamp:m.timestamp || m.createdAt,
      is_runtime_context:!!m.is_runtime_context || (!role && !human(m))};
  });
}
export class DualBridgeAdapter extends LlmAdapter {
  constructor(cfg = {}) {
    super();
    this.url = (cfg.baseUrl || 'http://127.0.0.1:8000').replace(/\/+$/, '');
    this.headers = {...attributionHeaders(), 'content-type':'application/json',
      ...(cfg.authToken && {authorization:'Bearer ' + cfg.authToken})};
    [this.max, this.context] = [cfg.defaultMaxTokens || 4096, cfg.contextWindow];
  }
  async resolveModel(provider, id, signal) {
    this.context ||= await fetch(this.url + '/health', {signal, headers:this.headers}).then(r => r.json())
      .then(h => h.max_context_tokens).catch(() => 0) || 272000;
    return {provider, id, name:id, context:{contextWindow:this.context}, defaultMaxTokens:this.max};
  }
  async *stream({messages:all = [], provider, signal, ...opts}) {
    const [brg, i0, i1, out] = [provider === 'qwen27b-bridge', all.findIndex(human), all.findLastIndex(human), []];
    const replay = all.map(m => m.source?.replayState?.response).findLast(r => r?.bridgeSessionId);
    const sid = replay?.bridgeSessionId || opts.sessionId || crypto.randomUUID();
    const head = i0 > 0 ? all.slice(0, i0).filter(m =>
      m.is_runtime_context || ['system', 'developer', 'user'].includes(m.role)) : [];
    const rows = wire(brg && i1 >= 0 ? [...head, ...all.slice(i1)] : all, out);
    for (let i = rows.length - 1, b = brg ? head.length : Math.max(0, i0); i1 >= 0 && i > b; i--)
      if (rows[i].is_runtime_context)
        rows[i-1].content = [rows[i-1].content, rows.splice(i,1)[0].content].filter(Boolean).join('\n');
    const body = {session_id:sid, system:opts.system, tools:opts.tools, total_history_messages:all.length,
      purpose:opts.purpose, max_tokens:opts.maxTokens ?? this.max, sent_messages:brg ? rows.length : all.length,
      provider, ...(brg ? {current_turn_messages:rows, source_msg_id:replay?.next || sid, tool_outcomes:out,
        prior_turn_history_chars:0, enable_raw_notebook:opts.enable_raw_notebook === true} : {messages:rows})};
    let [startMs, buffer, sent, clientTtftMs] = [performance.now(), '', 0];
    try {
      const res = await fetch(this.url + '/v1/' + (brg ? 'bridge' : 'standard') + '/stream', {method:'POST',
        signal, headers:this.headers, body:JSON.stringify(body)});
      if (!res.ok) throw await res.json().then(e => new LlmError(e.message,e.code),
        () => new LlmError(res.statusText, 'HTTP_' + res.status));
      for await (const chunk of res.body.pipeThrough(new TextDecoderStream())) {
        const frames = (buffer + chunk).split(/\r?\n\r?\n/);
        buffer = frames.pop();
        for (const data of frames.map(frame => frame.match(/^data:[ \t]*(.+)$/m)?.[1])) {
          if (!data || data === '[DONE]') continue;
          const e = JSON.parse(data);
          if (e.type === 'error') throw new LlmError(e.message, e.code);
          clientTtftMs ??= performance.now() - startMs;
          if (e.type === 'text_delta') {
            if (!sent) yield {type:'block-start', index:0, blockType:'text'};
            sent += e.text.length;
            yield {type:'text-delta', index:0, text:e.text};
          } else if (e.type === 'result') {
            for (const [index,b] of e.blocks.entries()) {
              if (index || !sent) yield {type:'block-start', index, blockType:b.type};
              if (b.type === 'tool-call') yield {type:'tool-call-delta', index, id:b.id, name:b.name,
                argumentsDelta:b.arguments};
              else if (!sent || index) yield {type:'text-delta', index, text:b.text};
              yield {type:'block-end', index, block:b};
            }
            yield {type:'usage', usage:e.usage};
            const kind = e.blocks.some(b => b.type === 'tool-call') ? 'tool-calls' : 'stop';
            const next = kind === 'stop' ? crypto.randomUUID() : body.source_msg_id || sid;
            yield {type:'finish', reason:{kind}, replayState:{response:{bridgeSessionId:sid, next, clientTtftMs}}};
            return;
          }
        }
      }
    } catch (e) {
      throw e instanceof LlmError ? e : new LlmError(e.message, signal?.aborted ? 'ABORTED' : 'TRANSPORT');
    }
    throw new LlmError('Stream ended before result', 'EMPTY_RESPONSE');
  }
}
export const apply = (ctx,cfg) =>
  ctx.llm.registerAdapter(['qwen27b-standard','qwen27b-bridge'], new DualBridgeAdapter(cfg));
