// Prototype in-interpreter step tracer for SVM (feasibility study only).
// usage: node instrument.js client.js client_traced.js
// Emits one JSON object per VM step to $SVM_STEP_TRACE (pre-execution snapshot, minivm-trace style).
// Visible fields: ip, op (physical opcode index), raw (decrypted operand bytes, hex), regs (r0..r31 before),
// frame (id of the active register file), depth (length of the r1 call-stack array), vars (ctx.v keys
// touched by the step). Label field: sem (mnemonic via instructionNames) -- never a model input.
const fs = require('fs');
let s = fs.readFileSync(process.argv[2], 'utf8');
function rep(a, b) { if (!s.includes(a)) throw new Error('patch point missing: ' + a); s = s.replace(a, b); }
const prelude = `
var __T = { buf: [], out: [], ids: new WeakMap(), next: 1 };
function __id(o) { if (!__T.ids.has(o)) __T.ids.set(o, __T.next++); return __T.ids.get(o); }
function __val(v) {
  var t = typeof v;
  if (v === null || t === 'number' || t === 'boolean' || t === 'string') return v;
  if (t === 'undefined') return {u: 1};
  if (t === 'function') return {fn: __id(v)};
  return {obj: __id(v)};
}
function __regs(ctx) { var o = []; var n = Math.min(ctx.r.length, 32); for (var i = 0; i < n; i++) o.push(__val(ctx.r[i])); return o; }
`;
rep('//end preprocessor', '//end preprocessor\n' + prelude);
rep('v3 = decrypt(ctx, v2 + i);', 'v3 = decrypt(ctx, v2 + i); __T.buf.push(v3);');
rep('return decrypt(ctx, r);', '{ var __b = decrypt(ctx, r); __T.buf.push(__b); return __b; }');
rep('ins = readInstruction(ctx);', `__T.buf = []; ins = readInstruction(ctx); var __nOp = __T.buf.length;
				var __rec = ins == null ? null : { ip: lastInstruction, op: instructions.indexOf(ins), frame: __id(ctx.r),
				  depth: (ctx.r[1] && ctx.r[1].length) | 0, regs: __regs(ctx), sem: instructionNames[instructions.indexOf(ins)] };
				var __vk = Object.keys(ctx.v).length;`);
rep('ins(ctx);', `ins(ctx);
				if (__rec) { __rec.raw = __T.buf.slice(__nOp).map(function (b) { return (b & 255).toString(16).padStart(2, '0'); }).join('');
				  __rec.nvars = Object.keys(ctx.v).length; __T.out.push(JSON.stringify(__rec)); }`);
s += `\nif (typeof process !== 'undefined' && process.env.SVM_STEP_TRACE) require('fs').writeFileSync(process.env.SVM_STEP_TRACE, __T.out.join('\\n') + '\\n');\n`;
fs.writeFileSync(process.argv[3], s);
