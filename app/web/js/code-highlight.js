// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Zero-dependency single-pass DOM syntax highlighter (strict CSP: createElement + textContent only).

const MAX_HIGHLIGHT_LEN = 65536;

const ALIASES = {
  py: "py", python: "py",
  js: "js", jsx: "js", ts: "js", tsx: "js", javascript: "js", typescript: "js",
  go: "go", golang: "go",
  rs: "rs", rust: "rs",
  c: "c", cpp: "c", cc: "c", cxx: "c", h: "c", hpp: "c",
  java: "java", cs: "java", csharp: "java",
  sh: "sh", bash: "sh", zsh: "sh", shell: "sh", powershell: "sh", ps1: "sh",
  sql: "sql",
  json: "json", jsonl: "json",
  yaml: "cfg", yml: "cfg", toml: "cfg", ini: "cfg", conf: "cfg",
  html: "xml", htm: "xml", xml: "xml", svg: "xml",
  css: "css", scss: "css",
  diff: "diff", patch: "diff",
};

const words = (s) => new Set(s.split(" "));

const SPECS = {
  py: {
    kw: words("and as assert async await break class continue def del elif else except False finally for from global if import in is lambda None nonlocal not or pass raise return True try while with yield match case"),
    types: words("int float str bool list dict set tuple bytes object Exception ValueError TypeError KeyError RuntimeError Optional Union Any Sequence Mapping"),
    com: "#", block: false, bt: false, triple: true,
  },
  js: {
    kw: words("async await break case catch class const continue debugger default delete do else export extends false finally for from function if import in instanceof let new null of return static super switch this throw true try typeof undefined var void while with yield interface type enum implements private public protected readonly as"),
    types: words("Array Boolean Date Error Function Map Number Object Promise RegExp Set String Symbol BigInt Record Partial Required Omit Pick HTMLElement Document Window"),
    com: "//", block: true, bt: true,
  },
  go: {
    kw: words("break case chan const continue default defer else fallthrough for func go goto if import interface map package range return select struct switch type var true false nil iota"),
    types: words("any bool byte comparable complex64 complex128 error float32 float64 int int8 int16 int32 int64 rune string uint uint8 uint16 uint32 uint64 uintptr"),
    com: "//", block: true, bt: true,
  },
  rs: {
    kw: words("as async await break const continue crate dyn else enum extern false fn for if impl in let loop match mod move mut pub ref return self Self static struct super trait true type unsafe use where while"),
    types: words("bool char str i8 i16 i32 i64 i128 isize u8 u16 u32 u64 u128 usize f32 f64 String Vec Option Result Box Arc Rc HashMap HashSet BTreeMap"),
    com: "//", block: true, bt: false,
  },
  c: {
    kw: words("auto break case catch class const constexpr continue default delete do else enum explicit extern false for friend goto if inline namespace new nullptr operator private protected public return sizeof static struct switch template this throw true try typedef typename union unsigned using virtual volatile while include define ifdef ifndef endif pragma"),
    types: words("void bool char short int long float double signed size_t ssize_t uint8_t uint16_t uint32_t uint64_t int8_t int16_t int32_t int64_t string vector map set unique_ptr shared_ptr FILE"),
    com: "//", block: true, bt: false,
  },
  java: {
    kw: words("abstract as async await base break case catch class const continue default do else enum extends false finally for foreach get if implements import in interface internal is lock namespace new null out override package params private protected public readonly ref return sealed set static struct switch this throw throws true try typeof using var virtual void volatile while yield"),
    types: words("boolean byte char double float int long short string String Object Integer Boolean List Map Set ArrayList HashMap Task Action Func Exception"),
    com: "//", block: true, bt: false,
  },
  sh: {
    kw: words("if then else elif fi for while until do done case esac in function return exit local export readonly unset shift break continue true false select foreach param try catch finally throw"),
    types: words("echo printf cd pwd ls cp mv rm mkdir rmdir cat head tail grep sed awk cut sort uniq wc find xargs curl wget git go python3 pip npm cargo make cmake just"),
    com: "#", block: false, bt: true,
  },
  sql: {
    kw: words("select from where join inner left right full outer on group by order having limit offset insert into values update set delete create alter drop table index view as and or not in is null like between distinct union all case when then else end exists asc desc primary key foreign references default constraint returning with"),
    types: words("int integer bigint smallint real float numeric decimal varchar char text boolean bool date time timestamp json jsonb blob uuid"),
    com: "--", block: true, bt: true, ci: true,
  },
};

function makeWriter() {
  const frag = document.createDocumentFragment();
  let buf = "";
  const flush = () => {
    if (buf) {
      frag.append(document.createTextNode(buf));
      buf = "";
    }
  };
  return {
    frag,
    plain(text) {
      buf += text;
    },
    tok(cls, text) {
      if (!cls) {
        buf += text;
        return;
      }
      flush();
      const s = document.createElement("span");
      s.className = `tok-${cls}`;
      s.textContent = text;
      frag.append(s);
    },
    done() {
      flush();
      return frag;
    },
  };
}

function scanQuoted(code, i, quote, triple) {
  if (triple && code.slice(i, i + 3) === quote.repeat(3)) {
    const end = code.indexOf(quote.repeat(3), i + 3);
    return end < 0 ? code.length : end + 3;
  }
  let j = i + 1;
  while (j < code.length) {
    if (code[j] === "\\" && quote !== "`") {
      j += 2;
      continue;
    }
    if (code[j] === quote) {
      return j + 1;
    }
    if (code[j] === "\n" && quote !== "`") {
      return j;
    }
    j++;
  }
  return code.length;
}

function commentEnd(code, i, spec) {
  if (spec.com && code.startsWith(spec.com, i)) {
    const nl = code.indexOf("\n", i);
    return nl < 0 ? code.length : nl;
  }
  if (spec.block && code[i] === "/" && code[i + 1] === "*") {
    const end = code.indexOf("*/", i + 2);
    return end < 0 ? code.length : end + 2;
  }
  return -1;
}

function nextWord(code, i) {
  let j = i;
  while (j < code.length && /[A-Za-z0-9_$]/.test(code[j])) {
    j++;
  }
  return j;
}

function nextNumber(code, i) {
  let j = i;
  if (code[j] === "0" && /[xXbBoO]/.test(code[j + 1] || "")) {
    j += 2;
  }
  while (j < code.length && /[0-9a-fA-F._eE+-]/.test(code[j])) {
    if ((code[j] === "+" || code[j] === "-") && !/[eE]/.test(code[j - 1] || "")) {
      break;
    }
    j++;
  }
  return j;
}

function wordClass(word, code, end, spec) {
  const key = spec.ci ? word.toLowerCase() : word;
  if (spec.kw.has(key)) {
    return "kw";
  }
  if (spec.types.has(key)) {
    return "type";
  }
  if (code[end] === "(") {
    return "fn";
  }
  if (/^[A-Z][A-Za-z0-9_]*$/.test(word) && /[a-z]/.test(word)) {
    return "type";
  }
  return "";
}

function scanCode(code, spec, out) {
  let i = 0;
  while (i < code.length) {
    const c = code[i];
    const ce = commentEnd(code, i, spec);
    if (ce > i) {
      out.tok("com", code.slice(i, ce));
      i = ce;
      continue;
    }
    if (c === '"' || c === "'" || (spec.bt && c === "`")) {
      const end = scanQuoted(code, i, c, Boolean(spec.triple));
      out.tok("str", code.slice(i, end));
      i = end;
      continue;
    }
    if (/[A-Za-z_$]/.test(c)) {
      const end = nextWord(code, i);
      const word = code.slice(i, end);
      if (spec.triple && /^[fFrRbBuU]{1,2}$/.test(word) && (code[end] === '"' || code[end] === "'")) {
        const sEnd = scanQuoted(code, end, code[end], true);
        out.tok("str", code.slice(i, sEnd));
        i = sEnd;
        continue;
      }
      const cls = wordClass(word, code, end, spec);
      if (cls) {
        out.tok(cls, word);
      } else {
        out.plain(word);
      }
      i = end;
      continue;
    }
    if (/[0-9]/.test(c)) {
      const end = nextNumber(code, i);
      out.tok("num", code.slice(i, end));
      i = end;
      continue;
    }
    out.plain(c);
    i++;
  }
}

function jsonStringKind(code, end) {
  let k = end;
  while (k < code.length && (code[k] === " " || code[k] === "\t")) {
    k++;
  }
  return code[k] === ":" ? "key" : "str";
}

function scanJson(code, out) {
  let i = 0;
  while (i < code.length) {
    const c = code[i];
    if (c === '"') {
      const end = scanQuoted(code, i, '"', false);
      out.tok(jsonStringKind(code, end), code.slice(i, end));
      i = end;
    } else if (/[0-9]/.test(c) || (c === "-" && /[0-9]/.test(code[i + 1] || ""))) {
      const end = nextNumber(code, c === "-" ? i + 1 : i);
      out.tok("num", code.slice(i, end));
      i = end;
    } else if (/[a-z]/.test(c)) {
      const end = nextWord(code, i);
      const w = code.slice(i, end);
      out.tok(w === "true" || w === "false" || w === "null" ? "kw" : "", w);
      i = end;
    } else {
      out.plain(c);
      i++;
    }
  }
}

function scanCfgLine(line, out) {
  const mCom = /^(\s*)([#;].*)$/.exec(line);
  if (mCom) {
    out.plain(mCom[1]);
    out.tok("com", mCom[2]);
    return;
  }
  const mSec = /^(\s*)(\[[^\]]+\])(.*)$/.exec(line);
  if (mSec) {
    out.plain(mSec[1]);
    out.tok("type", mSec[2]);
    out.plain(mSec[3]);
    return;
  }
  const mKv = /^(\s*(?:-\s+)?)([A-Za-z0-9_.-]+)(\s*[:=]\s*)(.*)$/.exec(line);
  if (!mKv) {
    out.plain(line);
    return;
  }
  out.plain(mKv[1]);
  out.tok("key", mKv[2]);
  out.plain(mKv[3]);
  const val = mKv[4];
  if (/^(["']).*\1$/.test(val.trim())) {
    out.tok("str", val);
  } else if (/^(?:true|false|null|yes|no)$/i.test(val.trim())) {
    out.tok("kw", val);
  } else if (/^-?[0-9]+(?:\.[0-9]+)?$/.test(val.trim())) {
    out.tok("num", val);
  } else {
    out.plain(val);
  }
}

function scanCfg(code, out) {
  const lines = code.split("\n");
  lines.forEach((line, idx) => {
    scanCfgLine(line, out);
    if (idx < lines.length - 1) {
      out.plain("\n");
    }
  });
}

function scanXmlTag(tag, out) {
  let i = 0;
  const open = /^<\/?[A-Za-z0-9:_-]+/.exec(tag);
  if (open) {
    out.tok("type", open[0]);
    i = open[0].length;
  }
  while (i < tag.length) {
    const c = tag[i];
    if (c === '"' || c === "'") {
      const end = scanQuoted(tag, i, c, false);
      out.tok("str", tag.slice(i, end));
      i = end;
    } else if (/[A-Za-z_:]/.test(c)) {
      let j = i;
      while (j < tag.length && /[A-Za-z0-9_:-]/.test(tag[j])) {
        j++;
      }
      out.tok("key", tag.slice(i, j));
      i = j;
    } else {
      out.plain(c);
      i++;
    }
  }
}

function scanXml(code, out) {
  let i = 0;
  while (i < code.length) {
    if (code.startsWith("<!--", i)) {
      const end = code.indexOf("-->", i + 4);
      const stop = end < 0 ? code.length : end + 3;
      out.tok("com", code.slice(i, stop));
      i = stop;
    } else if (code[i] === "<") {
      const end = code.indexOf(">", i + 1);
      if (end < 0) {
        out.plain(code.slice(i));
        break;
      }
      scanXmlTag(code.slice(i, end + 1), out);
      i = end + 1;
    } else {
      const next = code.indexOf("<", i);
      const stop = next < 0 ? code.length : next;
      out.plain(code.slice(i, stop));
      i = stop;
    }
  }
}

function scanWhile(code, i, re) {
  let j = i;
  while (j < code.length && re.test(code[j])) {
    j++;
  }
  return j;
}

function cssStep(code, i, out) {
  const c = code[i];
  if (c === "/" && code[i + 1] === "*") {
    const end = code.indexOf("*/", i + 2);
    const stop = end < 0 ? code.length : end + 2;
    out.tok("com", code.slice(i, stop));
    return stop;
  }
  if (c === '"' || c === "'") {
    const end = scanQuoted(code, i, c, false);
    out.tok("str", code.slice(i, end));
    return end;
  }
  if (c === "@") {
    const end = nextWord(code, i + 1);
    out.tok("kw", code.slice(i, end));
    return end;
  }
  if (/[A-Za-z-]/.test(c)) {
    const end = scanWhile(code, i, /[A-Za-z0-9_-]/);
    out.tok(code[end] === ":" ? "key" : "type", code.slice(i, end));
    return end;
  }
  if (c === "#" && /[0-9a-fA-F]/.test(code[i + 1] || "")) {
    const end = scanWhile(code, i + 1, /[0-9a-fA-F]/);
    out.tok("num", code.slice(i, end));
    return end;
  }
  if (/[0-9]/.test(c)) {
    const end = scanWhile(code, nextNumber(code, i), /[a-zA-Z%]/);
    out.tok("num", code.slice(i, end));
    return end;
  }
  out.plain(c);
  return i + 1;
}

function scanCss(code, out) {
  for (let i = 0; i < code.length; ) {
    i = cssStep(code, i, out);
  }
}

function scanDiff(code, out) {
  const lines = code.split("\n");
  lines.forEach((line, idx) => {
    if (line.startsWith("@@")) {
      out.tok("op", line);
    } else if (line.startsWith("+") && !line.startsWith("+++")) {
      out.tok("add", line);
    } else if (line.startsWith("-") && !line.startsWith("---")) {
      out.tok("del", line);
    } else if (line.startsWith("+++") || line.startsWith("---")) {
      out.tok("com", line);
    } else {
      out.plain(line);
    }
    if (idx < lines.length - 1) {
      out.plain("\n");
    }
  });
}

// highlightCode returns a DocumentFragment of syntax-highlighted spans for fenced code blocks.
export function highlightCode(code, lang) {
  const out = makeWriter();
  const id = ALIASES[String(lang || "").trim().toLowerCase()] || "";
  if (!id || !code || code.length > MAX_HIGHLIGHT_LEN) {
    out.plain(code || "");
    return out.done();
  }
  if (id === "diff") {
    scanDiff(code, out);
  } else if (id === "json") {
    scanJson(code, out);
  } else if (id === "cfg") {
    scanCfg(code, out);
  } else if (id === "xml") {
    scanXml(code, out);
  } else if (id === "css") {
    scanCss(code, out);
  } else if (SPECS[id]) {
    scanCode(code, SPECS[id], out);
  } else {
    out.plain(code);
  }
  return out.done();
}
